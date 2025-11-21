# 导入必要的库
import subprocess  # 用于执行系统命令
from tqdm import tqdm  # 进度条显示
import os  # 用于文件操作

import torch  # PyTorch深度学习框架
import torch.nn as nn  # 神经网络模块
import torch.optim as optim  # 优化器
from torch.utils.data import DataLoader  # 数据加载器

from utils.dataset_utils import PromptTrainDataset  # 训练数据集工具
from net.model import PromptIR  # PromptIR模型
from utils.schedulers import LinearWarmupCosineAnnealingLR  # 学习率调度器
import numpy as np  # 数值计算库
import wandb  # Weights & Biases日志记录
from options import options as opt  # 选项配置（在此文件里更改）
import lightning.pytorch as pl  # PyTorch Lightning框架
from lightning.pytorch.loggers import WandbLogger,TensorBoardLogger  # 日志记录器
from lightning.pytorch.callbacks import ModelCheckpoint  # 模型检查点回调


# PromptIR模型类，继承自PyTorch Lightning的LightningModule
class PromptIRModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = PromptIR(decoder=True, use_ivpt=opt.use_ivpt)  # 根据命令行决定是否启用IVPT
        self.loss_fn  = nn.L1Loss()  # 使用L1损失函数
    
    def forward(self,x):
        return self.net(x)  # 前向传播
    
    def on_load_checkpoint(self, checkpoint):
        """在加载checkpoint时的钩子"""
        # 这个钩子在checkpoint加载时被调用
        # 动态参数的处理在main函数中进行（通过dummy forward初始化）
        pass
    
    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        # training_step定义训练循环
        # 它独立于forward
        ([clean_name, de_id], degrad_patch, clean_patch) = batch  # 解包批次数据
        # 训练时返回额外信息（consistency_loss等），但主要损失只使用恢复的图像
        outputs = self.net(degrad_patch, return_auxiliary=True)  # 训练时返回tuple
        if isinstance(outputs, tuple):
            restored, consistency_loss, all_prompts, all_channel_maps = outputs
        else:
            restored = outputs  # 通过网络恢复图像
            consistency_loss = None

        loss = self.loss_fn(restored, clean_patch)  # 计算主要损失（L1损失）
        
        # 如果有consistency loss，可以添加到总损失中（如果需要的话）
        # 注意：当前实现中consistency_losses是空列表，所以consistency_loss为None
        # 如果需要使用consistency loss，需要实现层次化融合模块
        if consistency_loss is not None:
            loss = loss + consistency_loss  # 可以调整权重，例如：loss = loss + 0.1 * consistency_loss
        # Logging to TensorBoard (if installed) by default
        # 默认记录到TensorBoard（如果已安装）
        self.log("train_loss", loss)
        return loss
    
    def lr_scheduler_step(self,scheduler,metric):
        scheduler.step(self.current_epoch)  # 根据当前epoch更新学习率调度器
        lr = scheduler.get_lr()  # 获取当前学习率
    
    def configure_optimizers(self):
        optimizer = optim.AdamW(self.parameters(), lr=2e-4)  # 使用AdamW优化器
        scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer,warmup_epochs=15,max_epochs=150)  # 线性预热余弦退火调度器

        return [optimizer],[scheduler]  # 返回优化器和调度器






# 主函数
def main():
    torch.backends.cudnn.benchmark = True  # 启用优化算法，以提高内存使用效

    print("Options")  # 打印选项
    print(opt)  # 显示配置选项
    if opt.wblogger is not None:
        logger  = WandbLogger(project=opt.wblogger,name="PromptIR-Train")  # 使用Wandb日志记录器
    else:
        logger = TensorBoardLogger(save_dir = "logs/")  # 使用TensorBoard日志记录器

    trainset = PromptTrainDataset(opt)  # 创建训练数据集
    checkpoint_callback = ModelCheckpoint(dirpath = opt.ckpt_dir,every_n_epochs = opt.save_every_n_epochs,save_top_k=-1)  # 模型检查点回调，每save_every_n_epochs保存
    trainloader = DataLoader(trainset, batch_size=opt.batch_size, pin_memory=True, shuffle=True,
                             drop_last=True, num_workers=opt.num_workers)  # 创建训练数据加载器
    
    model = PromptIRModel()  # 初始化模型

    # 处理checkpoint路径
    ckpt_path = None
    if opt.resume_from_checkpoint is not None:
        if os.path.isdir(opt.resume_from_checkpoint):
            # 如果是目录，找到最新的checkpoint
            ckpts = [f for f in os.listdir(opt.resume_from_checkpoint) if f.endswith('.ckpt')]
            if ckpts:
                ckpts.sort(key=lambda x: int(x.split('-')[0].split('=')[1]))  # 按epoch排序
                ckpt_path = os.path.join(opt.resume_from_checkpoint, ckpts[-1])
                print(f"Resuming from latest checkpoint in {opt.resume_from_checkpoint}: {ckpt_path}")
            else:
                print(f"No checkpoints found in {opt.resume_from_checkpoint}, starting from scratch.")
        else:
            print(f"Invalid directory path: {opt.resume_from_checkpoint}, starting from scratch.")
    else:
        # 自动从默认目录找到最新的checkpoint
        if os.path.exists(opt.ckpt_dir):
            ckpts = [f for f in os.listdir(opt.ckpt_dir) if f.endswith('.ckpt')]
            if ckpts:
                ckpts.sort(key=lambda x: int(x.split('-')[0].split('=')[1]))  # 按epoch排序
                ckpt_path = os.path.join(opt.ckpt_dir, ckpts[-1])
                print(f"Auto-resuming from latest checkpoint: {ckpt_path}")
            else:
                print("No checkpoints found, starting from scratch.")
        else:
            print("Checkpoint directory does not exist, starting from scratch.")

    # 预检查checkpoint兼容性（只检查模块结构，忽略动态初始化的参数）
    if ckpt_path is not None and os.path.exists(ckpt_path):
        try:
            checkpoint = torch.load(ckpt_path, map_location='cpu')
            checkpoint_state = checkpoint.get('state_dict', {})
            current_state = model.state_dict()
            
            # 过滤掉动态初始化的参数（这些参数在第一次forward之前不存在）
            # concept_prototypes 和 channel_bias 是动态初始化的，不应该参与检查
            def is_dynamic_param(key):
                return 'concept_prototypes' in key or 'channel_bias' in key
            
            checkpoint_keys = {k for k in checkpoint_state.keys() if not is_dynamic_param(k)}
            current_keys = {k for k in current_state.keys() if not is_dynamic_param(k)}
            
            # 检查模块结构（只检查模块级别的键，不检查动态参数）
            missing_modules = {k.split('.')[0] for k in current_keys} - {k.split('.')[0] for k in checkpoint_keys}
            unexpected_modules = {k.split('.')[0] for k in checkpoint_keys} - {k.split('.')[0] for k in current_keys}
            
            # 如果缺少或多余了IVPT相关的模块，说明结构真的变化了
            ivpt_modules = {'concept_learning_level1', 'concept_learning_level2', 'concept_learning_level3'}
            if missing_modules & ivpt_modules or unexpected_modules & ivpt_modules:
                print(f"Warning: Checkpoint was saved with different IVPT module structure.")
                print(f"Missing modules: {missing_modules & ivpt_modules}")
                print(f"Unexpected modules: {unexpected_modules & ivpt_modules}")
                print("This usually happens when use_ivpt setting changed or model structure was modified.")
                print("Automatically starting training from scratch...")
                ckpt_path = None
            else:
                print(f"Checkpoint structure looks compatible. Will attempt to load...")
        except Exception as e:
            print(f"Warning: Could not check checkpoint compatibility: {e}")
            print("Will attempt to load checkpoint anyway...")
    
    # 如果要从checkpoint恢复，且checkpoint存在，先进行一次dummy forward来初始化动态参数
    # 然后立即从checkpoint中加载这些动态参数的值，确保它们不是随机初始化的
    if ckpt_path is not None and os.path.exists(ckpt_path):
        print("Initializing dynamic parameters with dummy forward pass...")
        try:
            # 获取一个样本batch来初始化动态参数
            dummy_batch = next(iter(trainloader))
            ([clean_name, de_id], degrad_patch, clean_patch) = dummy_batch
            # 只取第一个样本，batch_size=1
            dummy_input = degrad_patch[:1].to(model.device) if hasattr(model, 'device') else degrad_patch[:1]
            # 如果模型在CPU上，确保输入也在CPU上
            if not next(model.parameters()).is_cuda:
                dummy_input = dummy_input.cpu()
            # 进行一次forward来初始化所有动态参数（此时是随机初始化的）
            with torch.no_grad():
                _ = model(dummy_input)
            
            # 立即从checkpoint中加载这些动态参数的值，覆盖随机初始化的值
            print("Loading dynamic parameters from checkpoint...")
            checkpoint = torch.load(ckpt_path, map_location='cpu')
            checkpoint_state = checkpoint.get('state_dict', {})
            model_state = model.state_dict()
            
            # 找出所有动态参数并加载它们的值
            dynamic_params_loaded = 0
            for key, value in checkpoint_state.items():
                if ('concept_prototypes' in key or 'channel_bias' in key) and key in model_state:
                    # 对于concept_prototypes，如果形状不匹配，会在forward时通过插值适应
                    # 对于channel_bias，如果channel数不匹配，无法加载（会使用随机初始化）
                    if model_state[key].shape == value.shape:
                        model_state[key].copy_(value)
                        dynamic_params_loaded += 1
                    elif 'concept_prototypes' in key:
                        # concept_prototypes 形状不匹配时，保存到模块的临时缓冲区
                        # 实际加载会在forward时通过插值完成
                        print(f"Note: {key} shape mismatch (checkpoint: {value.shape}, model: {model_state[key].shape}). "
                              f"Will be interpolated during forward pass.")
                        # 找到对应的模块并设置临时缓冲区
                        module_path = '.'.join(key.split('.')[:-1])  # 去掉最后的参数名
                        param_name = key.split('.')[-1]
                        try:
                            # 获取模块对象
                            module = model
                            for attr in module_path.split('.'):
                                module = getattr(module, attr)
                            # 设置临时缓冲区
                            if hasattr(module, '_checkpoint_prototypes'):
                                module._checkpoint_prototypes = value.clone()
                                module._checkpoint_spatial_size = value.shape[-1]  # 保存spatial_size
                                print(f"Saved checkpoint prototypes to {module_path}._checkpoint_prototypes")
                        except Exception as e:
                            print(f"Warning: Could not save checkpoint prototypes for {key}: {e}")
                    else:
                        print(f"Warning: Shape mismatch for {key}: checkpoint {value.shape} vs model {model_state[key].shape}. "
                              f"Will use random initialization.")
            
            # 更新模型状态
            model.load_state_dict(model_state, strict=False)
            print(f"Loaded {dynamic_params_loaded} dynamic parameters from checkpoint.")
        except Exception as e:
            print(f"Warning: Could not initialize/load dynamic parameters: {e}")
            print("Will attempt to load checkpoint anyway (may fail if structure mismatch)...")
    
    trainer = pl.Trainer( max_epochs=opt.epochs,accelerator="gpu",devices=opt.num_gpus,strategy="ddp_find_unused_parameters_true",logger=logger,callbacks=[checkpoint_callback])  # 创建训练器
    
    # 尝试加载checkpoint，如果失败则从头开始训练
    try:
        trainer.fit(model=model, train_dataloaders=trainloader, ckpt_path=ckpt_path)  # 开始训练，如果有checkpoint则从checkpoint恢复
    except (RuntimeError, KeyError) as e:
        error_msg = str(e)
        if "state_dict" in error_msg or "Missing key" in error_msg or "Unexpected key" in error_msg:
            print(f"Warning: Checkpoint structure mismatch. Error: {error_msg}")
            print("Starting training from scratch instead...")
            trainer.fit(model=model, train_dataloaders=trainloader, ckpt_path=None)  # 从头开始训练
        else:
            raise  # 如果是其他错误，重新抛出


if __name__ == '__main__':
    main()



