# 导入必要的库
import subprocess  # 用于执行系统命令
from tqdm import tqdm  # 进度条显示
import os  # 用于文件操作
import json  # 用于保存配置
from datetime import datetime  # 用于时间戳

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
        # 使用全局变量SIMILARITY_WEIGHT，不再通过参数传入
        # 这样确保模型初始化时总是使用相同的值，参数顺序一致
        self.net = PromptIR(decoder=True)  # 使用全局变量SIMILARITY_WEIGHT
        self.loss_fn  = nn.L1Loss()  # 使用L1损失函数
    
    def forward(self,x):
        return self.net(x)  # 前向传播
    
    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        # training_step定义训练循环
        # 它独立于forward
        ([clean_name, de_id], degrad_patch, clean_patch) = batch  # 解包批次数据
        
        # ========== 关键修改：将de_id转换为tensor并传递到网络 ==========
        # 将de_id转换为tensor，用于选择对应的prototypes组
        if isinstance(de_id, list):
            task_id = torch.tensor(de_id, device=degrad_patch.device, dtype=torch.long)  # (B,)
        elif isinstance(de_id, torch.Tensor):
            task_id = de_id.to(degrad_patch.device).long()
        else:
            # 如果格式不对，尝试转换
            task_id = torch.tensor([de_id] if not isinstance(de_id, list) else de_id, 
                                  device=degrad_patch.device, dtype=torch.long)
        
        # 传递task_id到网络（训练时）
        restored = self.net(degrad_patch, task_id=task_id)  # 通过网络恢复图像
        # ============================================================

        loss = self.loss_fn(restored, clean_patch)  # 计算损失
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


def save_training_config(opt, config_file_path):
    """
    保存训练配置到文件，包括超参数和关键代码文件内容
    
    Args:
        opt: 配置对象
        config_file_path: 配置文件保存路径
    """
    config_dict = vars(opt)  # 将Namespace转换为字典
    config_dict['timestamp'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    
    # 读取关键代码文件内容
    code_files = {
        'net/model.py': 'net/model.py',
        'net/prototype_based_prompt.py': 'net/prototype_based_prompt.py'
    }
    
    code_contents = {}
    # 获取当前脚本所在目录（workspace/restoration/PromptIR+IVPT）
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    for key, file_path in code_files.items():
        try:
            # 尝试多种路径
            possible_paths = [
                file_path,  # 相对路径
                os.path.join(current_dir, file_path),  # 基于train.py所在目录
            ]
            
            content = None
            for path in possible_paths:
                abs_path = os.path.abspath(path)
                if os.path.exists(abs_path):
                    with open(abs_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    break
            
            if content is not None:
                code_contents[key] = content
            else:
                code_contents[key] = f"File not found: {file_path}"
        except Exception as e:
            code_contents[key] = f"Error reading file {file_path}: {str(e)}"
    
    config_dict['code_files'] = code_contents
    
    # 保存为txt格式（人类可读）
    with open(config_file_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("Training Configuration\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Timestamp: {config_dict['timestamp']}\n\n")
        f.write("-" * 80 + "\n")
        f.write("Hyperparameters:\n")
        f.write("-" * 80 + "\n")
        for key, value in config_dict.items():
            if key not in ['timestamp', 'code_files']:
                f.write(f"{key}: {value}\n")
        
        # 保存代码文件内容
        f.write("\n" + "=" * 80 + "\n")
        f.write("Code Files Content\n")
        f.write("=" * 80 + "\n\n")
        for file_key, content in code_contents.items():
            f.write(f"\n{'=' * 80}\n")
            f.write(f"File: {file_key}\n")
            f.write(f"{'=' * 80}\n\n")
            f.write(content)
            f.write(f"\n\n{'=' * 80}\n")
    
    # 同时保存为JSON格式（便于程序读取）
    json_path = config_file_path.replace('.txt', '.json')
    # JSON中只保存超参数，代码内容在txt文件中
    json_dict = {k: v for k, v in config_dict.items() if k != 'code_files'}
    json_dict['code_files'] = list(code_contents.keys())  # 只保存文件名列表
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(json_dict, f, indent=4, ensure_ascii=False)
    
    print(f"Training configuration saved to: {config_file_path}")
    print(f"Training configuration (JSON) saved to: {json_path}")
    print(f"Code files saved: {list(code_contents.keys())}")





# 主函数
def main():
    torch.backends.cudnn.benchmark = True  # 启用优化算法，以提高内存使用效

    print("Options")  # 打印选项
    print(opt)  # 显示配置选项
    
    # 保存训练配置到文件
    os.makedirs(opt.ckpt_dir, exist_ok=True)
    config_file_path = os.path.join(opt.ckpt_dir, "training_config.txt")
    save_training_config(opt, config_file_path)
    
    if opt.wblogger is not None:
        logger  = WandbLogger(project=opt.wblogger,name="PromptIR-Train")  # 使用Wandb日志记录器
    else:
        logger = TensorBoardLogger(save_dir = "logs/")  # 使用TensorBoard日志记录器

    trainset = PromptTrainDataset(opt)  # 创建训练数据集
    checkpoint_callback = ModelCheckpoint(dirpath = opt.ckpt_dir,every_n_epochs = opt.save_every_n_epochs,save_top_k=-1)  # 模型检查点回调，每save_every_n_epochs保存
    trainloader = DataLoader(trainset, batch_size=opt.batch_size, pin_memory=True, shuffle=True,
                             drop_last=True, num_workers=opt.num_workers)  # 创建训练数据加载器
    
    # 先初始化模型，确保模型结构在查找checkpoint之前就已经确定
    # 这样可以确保参数顺序一致，与 PromptIR 项目的做法一致
    model = PromptIRModel()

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

    trainer = pl.Trainer( max_epochs=opt.epochs,accelerator="gpu",devices=opt.num_gpus,strategy="ddp_find_unused_parameters_true",logger=logger,callbacks=[checkpoint_callback])  # 创建训练器
    trainer.fit(model=model, train_dataloaders=trainloader, ckpt_path=ckpt_path)  # 开始训练，如果有checkpoint则从checkpoint恢复


if __name__ == '__main__':
    main()



