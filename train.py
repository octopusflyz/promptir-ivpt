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
        self.net = PromptIR(decoder=True)  # 初始化PromptIR网络，启用解码器
        self.loss_fn  = nn.L1Loss()  # 使用L1损失函数
    
    def forward(self,x):
        return self.net(x)  # 前向传播
    
    def training_step(self, batch, batch_idx):
        # training_step defines the train loop.
        # it is independent of forward
        # training_step定义训练循环
        # 它独立于forward
        ([clean_name, de_id], degrad_patch, clean_patch) = batch  # 解包批次数据
        restored = self.net(degrad_patch)  # 通过网络恢复图像

        loss = self.loss_fn(restored,clean_patch)  # 计算损失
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

    trainer = pl.Trainer( max_epochs=opt.epochs,accelerator="gpu",devices=opt.num_gpus,strategy="ddp_find_unused_parameters_true",logger=logger,callbacks=[checkpoint_callback])  # 创建训练器
    trainer.fit(model=model, train_dataloaders=trainloader, ckpt_path=ckpt_path)  # 开始训练，如果有checkpoint则从checkpoint恢复


if __name__ == '__main__':
    main()



