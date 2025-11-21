# 导入必要的库
import argparse  # 用于解析命令行参数
import subprocess  # 用于执行系统命令，如创建目录
from tqdm import tqdm  # 进度条显示
import numpy as np  # 数值计算库

import torch  # PyTorch深度学习框架
from torch.utils.data import DataLoader  # 数据加载器
import os  # 操作系统接口
import torch.nn as nn  # 神经网络模块

from utils.dataset_utils import DenoiseTestDataset, DerainDehazeDataset  # 数据集工具
from utils.val_utils import AverageMeter, compute_psnr_ssim  # 验证工具
from utils.image_io import save_image_tensor  # 图像输入输出工具
from net.model import PromptIR  # PromptIR模型

import lightning.pytorch as pl  # PyTorch Lightning框架
import torch.nn.functional as F  # 神经网络函数

# PromptIR模型类，继承自PyTorch Lightning的LightningModule
class PromptIRModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        # 明确指定use_ivpt=True，确保测试时模型结构与训练时一致
        # 如果checkpoint是用use_ivpt=True训练的，这里也必须设置为True
        self.net = PromptIR(decoder=True, use_ivpt=True)  # 初始化PromptIR网络，启用解码器和IVPT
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



# 去噪测试函数
def test_Denoise(net, dataset, sigma=15):
    output_path = testopt.output_path + 'denoise/' + str(sigma) + '/'  # 设置输出路径
    subprocess.check_output(['mkdir', '-p', output_path])  # 创建输出目录
    

    dataset.set_sigma(sigma)  # 设置数据集的噪声标准差
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)  # 创建测试数据加载器

    psnr = AverageMeter()  # PSNR平均计
    ssim = AverageMeter()  # SSIM平均计

    with torch.no_grad():  # 禁用梯度计算
        for ([clean_name], degrad_patch, clean_patch) in tqdm(testloader):  # 遍历测试数据
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()  # 将数据移到GPU

            restored = net(degrad_patch)  # 通过网络恢复图像
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)  # 计算PSNR和SSIM

            psnr.update(temp_psnr, N)  # 更新PSNR
            ssim.update(temp_ssim, N)  # 更新SSIM
            save_image_tensor(restored, output_path + clean_name[0] + '.png')  # 保存恢复的图像

        print("Denoise sigma=%d: psnr: %.2f, ssim: %.4f" % (sigma, psnr.avg, ssim.avg))  # 打印结果



# 去雨和去雾测试函数
def test_Derain_Dehaze(net, dataset, task="derain"):
    output_path = testopt.output_path + task + '/'  # 设置输出路径
    subprocess.check_output(['mkdir', '-p', output_path])  # 创建输出目录

    dataset.set_dataset(task)  # 设置数据集的任务类型
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)  # 创建测试数据加载器

    psnr = AverageMeter()  # PSNR平均计
    ssim = AverageMeter()  # SSIM平均计

    with torch.no_grad():  # 禁用梯度计算
        for ([degraded_name], degrad_patch, clean_patch) in tqdm(testloader):  # 遍历测试数据
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()  # 将数据移到GPU

            restored = net(degrad_patch)  # 通过网络恢复图像
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)  # 计算PSNR和SSIM
            psnr.update(temp_psnr, N)  # 更新PSNR
            ssim.update(temp_ssim, N)  # 更新SSIM

            save_image_tensor(restored, output_path + degraded_name[0] + '.png')  # 保存恢复的图像
        print("PSNR: %.2f, SSIM: %.4f" % (psnr.avg, ssim.avg))  # 打印结果


# 主程序入口
if __name__ == '__main__':
    parser = argparse.ArgumentParser()  # 创建参数解析器
    # Input Parameters
    # 输入参数
    parser.add_argument('--cuda', type=int, default=0)  # CUDA设备ID
    parser.add_argument('--mode', type=int, default=0,
                        help='0 for denoise, 1 for derain, 2 for dehaze, 3 for all-in-one')  # 模式选择：0去噪，1去雨，2去雾，3全任务

    parser.add_argument('--denoise_path', type=str, default="test/denoise/", help='save path of test noisy images')  # 去噪测试图像保存路径
    parser.add_argument('--derain_path', type=str, default="test/derain/", help='save path of test raining images')  # 去雨测试图像保存路径
    parser.add_argument('--dehaze_path', type=str, default="test/dehaze/", help='save path of test hazy images')  # 去雾测试图像保存路径
    parser.add_argument('--output_path', type=str, default="output/", help='output save path')  # 输出保存路径
    parser.add_argument('--ckpt_name', type=str, default="model.ckpt", help='checkpoint save path')  # 检查点保存路径
    testopt = parser.parse_args()  # 解析参数
    
    

    

    # 设置随机种子
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(testopt.cuda)  # 设置CUDA设备

    # 检查点路径
    ckpt_path = "ckpt/" + testopt.ckpt_name

    # 数据集分割
    denoise_splits = ["bsd68/"]  # 去噪数据集分割
    derain_splits = ["Rain100L_256/"]  # 去雨数据集分割

    denoise_tests = []  # 去噪测试数据集列表
    derain_tests = []  # 去雨测试数据集列表

    base_path = testopt.denoise_path  # 去噪基础路径
    for i in denoise_splits:
        testopt.denoise_path = os.path.join(base_path,i)  # 拼接路径
        denoise_testset = DenoiseTestDataset(testopt)  # 创建去噪测试数据集
        denoise_tests.append(denoise_testset)  # 添加到列表

    print("CKPT name : {}".format(ckpt_path))  # 打印检查点名称

    # 问题：checkpoint中保存了动态初始化的参数（concept_prototypes, channel_bias）
    # 但这些参数在模型第一次forward之前不存在，直接加载会报错
    # 解决方案：先创建模型并执行一次dummy forward来初始化动态参数，然后再加载checkpoint
    
    # 步骤1：创建模型并移到GPU
    net = PromptIRModel().cuda()
    net.eval()  # 设置为评估模式
    
    # 步骤2：执行一次dummy forward来初始化动态参数（concept_prototypes, channel_bias等）
    # 这些参数在forward中会根据输入特征图的尺寸动态创建
    print("Initializing dynamic parameters with dummy forward pass...")
    with torch.no_grad():
        # 创建一个dummy输入（batch_size=1, channels=3, height=128, width=128）
        # 尺寸应该与训练时使用的patch_size一致（默认128）
        dummy_input = torch.randn(1, 3, 128, 128).cuda()
        _ = net(dummy_input)  # 执行forward，触发动态参数的初始化
    
    # 步骤3：加载checkpoint
    # 使用strict=False来忽略不匹配的参数（如果有的话）
    print("Loading checkpoint...")
    try:
        # 加载checkpoint文件
        checkpoint = torch.load(ckpt_path, map_location='cuda')
        # 使用strict=False加载，允许部分参数不匹配
        missing_keys, unexpected_keys = net.load_state_dict(checkpoint['state_dict'], strict=False)
        
        # 打印缺失的key（这些参数会使用随机初始化）
        if missing_keys:
            print(f"Warning: Missing keys (will use random initialization): {len(missing_keys)} keys")
            # 只显示前5个，避免输出过长
            for key in list(missing_keys)[:5]:
                print(f"  - {key}")
            if len(missing_keys) > 5:
                print(f"  ... and {len(missing_keys) - 5} more")
        
        # 打印意外的key（checkpoint中有但模型不需要的参数，会被忽略）
        if unexpected_keys:
            print(f"Info: Unexpected keys in checkpoint (ignored): {len(unexpected_keys)} keys")
            # 只显示前5个
            for key in list(unexpected_keys)[:5]:
                print(f"  - {key}")
            if len(unexpected_keys) > 5:
                print(f"  ... and {len(unexpected_keys) - 5} more")
        
        print("Checkpoint loaded successfully!")
        
    except Exception as e:
        print(f"Error loading checkpoint: {e}")
        print("Trying alternative loading method...")
        # 备用方法：如果上面的方法失败，尝试直接使用load_from_checkpoint
        # 但需要确保动态参数已初始化（通过上面的dummy forward）
        net = PromptIRModel.load_from_checkpoint(ckpt_path, strict=False).cuda()
        net.eval()

    
    
    # 根据模式选择测试任务
    if testopt.mode == 0:  # 去噪模式
        for testset,name in zip(denoise_tests,denoise_splits) :
            print('Start {} testing Sigma=15...'.format(name))  # 开始测试sigma=15
            test_Denoise(net, testset, sigma=15)

            print('Start {} testing Sigma=25...'.format(name))  # 开始测试sigma=25
            test_Denoise(net, testset, sigma=25)

            print('Start {} testing Sigma=50...'.format(name))  # 开始测试sigma=50
            test_Denoise(net, testset, sigma=50)
    elif testopt.mode == 1:  # 去雨模式
        print('Start testing rain streak removal...')  # 开始测试雨条纹去除
        derain_base_path = testopt.derain_path  # 去雨基础路径
        for name in derain_splits:
            print('Start testing {} rain streak removal...'.format(name))  # 开始测试特定数据集的雨条纹去除
            testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
            derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建去雨数据集
            test_Derain_Dehaze(net, derain_set, task="derain")  # 执行去雨测试
    elif testopt.mode == 2:  # 去雾模式（SOTS）
        print('Start testing SOTS...')  # 开始测试SOTS
        derain_base_path = testopt.derain_path  # 去雨基础路径（复用）
        name = derain_splits[0]  # 使用第一个分割
        testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
        derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建数据集
        test_Derain_Dehaze(net, derain_set, task="SOTS_outdoor")  # 执行SOTS户外测试
    elif testopt.mode == 3:  # 全任务模式
        # 去噪测试
        for testset,name in zip(denoise_tests,denoise_splits) :
            print('Start {} testing Sigma=15...'.format(name))
            test_Denoise(net, testset, sigma=15)

            print('Start {} testing Sigma=25...'.format(name))
            test_Denoise(net, testset, sigma=25)

            print('Start {} testing Sigma=50...'.format(name))
            test_Denoise(net, testset, sigma=50)

        # 去雨测试
        derain_base_path = testopt.derain_path  # 去雨基础路径
        print(derain_splits)  # 打印去雨分割
        for name in derain_splits:
            print('Start testing {} rain streak removal...'.format(name))  # 开始测试雨条纹去除
            testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
            derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建去雨数据集
            test_Derain_Dehaze(net, derain_set, task="derain")  # 执行去雨测试

        print('Start testing SOTS...')  # 开始测试SOTS
        test_Derain_Dehaze(net, derain_set, task="dehaze")  # 执行去雾测试
