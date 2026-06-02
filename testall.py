# 导入必要的库
import argparse  # 用于解析命令行参数
import subprocess  # 用于执行系统命令，如创建目录
from tqdm import tqdm  # 进度条显示
import numpy as np  # 数值计算库

import torch  # PyTorch深度学习框架
from torch.utils.data import DataLoader  # 数据加载器
import os  # 操作系统接口
import glob  # 文件路径匹配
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
        return psnr.avg, ssim.avg  # 返回PSNR和SSIM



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
        return psnr.avg, ssim.avg  # 返回PSNR和SSIM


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
    parser.add_argument('--start_epoch', type=int, default=0, help='start epoch for testing')  # 开始epoch
    parser.add_argument('--end_epoch', type=int, default=116, help='end epoch for testing')  # 结束epoch
    parser.add_argument('--output_txt', type=str, default="test_results.txt", help='output txt file for results')  # 输出txt文件
    testopt = parser.parse_args()  # 解析参数

    # 保存原始路径
    original_denoise_path = testopt.denoise_path
    original_derain_path = testopt.derain_path
    
    

    

    # 设置随机种子
    np.random.seed(0)
    torch.manual_seed(0) 
    torch.cuda.set_device(testopt.cuda)  # 设置CUDA设备

    # 检查点路径 - 循环测试多个epoch
    ckpt_base_path = "/mnt/netdisk2/zhangyf/workspace/restoration/P2P_extend_start/train_ckpt/tmap_res_5proto_all3_cos_1/"
    output_txt_path = testopt.output_txt
    with open(output_txt_path, 'w') as f:
        f.write("Epoch\tDenoise_Sigma15_PSNR\tDenoise_Sigma15_SSIM\tDenoise_Sigma25_PSNR\tDenoise_Sigma25_SSIM\tDenoise_Sigma50_PSNR\tDenoise_Sigma50_SSIM\tDerain_PSNR\tDerain_SSIM\tDehaze_PSNR\tDehaze_SSIM\n")

    # 数据集分割
    denoise_splits = ["bsd68/"]  # 去噪数据集分割
    derain_splits = ["Rain100L/"]  # 去雨数据集分割

    denoise_tests = []  # 去噪测试数据集列表
    derain_tests = []  # 去雨测试数据集列表

    base_path = testopt.denoise_path  # 去噪基础路径
    for i in denoise_splits:
        testopt.denoise_path = os.path.join(base_path,i)  # 拼接路径
        denoise_testset = DenoiseTestDataset(testopt)  # 创建去噪测试数据集
        denoise_tests.append(denoise_testset)  # 添加到列表

    # 循环测试从start_epoch到end_epoch的检查点
    for epoch in range(testopt.start_epoch, testopt.end_epoch + 1):
        # 查找以 epoch={epoch}-step= 开头的文件
        pattern = os.path.join(ckpt_base_path, f"epoch={epoch}-step=*.ckpt")
        matching_files = glob.glob(pattern)
        
        if not matching_files:
            print(f"警告：未找到 epoch={epoch} 的checkpoint文件，跳过")
            continue
        
        # 使用第一个匹配的文件（如果有多个，按文件名排序取第一个）
        matching_files.sort()
        ckpt_path = matching_files[0]
        
        print(f"Testing CKPT (Epoch {epoch}): {ckpt_path}")  # 打印检查点名称
        
        # 检查文件是否存在
        if not os.path.exists(ckpt_path):
            print(f"警告：文件不存在，跳过: {ckpt_path}")
            continue

        net = PromptIRModel().load_from_checkpoint(ckpt_path).cuda()  # 加载模型并移到GPU
        net.eval()  # 设置为评估模式

    
    
        # 根据模式选择测试任务
        results = []
        if testopt.mode == 0:  # 去噪模式
            for testset,name in zip(denoise_tests,denoise_splits) :
                print('Start {} testing Sigma=15...'.format(name))  # 开始测试sigma=15
                psnr15, ssim15 = test_Denoise(net, testset, sigma=15)
                results.extend([psnr15, ssim15])

                print('Start {} testing Sigma=25...'.format(name))  # 开始测试sigma=25
                psnr25, ssim25 = test_Denoise(net, testset, sigma=25)
                results.extend([psnr25, ssim25])

                print('Start {} testing Sigma=50...'.format(name))  # 开始测试sigma=50
                psnr50, ssim50 = test_Denoise(net, testset, sigma=50)
                results.extend([psnr50, ssim50])
            # 填充去雨和去雾结果为0
            results.extend([0, 0, 0, 0])
        elif testopt.mode == 1:  # 去雨模式
            print('Start testing rain streak removal...')  # 开始测试雨条纹去除
            for name in derain_splits:
                print('Start testing {} rain streak removal...'.format(name))  # 开始测试特定数据集的雨条纹去除
                testopt.derain_path = os.path.join(original_derain_path, name.rstrip('/')) + '/'  # 设置正确的路径，确保以/结尾
                derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建去雨数据集
                psnr_derain, ssim_derain = test_Derain_Dehaze(net, derain_set, task="derain")  # 执行去雨测试
            # 填充去噪和去雾结果为0
            results.extend([0, 0, 0, 0, 0, 0, psnr_derain, ssim_derain, 0, 0])
        elif testopt.mode == 2:  # 去雾模式（SOTS）
            print('Start testing SOTS...')  # 开始测试SOTS
            testopt.derain_path = original_derain_path  # 使用原始路径
            derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建数据集
            psnr_dehaze, ssim_dehaze = test_Derain_Dehaze(net, derain_set, task="SOTS_outdoor")  # 执行SOTS户外测试
            # 填充去噪和去雨结果为0
            results.extend([0, 0, 0, 0, 0, 0, 0, 0, psnr_dehaze, ssim_dehaze])
        elif testopt.mode == 3:  # 全任务模式
            # 去噪测试
            for testset,name in zip(denoise_tests,denoise_splits) :
                print('Start {} testing Sigma=15...'.format(name))
                psnr15, ssim15 = test_Denoise(net, testset, sigma=15)
                results.extend([psnr15, ssim15])

                print('Start {} testing Sigma=25...'.format(name))
                psnr25, ssim25 = test_Denoise(net, testset, sigma=25)
                results.extend([psnr25, ssim25])

                print('Start {} testing Sigma=50...'.format(name))
                psnr50, ssim50 = test_Denoise(net, testset, sigma=50)
                results.extend([psnr50, ssim50])

            # 去雨测试
            print(derain_splits)  # 打印去雨分割
            for name in derain_splits:
                print('Start testing {} rain streak removal...'.format(name))  # 开始测试雨条纹去除
                testopt.derain_path = os.path.join(original_derain_path, name.rstrip('/')) + '/'  # 设置正确的路径，确保以/结尾
                derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建去雨数据集
                psnr_derain, ssim_derain = test_Derain_Dehaze(net, derain_set, task="derain")  # 执行去雨测试
                results.extend([psnr_derain, ssim_derain])

            print('Start testing SOTS...')  # 开始测试SOTS
            testopt.derain_path = original_derain_path  # 重置为原始路径
            psnr_dehaze, ssim_dehaze = test_Derain_Dehaze(net, derain_set, task="dehaze")  # 执行去雾测试
            results.extend([psnr_dehaze, ssim_dehaze])

        # 将结果写入txt文件
        with open(output_txt_path, 'a') as f:
            f.write(f"{epoch}\t" + "\t".join(f"{r:.4f}" if isinstance(r, float) else str(r) for r in results) + "\n")
