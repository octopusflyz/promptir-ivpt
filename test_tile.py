# 导入必要的库
import argparse  # 用于解析命令行参数
import subprocess  # 用于执行系统命令，如创建目录
from tqdm import tqdm  # 进度条显示
import numpy as np  # 数值计算库

import torch  # PyTorch深度学习框架
from torch.utils.data import DataLoader  # 数据加载器
import os  # 操作系统接口
import torch.nn as nn  # 神经网络模块
import torch.nn.functional as F  # 神经网络函数

from utils.dataset_utils import DenoiseTestDataset, DerainDehazeDataset  # 数据集工具
from utils.val_utils import AverageMeter, compute_psnr_ssim  # 验证工具
from utils.image_io import save_image_tensor  # 图像输入输出工具
from net.model import PromptIR  # PromptIR模型

import lightning.pytorch as pl  # PyTorch Lightning框架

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
        from torch.optim import AdamW
        from utils.schedulers import LinearWarmupCosineAnnealingLR
        optimizer = AdamW(self.parameters(), lr=2e-4)  # 使用AdamW优化器
        scheduler = LinearWarmupCosineAnnealingLR(optimizer=optimizer,warmup_epochs=15,max_epochs=150)  # 线性预热余弦退火调度器

        return [optimizer],[scheduler]  # 返回优化器和调度器


# 分块处理大图：将图像切分为 tile 大小的块（默认 128×128）
# 重叠处理：块之间有 tile_overlap 的重叠（默认 32）
# 简单平均拼接：使用累加和计数，重叠区域取平均
def tile_eval(model, input_, tile=128, tile_overlap=32):
    # input_: 输入图像张量，形状为 [batch, channels, height, width]
    # tile: 分块大小，默认 128
    b, c, h, w = input_.shape
    tile = min(tile, h, w)
    # 要求 tile 是 8 的倍数（适配网络结构）
    assert tile % 8 == 0, "tile size should be multiple of 8"

    # 计算步长，确保块之间有重叠
    stride = tile - tile_overlap
    # 生成块的索引列表，确保覆盖整个图像
    # h_idx_list 和 w_idx_list：块的起始位置索引
    h_idx_list = list(range(0, h-tile, stride)) + [h-tile]
    w_idx_list = list(range(0, w-tile, stride)) + [w-tile]
    # 初始化累加修复结果E和权重W
    E = torch.zeros(b, c, h, w).type_as(input_)
    W = torch.zeros_like(E)

    # 遍历每个块，处理并累加结果
    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            # 提取当前块的输入图像patch
            in_patch = input_[..., h_idx:h_idx+tile, w_idx:w_idx+tile]
            # 使用模型生成修复结果
            out_patch = model(in_patch)
            # 创建掩码，表示当前块的有效区域
            out_patch_mask = torch.ones_like(out_patch)

            # 将 out_patch 累加到 E 的对应位置，重叠区域会被多次累加
            E[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(out_patch)
            # 将 out_patch_mask 累加到 W 的对应位置，W 记录每个像素被累加的次数
            W[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(out_patch_mask)
    # 按权重平均（重叠区域取平均）        
    restored = E.div_(W)

    restored = torch.clamp(restored, 0, 1)
    return restored


# 分块处理大图（高斯权重混合版本）：将图像切分为 tile 大小的块（默认 128×128）
# 重叠处理：块之间有 tile_overlap 的重叠（默认 32）
# 高斯权重混合：使用高斯权重进行平滑拼接，减少边界伪影
def tile_eval_gaussian(model, input_, tile=128, tile_overlap=32, gaussian_sigma=None):
    # input_: 输入图像张量，形状为 [batch, channels, height, width]
    # tile: 分块大小，默认 128
    # tile_overlap: 块之间的重叠大小，默认 32
    # gaussian_sigma: 高斯标准差，默认为 tile_overlap / 3.0
    b, c, h, w = input_.shape
    tile = min(tile, h, w)
    # 要求 tile 是 8 的倍数（适配网络结构）
    assert tile % 8 == 0, "tile size should be multiple of 8"

    # 计算步长，确保块之间有重叠
    stride = tile - tile_overlap
    # 生成块的索引列表，确保覆盖整个图像
    # h_idx_list 和 w_idx_list：块的起始位置索引
    h_idx_list = list(range(0, h-tile, stride)) + [h-tile]
    w_idx_list = list(range(0, w-tile, stride)) + [w-tile]
    
    # 初始化累加修复结果E和权重W
    E = torch.zeros(b, c, h, w).type_as(input_)
    W = torch.zeros_like(E)

    # 创建混合权重掩码：只在重叠区域使用高斯权重，非重叠区域使用均匀权重
    if gaussian_sigma is None:
        # 使用更大的sigma值，使权重分布更均匀，确保边缘也有合理的权重
        # 使用 tile/4.0 而不是 tile_overlap/3.0，避免边缘权重过低
        gaussian_sigma = tile / 4.0
    
    # 创建坐标网格
    y = torch.arange(tile, dtype=torch.float32, device=input_.device)
    x = torch.arange(tile, dtype=torch.float32, device=input_.device)
    yy, xx = torch.meshgrid(y, x, indexing='ij')
    
    # 计算到中心的距离
    center = tile / 2.0
    dist_squared = (yy - center) ** 2 + (xx - center) ** 2
    
    # 创建高斯权重掩码
    gaussian_mask = torch.exp(-dist_squared / (2 * gaussian_sigma ** 2))
    
    # 计算到边缘的距离（用于判断是否在重叠区域）
    dist_to_edge = torch.min(
        torch.min(yy, tile - 1 - yy),
        torch.min(xx, tile - 1 - xx)
    )
    
    # 只在重叠区域（边缘tile_overlap像素）使用高斯权重，中心区域使用均匀权重
    # 这样可以避免过度削弱非重叠区域的信息
    overlap_region = dist_to_edge < tile_overlap
    mask = torch.where(
        overlap_region,
        gaussian_mask,  # 重叠区域使用高斯权重
        torch.ones_like(gaussian_mask)  # 非重叠区域使用均匀权重（权重为1.0）
    )
    
    gaussian_mask = mask.view(1, 1, tile, tile).type_as(input_)

    # 遍历每个块，处理并累加结果
    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            # 提取当前块的输入图像patch
            in_patch = input_[..., h_idx:h_idx+tile, w_idx:w_idx+tile]
            # 使用模型生成修复结果
            out_patch = model(in_patch)
            
            # 使用高斯权重对输出块进行加权
            weighted_patch = out_patch * gaussian_mask
            weighted_mask = gaussian_mask

            # 将加权后的 out_patch 累加到 E 的对应位置
            E[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(weighted_patch)
            # 将权重掩码累加到 W 的对应位置
            W[..., h_idx:(h_idx+tile), w_idx:(w_idx+tile)].add_(weighted_mask)
    
    # 按权重归一化（重叠区域使用加权平均）
    restored = E.div_(W.clamp(min=1e-8))

    restored = torch.clamp(restored, 0, 1)
    return restored


# 去噪测试函数（使用分块方法）
def test_Denoise_tile(net, dataset, sigma=15, tile_size=128, tile_overlap=32):
    output_path = testopt.output_path + 'denoise_tile/' + str(sigma) + '/'  # 设置输出路径
    subprocess.check_output(['mkdir', '-p', output_path])  # 创建输出目录
    
    dataset.set_sigma(sigma)  # 设置数据集的噪声标准差
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)  # 创建测试数据加载器

    psnr = AverageMeter()  # PSNR平均计
    ssim = AverageMeter()  # SSIM平均计

    with torch.no_grad():  # 禁用梯度计算
        for ([clean_name], degrad_patch, clean_patch) in tqdm(testloader):  # 遍历测试数据
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()  # 将数据移到GPU

            # 使用分块方法处理（高斯权重混合，不需要填充，因为每个块都是 8 的倍数）
            restored = tile_eval_gaussian(net, degrad_patch, tile=tile_size, tile_overlap=tile_overlap)

            # 计算PSNR和SSIM
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)  # 计算PSNR和SSIM

            psnr.update(temp_psnr, N)  # 更新PSNR
            ssim.update(temp_ssim, N)  # 更新SSIM
            save_image_tensor(restored, output_path + clean_name[0] + '.png')  # 保存恢复的图像

        print("Denoise sigma=%d (with tiling): psnr: %.2f, ssim: %.4f" % (sigma, psnr.avg, ssim.avg))  # 打印结果


# 去雨和去雾测试函数（使用分块方法）
def test_Derain_Dehaze_tile(net, dataset, task="derain", tile_size=128, tile_overlap=32):
    output_path = testopt.output_path + task + '_tile/'  # 设置输出路径
    subprocess.check_output(['mkdir', '-p', output_path])  # 创建输出目录

    dataset.set_dataset(task)  # 设置数据集的任务类型
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)  # 创建测试数据加载器

    psnr = AverageMeter()  # PSNR平均计
    ssim = AverageMeter()  # SSIM平均计

    with torch.no_grad():  # 禁用梯度计算
        for ([degraded_name], degrad_patch, clean_patch) in tqdm(testloader):  # 遍历测试数据
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()  # 将数据移到GPU

            # 使用分块方法处理（高斯权重混合，不需要填充，因为每个块都是 8 的倍数）
            restored = tile_eval_gaussian(net, degrad_patch, tile=tile_size, tile_overlap=tile_overlap)

            # 计算PSNR和SSIM
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)  # 计算PSNR和SSIM
            psnr.update(temp_psnr, N)  # 更新PSNR
            ssim.update(temp_ssim, N)  # 更新SSIM

            save_image_tensor(restored, output_path + degraded_name[0] + '.png')  # 保存恢复的图像
        print("%s (with tiling): PSNR: %.2f, SSIM: %.4f" % (task, psnr.avg, ssim.avg))  # 打印结果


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
    
    # 分块参数
    parser.add_argument('--tile_size', type=int, default=128, 
                        help='Tile size for tiling (default: 128)')
    parser.add_argument('--tile_overlap', type=int, default=32, 
                        help='Overlapping of different tiles (default: 32)')
    
    testopt = parser.parse_args()  # 解析参数
    

    # 设置随机种子
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(testopt.cuda)  # 设置CUDA设备

    # 检查点路径
    ckpt_path = "ckpt/" + testopt.ckpt_name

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

    print("CKPT name : {}".format(ckpt_path))  # 打印检查点名称
    print("Using tiling method with Gaussian weighting: tile_size={}, tile_overlap={}".format(
        testopt.tile_size, testopt.tile_overlap))

    net  = PromptIRModel().load_from_checkpoint(ckpt_path).cuda()  # 加载模型并移到GPU
    net.eval()  # 设置为评估模式

    
    
    # 根据模式选择测试任务
    if testopt.mode == 0:  # 去噪模式
        for testset,name in zip(denoise_tests,denoise_splits) :
            print('Start {} testing with tiling (Sigma=15)...'.format(name))  # 开始测试sigma=15
            test_Denoise_tile(net, testset, sigma=15, 
                            tile_size=testopt.tile_size, 
                            tile_overlap=testopt.tile_overlap)

            print('Start {} testing with tiling (Sigma=25)...'.format(name))  # 开始测试sigma=25
            test_Denoise_tile(net, testset, sigma=25, 
                            tile_size=testopt.tile_size, 
                            tile_overlap=testopt.tile_overlap)

            print('Start {} testing with tiling (Sigma=50)...'.format(name))  # 开始测试sigma=50
            test_Denoise_tile(net, testset, sigma=50, 
                            tile_size=testopt.tile_size, 
                            tile_overlap=testopt.tile_overlap)
    elif testopt.mode == 1:  # 去雨模式
        print('Start testing rain streak removal with tiling...')  # 开始测试雨条纹去除
        derain_base_path = testopt.derain_path  # 去雨基础路径
        for name in derain_splits:
            print('Start testing {} rain streak removal with tiling...'.format(name))  # 开始测试特定数据集的雨条纹去除
            testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
            derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建去雨数据集
            test_Derain_Dehaze_tile(net, derain_set, task="derain",
                                  tile_size=testopt.tile_size,
                                  tile_overlap=testopt.tile_overlap)  # 执行去雨测试
    elif testopt.mode == 2:  # 去雾模式（SOTS）
        print('Start testing SOTS with tiling...')  # 开始测试SOTS
        derain_base_path = testopt.derain_path  # 去雨基础路径（复用）
        name = derain_splits[0]  # 使用第一个分割
        testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
        derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建数据集
        test_Derain_Dehaze_tile(net, derain_set, task="SOTS_outdoor",
                              tile_size=testopt.tile_size,
                              tile_overlap=testopt.tile_overlap)  # 执行SOTS户外测试
    elif testopt.mode == 3:  # 全任务模式
        # 去噪测试
        for testset,name in zip(denoise_tests,denoise_splits) :
            print('Start {} testing with tiling (Sigma=15)...'.format(name))
            test_Denoise_tile(net, testset, sigma=15,
                            tile_size=testopt.tile_size,
                            tile_overlap=testopt.tile_overlap)

            print('Start {} testing with tiling (Sigma=25)...'.format(name))
            test_Denoise_tile(net, testset, sigma=25,
                            tile_size=testopt.tile_size,
                            tile_overlap=testopt.tile_overlap)

            print('Start {} testing with tiling (Sigma=50)...'.format(name))
            test_Denoise_tile(net, testset, sigma=50,
                            tile_size=testopt.tile_size,
                            tile_overlap=testopt.tile_overlap)

        # 去雨测试
        derain_base_path = testopt.derain_path  # 去雨基础路径
        print(derain_splits)  # 打印去雨分割
        for name in derain_splits:
            print('Start testing {} rain streak removal with tiling...'.format(name))  # 开始测试雨条纹去除
            testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
            derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建去雨数据集
            test_Derain_Dehaze_tile(net, derain_set, task="derain",
                                  tile_size=testopt.tile_size,
                                  tile_overlap=testopt.tile_overlap)  # 执行去雨测试

        print('Start testing SOTS with tiling...')  # 开始测试SOTS
        test_Derain_Dehaze_tile(net, derain_set, task="dehaze",
                              tile_size=testopt.tile_size,
                              tile_overlap=testopt.tile_overlap)  # 执行去雾测试

