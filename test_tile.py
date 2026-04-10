# 导入必要的库
import argparse  # 用于解析命令行参数
import subprocess  # 用于执行系统命令，如创建目录
from tqdm import tqdm  # 进度条显示
import numpy as np  # 数值计算库
import time  # 时间统计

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
from utils.simple_visualize import visualize_prototype_channels_cumulative, visualize_all_tasks_cumulative, visualize_derain_three_layers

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
        # 根据overlap大小自适应调整sigma值，使权重分布更合理
        # overlap越大，使用更大的sigma使权重分布更平滑
        if tile_overlap >= 64:
            gaussian_sigma = tile_overlap / 2.0  # overlap=64时，sigma=32，使权重更均匀
        elif tile_overlap >= 48:
            gaussian_sigma = tile_overlap / 2.5  # overlap=48时，sigma≈19.2
        elif tile_overlap >= 32:
            gaussian_sigma = tile / 4.0  # overlap=32时，sigma=32（默认值）
        else:
            gaussian_sigma = tile / 4.0  # 默认值
    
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


# 网格中心裁剪策略（优化版）：每个窗口划分为4×4网格，只保留中间2×2网格
# 步长 = center_size（64），确保相邻窗口的中心区域连续，边缘窗口使用完整窗口覆盖
def tile_eval_grid_center(model, input_, tile=128, grid_size=4, center_grids=2, stride_ratio=0.75):
    """
    网格中心裁剪策略（优化版）
    - tile: 窗口大小（默认128）
    - grid_size: 网格划分（默认4×4）
    - center_grids: 保留的中心网格数（默认2×2）
    - stride_ratio: 已废弃，步长现在固定为 center_size 以确保中心区域连续
    """
    b, c, h, w = input_.shape
    tile = min(tile, h, w)
    assert tile % 8 == 0, "tile size should be multiple of 8"
    assert tile % grid_size == 0, "tile should be divisible by grid_size"
    
    # 计算每个网格的大小
    grid_cell_size = tile // grid_size  # 128 // 4 = 32
    
    # 计算中心区域的偏移量和大小
    center_offset = (grid_size - center_grids) // 2 * grid_cell_size  # (4-2)//2 * 32 = 32
    center_size = center_grids * grid_cell_size  # 2 * 32 = 64
    
    # 计算步长：使用 center_size 作为步长，确保相邻窗口的中心区域连续
    # 窗口在位置 h_idx，中心区域从 h_idx+32 到 h_idx+96
    # 下一个窗口应该在 h_idx+64，中心区域从 h_idx+64+32=96 开始，正好连续
    stride = center_size  # 64，而不是 tile * stride_ratio
    
    # 初始化输出和覆盖标记
    restored = torch.zeros(b, c, h, w).type_as(input_)
    covered = torch.zeros(b, 1, h, w, dtype=torch.bool, device=input_.device)
    
    # 生成窗口索引：使用 center_size 作为步长，确保中心区域连续
    # 从 0 开始，每次移动 center_size，最后一个窗口位置确保覆盖到边界
    if h > tile:
        h_idx_list = list(range(0, h-tile, stride)) + [h-tile]
    else:
        h_idx_list = [0]
    
    if w > tile:
        w_idx_list = list(range(0, w-tile, stride)) + [w-tile]
    else:
        w_idx_list = [0]
    
    # 处理所有窗口
    for h_idx in h_idx_list:
        for w_idx in w_idx_list:
            # 提取窗口
            in_patch = input_[..., h_idx:h_idx+tile, w_idx:w_idx+tile]
            out_patch = model(in_patch)
            
            # 判断是否为边缘窗口（第一行、最后一行、第一列、最后一列）
            is_first_row = (h_idx == 0)
            is_last_row = (h_idx == h_idx_list[-1])
            is_first_col = (w_idx == 0)
            is_last_col = (w_idx == w_idx_list[-1])
            
            # 边缘窗口：按网格级别处理
            # 每个窗口划分为 4×4 网格，中心 2×2 网格一定保留
            # 角落窗口：保留两条边上的网格
            #   - 左上角：(0,0), (0,1), (0,2), (1,0), (2,0)
            #   - 左下角：(1,0), (2,0), (3,0), (3,1), (3,2)
            #   - 右上角：(0,1), (0,2), (0,3), (1,3), (2,3)
            #   - 右下角：(1,3), (2,3), (3,1), (3,2), (3,3)
            # 边界窗口：保留一条边上的中间两个网格（如左边中间保留 (0,1), (0,2)）
            if is_first_row or is_last_row or is_first_col or is_last_col:
                # 计算中心区域在窗口中的位置（网格 [1,1], [1,2], [2,1], [2,2]）
                center_h_start_in_win = center_offset  # 32
                center_h_end_in_win = center_offset + center_size  # 96
                center_w_start_in_win = center_offset  # 32
                center_w_end_in_win = center_offset + center_size  # 96
                
                # 计算中心区域在图像中的位置
                center_h_start_img = h_idx + center_offset
                center_h_end_img = min(h, h_idx + center_offset + center_size)
                center_w_start_img = w_idx + center_offset
                center_w_end_img = min(w, w_idx + center_offset + center_size)
                
                # 1. 先处理中心 2×2 网格（一定保留）
                center_patch_h = center_h_end_img - center_h_start_img
                center_patch_w = center_w_end_img - center_w_start_img
                center_patch = out_patch[..., 
                                         center_h_start_in_win:center_h_start_in_win + center_patch_h,
                                         center_w_start_in_win:center_w_start_in_win + center_patch_w]
                restored[..., center_h_start_img:center_h_end_img, center_w_start_img:center_w_end_img] = center_patch
                covered[..., center_h_start_img:center_h_end_img, center_w_start_img:center_w_end_img] = True
                
                # 2. 处理边缘网格
                # 判断是否为角落窗口
                is_corner = (is_first_row or is_last_row) and (is_first_col or is_last_col)
                
                # 遍历窗口内的每个网格
                for grid_i in range(grid_size):
                    for grid_j in range(grid_size):
                        # 计算网格在窗口中的位置
                        grid_h_start_in_win = grid_i * grid_cell_size
                        grid_h_end_in_win = min(tile, (grid_i + 1) * grid_cell_size)
                        grid_w_start_in_win = grid_j * grid_cell_size
                        grid_w_end_in_win = min(tile, (grid_j + 1) * grid_cell_size)
                        
                        # 计算网格在图像中的位置
                        grid_h_start_img = h_idx + grid_h_start_in_win
                        grid_h_end_img = min(h, h_idx + grid_h_end_in_win)
                        grid_w_start_img = w_idx + grid_w_start_in_win
                        grid_w_end_img = min(w, w_idx + grid_w_end_in_win)
                        
                        # 跳过中心 2×2 网格（已经处理过）
                        if (center_h_start_in_win <= grid_h_start_in_win < center_h_end_in_win and
                            center_w_start_in_win <= grid_w_start_in_win < center_w_end_in_win):
                            continue
                        
                        # 判断该网格是否应该保留
                        should_keep = False
                        
                        if is_corner:
                            # 角落窗口：根据具体位置选择不同的网格
                            if is_first_row and is_first_col:
                                # 左上角：(0,0), (0,1), (0,2), (1,0), (2,0)
                                if grid_i == 0 and grid_j < 3:  # 第一行的前三个网格
                                    should_keep = True
                                elif grid_j == 0 and grid_i > 0 and grid_i < 3:  # 第一列的前两个网格（排除第一行）
                                    should_keep = True
                            elif is_last_row and is_first_col:
                                # 左下角：(1,0), (2,0), (3,0), (3,1), (3,2)
                                if grid_i == grid_size - 1 and grid_j < 3:  # 最后一行的前三个网格
                                    should_keep = True
                                elif grid_j == 0 and grid_i > 0 and grid_i < grid_size - 1:  # 第一列的前两个网格（排除最后一行）
                                    should_keep = True
                            elif is_first_row and is_last_col:
                                # 右上角：(0,1), (0,2), (0,3), (1,3), (2,3)
                                if grid_i == 0 and grid_j > 0:  # 第一行的后三个网格
                                    should_keep = True
                                elif grid_j == grid_size - 1 and grid_i > 0 and grid_i < 3:  # 最后一列的前两个网格（排除第一行）
                                    should_keep = True
                            elif is_last_row and is_last_col:
                                # 右下角：(1,3), (2,3), (3,1), (3,2), (3,3)
                                if grid_i == grid_size - 1 and grid_j > 0:  # 最后一行的后三个网格
                                    should_keep = True
                                elif grid_j == grid_size - 1 and grid_i > 0 and grid_i < grid_size - 1:  # 最后一列的前两个网格（排除最后一行）
                                    should_keep = True
                        else:
                            # 边界窗口（非角落）：只保留一条边上的中间两个网格
                            if is_first_row:
                                # 第一行的中间两个网格（grid_j = 1, 2，即 [0,1] 和 [0,2]）
                                if grid_i == 0 and grid_j in [1, 2]:
                                    should_keep = True
                            elif is_last_row:
                                # 最后一行的中间两个网格（grid_j = 1, 2，即 [3,1] 和 [3,2]）
                                if grid_i == grid_size - 1 and grid_j in [1, 2]:
                                    should_keep = True
                            
                            if is_first_col:
                                # 第一列的中间两个网格（grid_i = 1, 2，即 [1,0] 和 [2,0]）
                                if grid_j == 0 and grid_i in [1, 2]:
                                    should_keep = True
                            elif is_last_col:
                                # 最后一列的中间两个网格（grid_i = 1, 2，即 [1,3] 和 [2,3]）
                                if grid_j == grid_size - 1 and grid_i in [1, 2]:
                                    should_keep = True
                        
                        # 如果应该保留，则填充该网格
                        if should_keep:
                            # 提取该网格的内容
                            grid_patch_h = grid_h_end_img - grid_h_start_img
                            grid_patch_w = grid_w_end_img - grid_w_start_img
                            grid_patch = out_patch[..., 
                                                  grid_h_start_in_win:grid_h_start_in_win + grid_patch_h,
                                                  grid_w_start_in_win:grid_w_start_in_win + grid_patch_w]
                            
                            # 检查该网格区域是否已被覆盖
                            grid_covered = covered[..., grid_h_start_img:grid_h_end_img, grid_w_start_img:grid_w_end_img]
                            
                            # 只填充未覆盖的部分
                            if not grid_covered.all():
                                grid_uncovered = ~grid_covered
                                grid_uncovered_expanded = grid_uncovered.expand(-1, grid_patch.shape[1], -1, -1)
                                
                                restored[..., grid_h_start_img:grid_h_end_img, grid_w_start_img:grid_w_end_img] = torch.where(
                                    grid_uncovered_expanded,
                                    grid_patch,
                                    restored[..., grid_h_start_img:grid_h_end_img, grid_w_start_img:grid_w_end_img]
                                )
                                covered[..., grid_h_start_img:grid_h_end_img, grid_w_start_img:grid_w_end_img] = True
            else:
                # 内部窗口：优先使用中心 2×2 网格区域
                center_patch = out_patch[..., center_offset:center_offset+center_size,
                                          center_offset:center_offset+center_size]
                
                # 计算中心区域在原始图像中的位置
                h_start_center = h_idx + center_offset
                h_end_center = min(h, h_start_center + center_size)
                w_start_center = w_idx + center_offset
                w_end_center = min(w, w_start_center + center_size)
                
                # 调整patch大小以适应边界
                patch_h_size = h_end_center - h_start_center
                patch_w_size = w_end_center - w_start_center
                
                center_patch_cropped = center_patch[..., :patch_h_size, :patch_w_size]
                
                # 直接赋值中心区域（因为中心区域不重叠）
                restored[..., h_start_center:h_end_center, w_start_center:w_end_center] = center_patch_cropped
                covered[..., h_start_center:h_end_center, w_start_center:w_end_center] = True
                
                # 填充窗口范围内的未覆盖区域（用窗口的对应部分）
                h_start_win = h_idx
                h_end_win = min(h, h_idx + tile)
                w_start_win = w_idx
                w_end_win = min(w, w_idx + tile)
                
                # 检查窗口范围内是否有未覆盖的像素（向量化操作）
                win_covered = covered[..., h_start_win:h_end_win, w_start_win:w_end_win]  # [b, 1, h_win, w_win]
                win_uncovered = ~win_covered  # [b, 1, h_win, w_win]
                
                if win_uncovered.any():
                    # 提取窗口的对应区域
                    win_patch = out_patch[..., :h_end_win-h_start_win, :w_end_win-w_start_win]
                    
                    # 向量化填充：只填充未覆盖的部分
                    # win_uncovered: [b, 1, h_win, w_win], win_patch: [b, c, h_win, w_win]
                    # 使用掩码直接赋值，避免循环
                    win_uncovered_expanded = win_uncovered.expand(-1, win_patch.shape[1], -1, -1)  # [b, c, h_win, w_win]
                    restored[..., h_start_win:h_end_win, w_start_win:w_end_win] = torch.where(
                        win_uncovered_expanded,
                        win_patch,
                        restored[..., h_start_win:h_end_win, w_start_win:w_end_win]
                    )
                    covered[..., h_start_win:h_end_win, w_start_win:w_end_win] = True
    
    # 检查是否还有未覆盖区域（理论上不应该有，但保留检查）
    uncovered = ~covered.squeeze(1)  # [b, h, w]
    
    if uncovered.any():
        # 如果还有未覆盖区域，使用最近邻填充（但这种情况应该很少）
        print(f"Warning: {uncovered.sum().item()} pixels still uncovered, using nearest neighbor fill")
        for b_idx in range(b):
            uncovered_mask = uncovered[b_idx]
            if not uncovered_mask.any():
                continue
            
            uncovered_coords = torch.nonzero(uncovered_mask, as_tuple=False)
            
            # 简化的最近邻填充：使用最近的已覆盖像素
            for coord in uncovered_coords:
                y, x = coord[0].item(), coord[1].item()
                
                # 找到最近的已覆盖像素
                covered_mask = covered[b_idx, 0]
                covered_coords = torch.nonzero(covered_mask, as_tuple=False).float()
                
                if covered_coords.shape[0] > 0:
                    distances = torch.norm(covered_coords - torch.tensor([[y, x]], device=covered_coords.device), dim=1)
                    nearest_idx = distances.argmin()
                    nearest_y, nearest_x = covered_coords[nearest_idx].long()
                    restored[b_idx, :, y, x] = restored[b_idx, :, nearest_y, nearest_x]
    
    return restored.clamp(0, 1)


# 去噪测试函数（使用分块方法）
def test_Denoise_tile(net, dataset, sigma=15, tile_size=128, tile_overlap=32, stitch_method='gaussian'):
    output_path = testopt.output_path + 'denoise_tile/' + str(sigma) + '/'  # 设置输出路径
    subprocess.check_output(['mkdir', '-p', output_path])  # 创建输出目录
    
    dataset.set_sigma(sigma)  # 设置数据集的噪声标准差
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)  # 创建测试数据加载器

    psnr = AverageMeter()  # PSNR平均计
    ssim = AverageMeter()  # SSIM平均计
    inference_times = []  # 推理时间列表

    with torch.no_grad():  # 禁用梯度计算
        for ([clean_name], degrad_patch, clean_patch) in tqdm(testloader):  # 遍历测试数据
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()  # 将数据移到GPU

            # 记录推理时间
            torch.cuda.synchronize()
            start_time = time.time()

            # 根据拼接方法选择不同的处理函数
            if stitch_method == 'simple':
                restored = tile_eval(net, degrad_patch, tile=tile_size, tile_overlap=tile_overlap)
            elif stitch_method == 'gaussian':
                restored = tile_eval_gaussian(net, degrad_patch, tile=tile_size, tile_overlap=tile_overlap)
            elif stitch_method == 'grid_center':
                restored = tile_eval_grid_center(net, degrad_patch, tile=tile_size)
            else:
                raise ValueError(f"Unknown stitch_method: {stitch_method}")

            torch.cuda.synchronize()
            end_time = time.time()
            inference_times.append(end_time - start_time)
            
            # 计算PSNR和SSIM
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)  # 计算PSNR和SSIM

            psnr.update(temp_psnr, N)  # 更新PSNR
            ssim.update(temp_ssim, N)  # 更新SSIM
            save_image_tensor(restored, output_path + clean_name[0] + '.png')  # 保存恢复的图像

        avg_inference_time = np.mean(inference_times) * 1000  # 转换为毫秒
        fps = 1.0 / np.mean(inference_times)
        print("Denoise sigma=%d (with tiling, method=%s): psnr: %.2f, ssim: %.4f, Avg Time: %.2f ms, FPS: %.2f" % 
              (sigma, stitch_method, psnr.avg, ssim.avg, avg_inference_time, fps))  # 打印结果


# 累积统计字典：{layer_name: {task_name: cumulative_similarity_weights}}
similarity_stats = {
    'prompt1': {'derain': None, 'dehaze': None, 'denoise_15': None, 'denoise_25': None, 'denoise_50': None},
    'prompt2': {'derain': None, 'dehaze': None, 'denoise_15': None, 'denoise_25': None, 'denoise_50': None},
    'prompt3': {'derain': None, 'dehaze': None, 'denoise_15': None, 'denoise_25': None, 'denoise_50': None}
}

# 图片计数字典：{task_name: image_count}，用于归一化累积值
image_counts = {
    'derain': 0,
    'dehaze': 0,
    'denoise_15': 0,
    'denoise_25': 0,
    'denoise_50': 0
}


# 去雨和去雾测试函数（使用分块方法）
def test_Derain_Dehaze_tile(net, dataset, task="derain", tile_size=128, tile_overlap=32, stitch_method='gaussian', load_gt=True):
    output_path = testopt.output_path + task + '_tile/'  # 设置输出路径
    subprocess.check_output(['mkdir', '-p', output_path])  # 创建输出目录

    dataset.set_dataset(task)  # 设置数据集的任务类型
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)  # 创建测试数据加载器

    psnr = AverageMeter()  # PSNR平均计
    ssim = AverageMeter()  # SSIM平均计
    # 注册hook来记录similarity_weights（与 test.py 保持一致）
    hooks = []
    for layer_name in ['prompt1', 'prompt2', 'prompt3']:
        prompt_module = getattr(net.net, layer_name).prototype_prompt
        original_apply = prompt_module.apply_to_embedding

        def make_wrapped_apply(layer, task, orig_apply):
            def wrapped_apply(feature_map, embedding, prototype_indices=None, return_similarity=False):
                # 在测试时，强制 return_similarity=True
                enhanced_emb, sim_weights = orig_apply(feature_map, embedding, prototype_indices, return_similarity=True)

                # 累积统计
                if sim_weights is not None:
                    sim_weights_cpu = torch.abs(sim_weights[0]).detach().cpu()  # (num_prototypes, C)
                    if similarity_stats[layer][task] is None:
                        similarity_stats[layer][task] = sim_weights_cpu
                    else:
                        similarity_stats[layer][task] += sim_weights_cpu

                return enhanced_emb
            return wrapped_apply

        wrapped_apply = make_wrapped_apply(layer_name, task, original_apply)
        prompt_module.apply_to_embedding = wrapped_apply
        hooks.append((prompt_module, original_apply, layer_name))

    image_count = 0
    inference_times = []  # 推理时间列表
    with torch.no_grad():  # 禁用梯度计算
        for ([degraded_name], degrad_patch, clean_patch) in tqdm(testloader):  # 遍历测试数据
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()  # 将数据移到GPU

            # 记录推理时间
            torch.cuda.synchronize()
            start_time = time.time()

            # 根据拼接方法选择不同的处理函数
            if stitch_method == 'simple':
                restored = tile_eval(net, degrad_patch, tile=tile_size, tile_overlap=tile_overlap)
            elif stitch_method == 'gaussian':
                restored = tile_eval_gaussian(net, degrad_patch, tile=tile_size, tile_overlap=tile_overlap)
            elif stitch_method == 'grid_center':
                restored = tile_eval_grid_center(net, degrad_patch, tile=tile_size)
            else:
                raise ValueError(f"Unknown stitch_method: {stitch_method}")

            torch.cuda.synchronize()
            end_time = time.time()
            inference_times.append(end_time - start_time)
            
            # 计算PSNR和SSIM（仅在有ground truth时计算）
            if load_gt:
                temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)  # 计算PSNR和SSIM
                psnr.update(temp_psnr, N)  # 更新PSNR
                ssim.update(temp_ssim, N)  # 更新SSIM

            save_image_tensor(restored, output_path + degraded_name[0] + '.png')  # 保存恢复的图像
            image_count += 1
        
        avg_inference_time = np.mean(inference_times) * 1000  # 转换为毫秒
        fps = 1.0 / np.mean(inference_times)
        
        # 更新图片计数
        image_counts[task] = image_count
        if load_gt:
            print("%s (with tiling, method=%s): PSNR: %.2f, SSIM: %.4f, images: %d, Avg Time: %.2f ms, FPS: %.2f" % 
                  (task, stitch_method, psnr.avg, ssim.avg, image_count, avg_inference_time, fps))  # 打印结果
        else:
            print("%s (with tiling, method=%s, real-world test): images: %d, Avg Time: %.2f ms, FPS: %.2f" % 
                  (task, stitch_method, image_count, avg_inference_time, fps))  # 打印结果（无GT）

    # 恢复原始方法
    for prompt_module, original_apply, _ in hooks:
        prompt_module.apply_to_embedding = original_apply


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
    parser.add_argument('--stitch_method', type=str, default='gaussian',
                        choices=['simple', 'gaussian', 'grid_center'],
                        help='Stitching method: simple (uniform average), gaussian (Gaussian weighting), grid_center (grid-based center crop) (default: gaussian)')
    
    # 是否加载 ground truth（真实数据集测试时设为 False）
    parser.add_argument('--load_gt', type=str, default='True',
                        help='Whether to load ground truth images (set to False for real-world testing without target)')
    
    # 将字符串参数转换为布尔值
    def str_to_bool(s):
        return s.lower() in ('true', '1', 'yes', 'on')
    
    testopt = parser.parse_args()  # 解析参数
    
    # 将字符串参数转换为布尔值
    testopt.load_gt = str_to_bool(testopt.load_gt)
    

    # 设置随机种子
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(testopt.cuda)  # 设置CUDA设备

    # 检查点路径
    ckpt_path = "ckpt/" + testopt.ckpt_name

    # 数据集分割
    denoise_splits = ["bsd68/"]  # 去噪数据集分割
    derain_splits = ["RainTestH/"]  # 去雨数据集分割

    denoise_tests = []  # 去噪测试数据集列表
    derain_tests = []  # 去雨测试数据集列表

    base_path = testopt.denoise_path  # 去噪基础路径
    for i in denoise_splits:
        testopt.denoise_path = os.path.join(base_path,i)  # 拼接路径
        denoise_testset = DenoiseTestDataset(testopt)  # 创建去噪测试数据集
        denoise_tests.append(denoise_testset)  # 添加到列表

    print("CKPT name : {}".format(ckpt_path))  # 打印检查点名称
    print("Using tiling method: stitch_method={}, tile_size={}, tile_overlap={}".format(
        testopt.stitch_method, testopt.tile_size, testopt.tile_overlap))

    net  = PromptIRModel().load_from_checkpoint(ckpt_path).cuda()  # 加载模型并移到GPU
    net.eval()  # 设置为评估模式

    # ========== 计算 FLOPs, Params ==========
    print("\n========== Model Complexity ==========")
    try:
        from calflops import calculate_flops
        # 获取实际的 PromptIR 模型
        model_for_flops = net.net if hasattr(net, 'net') else net
        model_for_flops = model_for_flops.cuda()
        flops_string, macs_string, params_string = calculate_flops(
            model_for_flops, 
            input_shape=(1, 3, 256, 256),
            output_as_string=True,
            print_results=False
        )
        print(f'Params: {params_string}')
        print(f'FLOPs: {flops_string}')
    except Exception as e:
        print(f"calflops calculation skipped: {e}")
    print("======================================\n")

    
    
    # 根据模式选择测试任务
    if testopt.mode == 0:  # 去噪模式
        for testset,name in zip(denoise_tests,denoise_splits) :
            print('Start {} testing with tiling (Sigma=15)...'.format(name))  # 开始测试sigma=15
            test_Denoise_tile(net, testset, sigma=15, 
                            tile_size=testopt.tile_size, 
                            tile_overlap=testopt.tile_overlap,
                            stitch_method=testopt.stitch_method)

            print('Start {} testing with tiling (Sigma=25)...'.format(name))  # 开始测试sigma=25
            test_Denoise_tile(net, testset, sigma=25, 
                            tile_size=testopt.tile_size, 
                            tile_overlap=testopt.tile_overlap,
                            stitch_method=testopt.stitch_method)

            print('Start {} testing with tiling (Sigma=50)...'.format(name))  # 开始测试sigma=50
            test_Denoise_tile(net, testset, sigma=50, 
                            tile_size=testopt.tile_size, 
                            tile_overlap=testopt.tile_overlap,
                            stitch_method=testopt.stitch_method)
    elif testopt.mode == 1:  # 去雨模式
        print('Start testing rain streak removal with tiling...')  # 开始测试雨条纹去除
        derain_base_path = testopt.derain_path  # 去雨基础路径
        for name in derain_splits:
            print('Start testing {} rain streak removal with tiling...'.format(name))  # 开始测试特定数据集的雨条纹去除
            testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
            derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15, load_gt=testopt.load_gt)  # 创建去雨数据集
            test_Derain_Dehaze_tile(net, derain_set, task="derain",
                                  tile_size=testopt.tile_size,
                                  tile_overlap=testopt.tile_overlap,
                                  stitch_method=testopt.stitch_method,
                                  load_gt=testopt.load_gt)  # 执行去雨测试
    elif testopt.mode == 2:  # 去雾模式（SOTS）
        print('Start testing SOTS with tiling...')  # 开始测试SOTS
        derain_base_path = testopt.derain_path  # 去雨基础路径（复用）
        name = derain_splits[0]  # 使用第一个分割
        testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
        derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15, load_gt=testopt.load_gt)  # 创建数据集
        test_Derain_Dehaze_tile(net, derain_set, task="SOTS_outdoor",
                              tile_size=testopt.tile_size,
                              tile_overlap=testopt.tile_overlap,
                              stitch_method=testopt.stitch_method,
                              load_gt=testopt.load_gt)  # 执行SOTS户外测试
    elif testopt.mode == 3:  # 全任务模式
        # 去噪测试
        for testset,name in zip(denoise_tests,denoise_splits) :
            print('Start {} testing with tiling (Sigma=15)...'.format(name))
            test_Denoise_tile(net, testset, sigma=15,
                            tile_size=testopt.tile_size,
                            tile_overlap=testopt.tile_overlap,
                            stitch_method=testopt.stitch_method)

            print('Start {} testing with tiling (Sigma=25)...'.format(name))
            test_Denoise_tile(net, testset, sigma=25,
                            tile_size=testopt.tile_size,
                            tile_overlap=testopt.tile_overlap,
                            stitch_method=testopt.stitch_method)

            print('Start {} testing with tiling (Sigma=50)...'.format(name))
            test_Denoise_tile(net, testset, sigma=50,
                            tile_size=testopt.tile_size,
                            tile_overlap=testopt.tile_overlap,
                            stitch_method=testopt.stitch_method)

        # 去雨测试
        derain_base_path = testopt.derain_path  # 去雨基础路径
        print(derain_splits)  # 打印去雨分割
        for name in derain_splits:
            print('Start testing {} rain streak removal with tiling...'.format(name))  # 开始测试雨条纹去除
            testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
            derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15, load_gt=testopt.load_gt)  # 创建去雨数据集
            test_Derain_Dehaze_tile(net, derain_set, task="derain",
                                  tile_size=testopt.tile_size,
                                  tile_overlap=testopt.tile_overlap,
                                  stitch_method=testopt.stitch_method,
                                  load_gt=testopt.load_gt)  # 执行去雨测试

        print('Start testing SOTS with tiling...')  # 开始测试SOTS
        test_Derain_Dehaze_tile(net, derain_set, task="dehaze",
                              tile_size=testopt.tile_size,
                              tile_overlap=testopt.tile_overlap,
                              stitch_method=testopt.stitch_method,
                              load_gt=testopt.load_gt)  # 执行去雾测试
    # 在所有测试完成后尝试生成可视化
    try:
        from utils.simple_visualize import visualize_prototype_channels_cumulative, visualize_all_tasks_cumulative, visualize_derain_three_layers
        def generate_visualizations(output_path):
            print("\nGenerating visualizations...")
            vis_output_dir = os.path.join(output_path, 'visualization/')
            subprocess.check_output(['mkdir', '-p', vis_output_dir])

            for layer_name in ['prompt1', 'prompt2', 'prompt3']:
                layer_dict = similarity_stats[layer_name]
                normalized_dict = {}
                for task_name, sim_weights in layer_dict.items():
                    if sim_weights is not None and image_counts.get(task_name, 0) > 0:
                        normalized_dict[task_name] = sim_weights / image_counts[task_name]
                    else:
                        normalized_dict[task_name] = None

                all_tasks_dict = {k: v.numpy() if v is not None else None for k, v in normalized_dict.items()}
                if any(v is not None for v in all_tasks_dict.values()):
                    visualize_all_tasks_cumulative(all_tasks_dict, save_path=os.path.join(vis_output_dir, f'cumulative_all_tasks_{layer_name}.png'), vmin=0.0, vmax=3.0)

                for task_name, sim_weights in normalized_dict.items():
                    if sim_weights is not None:
                        visualize_prototype_channels_cumulative(sim_weights.numpy(), task_name=task_name, save_path=os.path.join(vis_output_dir, f'cumulative_{task_name}_{layer_name}.png'), vmin=0.0, vmax=3.0)

            # derain 三层并排图
            try:
                if image_counts.get('derain', 0) > 0:
                    def _normalized_for_task(layer):
                        sim = similarity_stats[layer].get('derain')
                        if sim is None:
                            return None
                        return sim / image_counts['derain']

                    sim1 = _normalized_for_task('prompt1')
                    sim2 = _normalized_for_task('prompt2')
                    sim3 = _normalized_for_task('prompt3')

                    if any(s is not None for s in (sim1, sim2, sim3)):
                        s1 = sim1.numpy() if (hasattr(sim1, 'numpy')) else (sim1 if sim1 is not None else None)
                        s2 = sim2.numpy() if (hasattr(sim2, 'numpy')) else (sim2 if sim2 is not None else None)
                        s3 = sim3.numpy() if (hasattr(sim3, 'numpy')) else (sim3 if sim3 is not None else None)
                        visualize_derain_three_layers(s1, s2, s3, save_path=os.path.join(vis_output_dir, 'cumulative_derain_three_layers.png'), vmin=0.0, vmax=3.0)
            except Exception as e:
                print("Failed to generate derain three-layer visualization:", e)

            print(f"Visualizations saved to: {vis_output_dir}")

        generate_visualizations(testopt.output_path)
    except Exception as e:
        print("Visualization generation skipped or failed:", e)
