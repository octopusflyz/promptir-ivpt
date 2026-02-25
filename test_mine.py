# PromptIR+simplemamba 测试脚本 (含参数量、FLOPs、推理时间统计)
import argparse
import subprocess
from tqdm import tqdm
import numpy as np

import torch
from torch.utils.data import DataLoader
import os
import torch.nn as nn

from utils.dataset_utils import DenoiseTestDataset, DerainDehazeDataset
from utils.val_utils import AverageMeter, compute_psnr_ssim
from utils.image_io import save_image_tensor
from net.model import PromptIR

import lightning.pytorch as pl
import torch.nn.functional as F
import time


# PromptIR模型类
class PromptIRModel(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = PromptIR(decoder=True)
        self.loss_fn = nn.L1Loss()
    
    def forward(self, x):
        return self.net(x)


# 去噪测试函数
def test_Denoise(net, dataset, sigma=15):
    output_path = testopt.output_path + 'denoise/' + str(sigma) + '/'
    subprocess.check_output(['mkdir', '-p', output_path])
    
    dataset.set_sigma(sigma)
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)

    psnr = AverageMeter()
    ssim = AverageMeter()
    
    # 推理时间统计
    inference_times = []
    is_warmup = True

    with torch.no_grad():
        for ([clean_name], degrad_patch, clean_patch) in tqdm(testloader):
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()

            # 预热 GPU
            if is_warmup:
                _ = net(degrad_patch)
                torch.cuda.synchronize()
                is_warmup = False
            
            # 推理计时
            torch.cuda.synchronize()
            start_time = time.time()
            
            restored = net(degrad_patch)
            
            torch.cuda.synchronize()
            elapsed = time.time() - start_time
            inference_times.append(elapsed)
            
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)
            psnr.update(temp_psnr, N)
            ssim.update(temp_ssim, N)
            save_image_tensor(restored, output_path + clean_name[0] + '.png')

        avg_time = np.mean(inference_times) * 1000
        fps = 1.0 / np.mean(inference_times)
        print(f"Denoise sigma={sigma}: psnr: {psnr.avg:.2f}, ssim: {ssim.avg:.4f}")
        print(f"Avg Inference Time: {avg_time:.2f} ms, FPS: {fps:.2f}")


# 去雨和去雾测试函数
def test_Derain_Dehaze(net, dataset, task="derain"):
    output_path = testopt.output_path + task + '/'
    subprocess.check_output(['mkdir', '-p', output_path])

    dataset.set_dataset(task)
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)

    psnr = AverageMeter()
    ssim = AverageMeter()
    
    # 推理时间统计
    inference_times = []
    is_warmup = True

    with torch.no_grad():
        for ([degraded_name], degrad_patch, clean_patch) in tqdm(testloader):
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()

            # 预热 GPU
            if is_warmup:
                _ = net(degrad_patch)
                torch.cuda.synchronize()
                is_warmup = False
            
            # 推理计时
            torch.cuda.synchronize()
            start_time = time.time()
            
            restored = net(degrad_patch)
            
            torch.cuda.synchronize()
            elapsed = time.time() - start_time
            inference_times.append(elapsed)
            
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)
            psnr.update(temp_psnr, N)
            ssim.update(temp_ssim, N)

            save_image_tensor(restored, output_path + degraded_name[0] + '.png')
        
        avg_time = np.mean(inference_times) * 1000
        fps = 1.0 / np.mean(inference_times)
        print(f"PSNR: {psnr.avg:.2f}, SSIM: {ssim.avg:.4f}")
        print(f"Avg Inference Time: {avg_time:.2f} ms, FPS: {fps:.2f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--cuda', type=int, default=0)
    parser.add_argument('--mode', type=int, default=0,
                        help='0 for denoise, 1 for derain, 2 for dehaze, 3 for all-in-one')
    parser.add_argument('--denoise_path', type=str, default="test/denoise/")
    parser.add_argument('--derain_path', type=str, default="test/derain/")
    parser.add_argument('--dehaze_path', type=str, default="test/dehaze/")
    parser.add_argument('--output_path', type=str, default="output/")
    parser.add_argument('--ckpt_name', type=str, default="model.ckpt")
    testopt = parser.parse_args()
    
    # 设置随机种子
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(testopt.cuda)

    # 检查点路径
    ckpt_path = "ckpt/" + testopt.ckpt_name

    # 数据集分割
    denoise_splits = ["bsd68/"]
    derain_splits = ["RainTestH/"]

    denoise_tests = []
    derain_tests = []

    base_path = testopt.denoise_path
    for i in denoise_splits:
        testopt.denoise_path = os.path.join(base_path, i)
        denoise_testset = DenoiseTestDataset(testopt)
        denoise_tests.append(denoise_testset)

    print("=" * 50)
    print("CKPT name : {}".format(ckpt_path))

    # 加载模型
    net = PromptIRModel().load_from_checkpoint(ckpt_path).cuda()
    net.eval()

    # ========== 计算参数量 ==========
    total_params = sum(p.numel() for p in net.parameters())
    trainable_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")

    # ========== 计算 FLOPs ==========
    try:
        from ptflops import get_model_complexity_info
        with torch.cuda.device(testopt.cuda):
            macs, params = get_model_complexity_info(net.net, (3, 256, 256), as_strings=True,
                                                     print_per_layer_stat=False, verbose=False)
            print(f'FLOPs: {macs}')
            print(f'Params: {params}')
    except Exception as e:
        print(f"FLOPs calculation skipped: {e}")
    
    print("=" * 50)
    
    # 根据模式选择测试任务
    if testopt.mode == 0:
        for testset, name in zip(denoise_tests, denoise_splits):
            print(f'Start {name} testing Sigma=15...')
            test_Denoise(net, testset, sigma=15)
            print(f'Start {name} testing Sigma=25...')
            test_Denoise(net, testset, sigma=25)
            print(f'Start {name} testing Sigma=50...')
            test_Denoise(net, testset, sigma=50)
    elif testopt.mode == 1:
        print('Start testing rain streak removal...')
        derain_base_path = testopt.derain_path
        for name in derain_splits:
            print(f'Start testing {name} rain streak removal...')
            testopt.derain_path = os.path.join(derain_base_path, name)
            derain_set = DerainDehazeDataset(testopt, addnoise=False, sigma=15)
            test_Derain_Dehaze(net, derain_set, task="derain")
    elif testopt.mode == 2:
        print('Start testing SOTS...')
        derain_base_path = testopt.derain_path
        name = derain_splits[0]
        testopt.derain_path = os.path.join(derain_base_path, name)
        derain_set = DerainDehazeDataset(testopt, addnoise=False, sigma=15)
        test_Derain_Dehaze(net, derain_set, task="SOTS_outdoor")
    elif testopt.mode == 3:
        for testset, name in zip(denoise_tests, denoise_splits):
            print(f'Start {name} testing Sigma=15...')
            test_Denoise(net, testset, sigma=15)
            print(f'Start {name} testing Sigma=25...')
            test_Denoise(net, testset, sigma=25)
            print(f'Start {name} testing Sigma=50...')
            test_Denoise(net, testset, sigma=50)

        derain_base_path = testopt.derain_path
        print(derain_splits)
        for name in derain_splits:
            print(f'Start testing {name} rain streak removal...')
            testopt.derain_path = os.path.join(derain_base_path, name)
            derain_set = DerainDehazeDataset(testopt, addnoise=False, sigma=15)
            test_Derain_Dehaze(net, derain_set, task="derain")

        print('Start testing SOTS...')
        test_Derain_Dehaze(net, derain_set, task="dehaze")
