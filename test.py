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

from utils.dataset_utils import DenoiseTestDataset, DerainDehazeDataset  # 数据集工具
from utils.val_utils import AverageMeter, compute_psnr_ssim  # 验证工具
from utils.image_io import save_image_tensor  # 图像输入输出工具
from net.model import PromptIR  # PromptIR模型

import lightning.pytorch as pl  # PyTorch Lightning框架
import torch.nn.functional as F  # 神经网络函数
from utils.simple_visualize import visualize_prototype_channels_cumulative, visualize_all_tasks_cumulative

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



# 去噪测试函数（增加 task_name 支持并收集 similarity 权重）
def test_Denoise(net, dataset, sigma=15, task_name=None):
    output_path = testopt.output_path + 'denoise/' + str(sigma) + '/'  # 设置输出路径
    subprocess.check_output(['mkdir', '-p', output_path])  # 创建输出目录

    # 确定任务名称
    if task_name is None:
        task_name = f'denoise_{sigma}'

    dataset.set_sigma(sigma)  # 设置数据集的噪声标准差
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)  # 创建测试数据加载器

    psnr = AverageMeter()  # PSNR平均计
    ssim = AverageMeter()  # SSIM平均计

    # 注册hook来记录similarity_weights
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

        wrapped_apply = make_wrapped_apply(layer_name, task_name, original_apply)
        prompt_module.apply_to_embedding = wrapped_apply
        hooks.append((prompt_module, original_apply, layer_name))

    with torch.no_grad():  # 禁用梯度计算
        image_count = 0  # 记录处理的图片数量
        inference_times = []  # 推理时间列表
        for ([clean_name], degrad_patch, clean_patch) in tqdm(testloader):  # 遍历测试数据
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()  # 将数据移到GPU

            # 记录推理时间
            torch.cuda.synchronize()
            start_time = time.time()

            restored = net(degrad_patch)  # 通过网络恢复图像
            
            torch.cuda.synchronize()
            end_time = time.time()
            inference_times.append(end_time - start_time)
            
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)  # 计算PSNR和SSIM

            psnr.update(temp_psnr, N)  # 更新PSNR
            ssim.update(temp_ssim, N)  # 更新SSIM
            save_image_tensor(restored, output_path + clean_name[0] + '.png')  # 保存恢复的图像
            image_count += 1  # 增加图片计数

        avg_inference_time = np.mean(inference_times) * 1000  # 转换为毫秒
        fps = 1.0 / np.mean(inference_times)

        # 更新图片计数
        image_counts[task_name] = image_count
        print("Denoise sigma=%d: psnr: %.2f, ssim: %.4f, images: %d, Avg Time: %.2f ms, FPS: %.2f" % 
              (sigma, psnr.avg, ssim.avg, image_count, avg_inference_time, fps))  # 打印结果

    # 恢复原始方法
    for prompt_module, original_apply, _ in hooks:
        prompt_module.apply_to_embedding = original_apply



# 去雨和去雾测试函数
def test_Derain_Dehaze(net, dataset, task="derain", task_name=None):
    output_path = testopt.output_path + task + '/'  # 设置输出路径
    subprocess.check_output(['mkdir', '-p', output_path])  # 创建输出目录

    # 确定任务名称
    if task_name is None:
        task_name = task

    dataset.set_dataset(task)  # 设置数据集的任务类型
    testloader = DataLoader(dataset, batch_size=1, pin_memory=True, shuffle=False, num_workers=0)  # 创建测试数据加载器

    psnr = AverageMeter()  # PSNR平均计
    ssim = AverageMeter()  # SSIM平均计

    # 注册hook来记录similarity_weights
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

        wrapped_apply = make_wrapped_apply(layer_name, task_name, original_apply)
        prompt_module.apply_to_embedding = wrapped_apply
        hooks.append((prompt_module, original_apply, layer_name))

    with torch.no_grad():  # 禁用梯度计算
        image_count = 0  # 记录处理的图片数量
        inference_times = []  # 推理时间列表
        for ([degraded_name], degrad_patch, clean_patch) in tqdm(testloader):  # 遍历测试数据
            degrad_patch, clean_patch = degrad_patch.cuda(), clean_patch.cuda()  # 将数据移到GPU

            # 记录推理时间
            torch.cuda.synchronize()
            start_time = time.time()

            restored = net(degrad_patch)  # 通过网络恢复图像
            
            torch.cuda.synchronize()
            end_time = time.time()
            inference_times.append(end_time - start_time)
            
            temp_psnr, temp_ssim, N = compute_psnr_ssim(restored, clean_patch)  # 计算PSNR和SSIM
            psnr.update(temp_psnr, N)  # 更新PSNR
            ssim.update(temp_ssim, N)  # 更新SSIM

            save_image_tensor(restored, output_path + degraded_name[0] + '.png')  # 保存恢复的图像
            image_count += 1  # 增加图片计数

        avg_inference_time = np.mean(inference_times) * 1000  # 转换为毫秒
        fps = 1.0 / np.mean(inference_times)

        # 更新图片计数
        image_counts[task_name] = image_count
        print("PSNR: %.2f, SSIM: %.4f, images: %d, Avg Time: %.2f ms, FPS: %.2f" % 
              (psnr.avg, ssim.avg, image_count, avg_inference_time, fps))  # 打印结果

    # 恢复原始方法
    for prompt_module, original_apply, _ in hooks:
        prompt_module.apply_to_embedding = original_apply


# 新增：生成可视化的通用函数
def generate_visualizations(output_path):
    """
    生成prototype-channel激活的可视化图

    参数:
        output_path: str, 输出路径
    """
    print("\nGenerating visualizations...")
    vis_output_dir = os.path.join(output_path, 'visualization/')
    subprocess.check_output(['mkdir', '-p', vis_output_dir])

    for layer_name in ['prompt1', 'prompt2', 'prompt3']:
        layer_dict = similarity_stats[layer_name]

        # ========== 对累积值进行归一化（除以图片数量，得到平均激活强度） ==========
        normalized_dict = {}
        for task_name, sim_weights in layer_dict.items():
            if sim_weights is not None and image_counts.get(task_name, 0) > 0:
                # 除以图片数量，得到平均激活强度
                normalized_dict[task_name] = sim_weights / image_counts[task_name]
                print(f"  {layer_name} - {task_name}: {image_counts[task_name]} images, normalized")
            else:
                normalized_dict[task_name] = None
        # ============================================================================

        # ========== 计算该层的全局min和max（用于全局归一化） ==========
        all_values = []
        for task_name, sim_weights in normalized_dict.items():
            if sim_weights is not None:
                all_values.append(torch.abs(sim_weights).numpy())

        if len(all_values) > 0:
            global_min = min(v.min() for v in all_values)
            global_max = max(v.max() for v in all_values)
        else:
            global_min, global_max = None, None
        # ============================================================

        # 为每个任务生成单独的热力图（使用全局归一化）
        for task_name, sim_weights in normalized_dict.items():
            if sim_weights is not None:
                visualize_prototype_channels_cumulative(
                    sim_weights.numpy(),
                    task_name=task_name,
                    save_path=os.path.join(vis_output_dir, f'cumulative_{task_name}_{layer_name}.png'),
                    vmin=global_min,  # 使用全局最小值
                    vmax=global_max   # 使用全局最大值
                )

        # 生成所有已测试任务的对比图（使用全局归一化，函数内部会计算）
        all_tasks_dict = {k: v.numpy() if v is not None else None for k, v in normalized_dict.items()}
        if any(v is not None for v in all_tasks_dict.values()):
            visualize_all_tasks_cumulative(
                all_tasks_dict,
                save_path=os.path.join(vis_output_dir, f'cumulative_all_tasks_{layer_name}.png')
            )

    print(f"Visualizations saved to: {vis_output_dir}")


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
    derain_splits = ["Rain100L/"]  # 去雨数据集分割

    denoise_tests = []  # 去噪测试数据集列表
    derain_tests = []  # 去雨测试数据集列表

    base_path = testopt.denoise_path  # 去噪基础路径
    for i in denoise_splits:
        testopt.denoise_path = os.path.join(base_path,i)  # 拼接路径
        denoise_testset = DenoiseTestDataset(testopt)  # 创建去噪测试数据集
        denoise_tests.append(denoise_testset)  # 添加到列表

    print("CKPT name : {}".format(ckpt_path))  # 打印检查点名称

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
            output_as_string=False,  # 改为False以便手动处理单位
            print_results=False
        )
        # 转换为 MFLOPs (1 MFLOPs = 1e6 FLOPs)
        flops_m = flops_string / 1e6  # raw -> M
        print(f'Params: {params_string}')
        print(f'FLOPs: {flops_m:.2f}M')
    except Exception as e:
        print(f"calflops calculation skipped: {e}")
    print("======================================\n")

    
    
    # 根据模式选择测试任务
    if testopt.mode == 0:  # 去噪模式
        for testset,name in zip(denoise_tests,denoise_splits) :
            print('Start {} testing Sigma=15...'.format(name))  # 开始测试sigma=15
            test_Denoise(net, testset, sigma=15, task_name='denoise_15')

            print('Start {} testing Sigma=25...'.format(name))  # 开始测试sigma=25
            test_Denoise(net, testset, sigma=25, task_name='denoise_25')

            print('Start {} testing Sigma=50...'.format(name))  # 开始测试sigma=50
            test_Denoise(net, testset, sigma=50, task_name='denoise_50')
        
        # 生成可视化
        generate_visualizations(testopt.output_path)
    elif testopt.mode == 1:  # 去雨模式
        print('Start testing rain streak removal...')  # 开始测试雨条纹去除
        derain_base_path = testopt.derain_path  # 去雨基础路径
        for name in derain_splits:
            print('Start testing {} rain streak removal...'.format(name))  # 开始测试特定数据集的雨条纹去除
            testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
            derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建去雨数据集
            test_Derain_Dehaze(net, derain_set, task="derain", task_name="derain")  # 执行去雨测试
        
        # 生成可视化
        generate_visualizations(testopt.output_path)
    elif testopt.mode == 2:  # 去雾模式（SOTS）
        print('Start testing SOTS...')  # 开始测试SOTS
        derain_base_path = testopt.derain_path  # 去雨基础路径（复用）
        name = derain_splits[0]  # 使用第一个分割
        testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
        derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建数据集
        test_Derain_Dehaze(net, derain_set, task="dehaze", task_name="dehaze")  # 执行去雾测试
        
        # 生成可视化
        generate_visualizations(testopt.output_path)
    elif testopt.mode == 3:  # 全任务模式
        # 去噪测试
        for testset,name in zip(denoise_tests,denoise_splits) :
            print('Start {} testing Sigma=15...'.format(name))
            test_Denoise(net, testset, sigma=15, task_name='denoise_15')

            print('Start {} testing Sigma=25...'.format(name))
            test_Denoise(net, testset, sigma=25, task_name='denoise_25')

            print('Start {} testing Sigma=50...'.format(name))
            test_Denoise(net, testset, sigma=50, task_name='denoise_50')

        # 去雨测试
        derain_base_path = testopt.derain_path  # 去雨基础路径
        print(derain_splits)  # 打印去雨分割
        for name in derain_splits:
            print('Start testing {} rain streak removal...'.format(name))  # 开始测试雨条纹去除
            testopt.derain_path = os.path.join(derain_base_path,name)  # 拼接路径
            derain_set = DerainDehazeDataset(testopt,addnoise=False,sigma=15)  # 创建去雨数据集
            test_Derain_Dehaze(net, derain_set, task="derain", task_name="derain")  # 执行去雨测试

        print('Start testing SOTS...')  # 开始测试SOTS
        test_Derain_Dehaze(net, derain_set, task="dehaze", task_name="dehaze")  # 执行去雾测试
        
        # 生成可视化
        generate_visualizations(testopt.output_path)
