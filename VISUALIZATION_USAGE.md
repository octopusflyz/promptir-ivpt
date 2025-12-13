# Prototype 可视化使用说明

## 功能说明

在测试时（mode=3），会自动记录每个prototype激活的channel维度，并生成累积统计的热力图。

## 使用方法

### 基本使用

直接运行测试脚本，使用 mode=3（全任务模式）：

```bash
python test.py \
    --mode 3 \
    --denoise_path "/mnt/netdisk2/zhangyf/datasets/Denoise/test/BSD68/" \
    --derain_path "/mnt/netdisk2/zhangyf/datasets/" \
    --dehaze_path "/mnt/netdisk2/zhangyf/datasets/SOTS/outdoor/" \
    --ckpt_name "all3_1v1_dot.ckpt" \
    --output_path "output/test/" \
    --cuda 0
```

### 输出结果

测试完成后，会在 `output_path/visualization/` 目录下生成可视化结果：

**每个任务的单独热力图**：
- `cumulative_derain_prompt1.png` - Derain任务在prompt1层的激活
- `cumulative_dehaze_prompt1.png` - Dehaze任务在prompt1层的激活
- `cumulative_denoise_15_prompt1.png` - Denoise-15在prompt1层的激活
- `cumulative_denoise_25_prompt1.png` - Denoise-25在prompt1层的激活
- `cumulative_denoise_50_prompt1.png` - Denoise-50在prompt1层的激活
- 同样会有 `prompt2` 和 `prompt3` 层的可视化

**5个任务的对比图**：
- `cumulative_all_tasks_prompt1.png` - prompt1层的5个任务对比
- `cumulative_all_tasks_prompt2.png` - prompt2层的5个任务对比
- `cumulative_all_tasks_prompt3.png` - prompt3层的5个任务对比

## 工作原理

1. **测试时自动记录**：
   - 在测试时（`task_id=None`），会使用所有15个prototypes
   - 通过临时替换 `apply_to_embedding` 方法，强制返回 `similarity_weights`
   - 对每个样本的 `similarity_weights` 取绝对值并累积

2. **任务分类**：
   - `derain` - 去雨任务
   - `dehaze` - 去雾任务
   - `denoise_15` - 去噪任务（sigma=15）
   - `denoise_25` - 去噪任务（sigma=25）
   - `denoise_50` - 去噪任务（sigma=50）

3. **三层分别记录**：
   - `prompt1` - 第一层（C=96）
   - `prompt2` - 第二层（C=192）
   - `prompt3` - 第三层（C=384）

## 可视化结果解读

- **行** = Prototypes (0-14)
  - 红色区域 (0-4): Derain prototypes
  - 橙色区域 (5-9): Dehaze prototypes
  - 蓝色区域 (10-14): Denoise prototypes

- **列** = Channels

- **颜色深浅** = 累积激活强度（黄色=弱，红色=强）

**理想情况**：
- Derain数据集应该主要激活prototypes 0-4
- Dehaze数据集应该主要激活prototypes 5-9
- Denoise数据集应该主要激活prototypes 10-14

## 注意事项

1. **只在mode=3时生成可视化**：其他模式（0,1,2）不会生成可视化
2. **需要完整测试所有任务**：只有测试了所有5个任务，才会生成完整的对比图
3. **累积统计**：可视化显示的是所有测试样本的累积激活强度，不是平均值

