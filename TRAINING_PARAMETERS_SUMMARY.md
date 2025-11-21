# IVPT 新加入的训练参数总结

## 概述

在 `PromptIR+IVPT` 中，新加入的训练参数主要分为**三部分**，每层（Level 1, 2, 3）都有独立的参数。

---

## 一、新加入的训练参数（三部分）

### 1. **概念原型参数 (`concept_prototypes`)**

**位置：** `ConceptPrototypeChannel` 类中

**形状：** `(num_concepts, H*W)`
- `num_concepts`: 概念数量（Level 1: 15, Level 2: 10, Level 3: 5）
- `H*W`: 特征图的空间尺寸（动态初始化，根据输入特征图尺寸）

**作用：**
- 每个概念原型是一个可学习的空间模式（H×W 维向量）
- 用于与每个 channel 的 H×W 空间特征计算相似度
- 决定每个概念原型关注什么样的空间模式

**初始化：** 随机初始化（`torch.randn`）

**示例：**
```python
# Level 3: (5, 16*16) = (5, 256) - 假设特征图是16x16
# Level 2: (10, 32*32) = (10, 1024) - 假设特征图是32x32
# Level 1: (15, 64*64) = (15, 4096) - 假设特征图是64x64
```

---

### 2. **Channel 偏置参数 (`channel_bias`)**

**位置：** `ConceptPrototypeChannel` 类中

**形状：** `(num_concepts, C)`
- `num_concepts`: 概念数量（Level 1: 15, Level 2: 10, Level 3: 5）
- `C`: 特征图的 channel 数（动态初始化，根据输入特征图 channel 数）

**作用：**
- 在注意力计算中添加可学习的偏置项
- 调整每个概念原型对每个 channel 的注意力权重
- 允许模型学习任务特定的 channel 偏好

**初始化：** 零初始化（`torch.zeros`）

**在注意力计算中的使用：**
```python
# 步骤1：计算Softmax注意力
attention_weights = softmax(exp(-||channel_c - qk||²))

# 步骤2：加上channel偏置
attention_weights = attention_weights + channel_bias[k, c]

# 最终：每个概念k对每个channel c的注意力权重
```

**示例：**
```python
# Level 3: (5, 384) - 假设channel数是384
# Level 2: (10, 192) - 假设channel数是192
# Level 1: (15, 96) - 假设channel数是96
```

---

### 3. **Prompt 投影层参数 (`prompt_component_proj_level1/2/3`)**

**位置：** `PromptIR` 类中

**形状：** 1×1 卷积层
- `prompt_component_proj_level3`: `Conv2d(1, 320, kernel_size=1)`
- `prompt_component_proj_level2`: `Conv2d(1, 128, kernel_size=1)`
- `prompt_component_proj_level1`: `Conv2d(1, 64, kernel_size=1)`

**作用：**
- 将概念学习模块输出的 prompts `(B, N, H, W)` 投影为 `PromptGenBlock` 需要的多通道格式
- 每个概念的 prompt 是单通道 `(B, 1, H, W)`，投影后变成多通道 `(B, prompt_dim, H, W)`
- 不同层投影到不同的 channel 数，匹配 `PromptGenBlock` 的输入要求

**参数数量：**
- Level 3: `1 × 320 = 320` 个参数（权重）+ 320 个偏置 = 640 个参数
- Level 2: `1 × 128 = 128` 个参数（权重）+ 128 个偏置 = 256 个参数
- Level 1: `1 × 64 = 64` 个参数（权重）+ 64 个偏置 = 128 个参数

---

## 二、Channel Bias 的作用详解

### 2.1 在注意力计算中的位置

```python
# 论文公式（空间版本）：
# ak,ij = exp(-||eij - qk||²) / Σ_l exp(-||eij - ql||²) + bk,ij

# 我们的实现（channel版本）：
# ak,c = exp(-||channel_c - qk||²) / Σ_l exp(-||channel_c - ql||²) + bk,c
```

### 2.2 计算流程

1. **计算相似度**：每个 channel 的 H×W 空间特征与概念原型的 H×W 模式计算相似度
2. **Softmax 归一化**：得到初始注意力权重（所有概念对某个 channel 的注意力权重和为1）
3. **加上 Channel Bias**：调整注意力权重，允许某些概念对某些 channel 有更强的偏好

### 2.3 为什么需要 Channel Bias？

**1. 灵活性：**
- 仅靠相似度（Softmax）可能不够灵活
- Channel bias 允许模型学习任务特定的 channel 偏好
- 例如："derain" 概念可能更偏好某些特定的 channel（即使相似度不是最高）

**2. 可学习性：**
- 通过训练，模型可以学习到：
  - 哪些 channel 对哪些概念更重要
  - 任务特定的 channel 组合模式

**3. 平衡相似度和先验：**
- 相似度：基于特征匹配（数据驱动）
- Channel bias：可学习的先验偏好（任务驱动）
- 两者结合：既考虑特征匹配，又考虑任务先验

### 2.4 具体例子

假设有 5 个概念：["derain", "dehaze", "denoise", "deblur", "inpainting"]

**训练前（零初始化）：**
```python
channel_bias = [
    [0, 0, 0, ...],  # derain 对所有channel的偏置都是0
    [0, 0, 0, ...],  # dehaze
    [0, 0, 0, ...],  # denoise
    [0, 0, 0, ...],  # deblur
    [0, 0, 0, ...]   # inpainting
]
```

**训练后（学习到的偏好）：**
```python
channel_bias = [
    [0.1, 0.3, -0.2, ...],  # derain 对channel 2有强偏好（+0.3）
    [-0.1, 0.2, 0.1, ...],  # dehaze 对channel 1有偏好（+0.2）
    [0.2, -0.1, 0.3, ...],  # denoise 对channel 0和2有偏好
    ...
]
```

这样，即使某个 channel 与 "derain" 概念的相似度不是最高，但如果 channel_bias 较大，最终注意力权重也会增加。

---

## 三、参数统计（每层）

### Level 3（最深层，5个概念）
- `concept_prototypes`: `5 × (H*W)` 参数（例如：5 × 256 = 1280，如果H*W=256）
- `channel_bias`: `5 × C` 参数（例如：5 × 384 = 1920，如果C=384）
- `prompt_component_proj_level3`: `1 × 320 + 320 = 640` 参数
- **总计：** 约 3840 + 5×(H*W) 个参数

### Level 2（中层，10个概念）
- `concept_prototypes`: `10 × (H*W)` 参数
- `channel_bias`: `10 × C` 参数
- `prompt_component_proj_level2`: `1 × 128 + 128 = 256` 参数
- **总计：** 约 256 + 10×(H*W+C) 个参数

### Level 1（最浅层，15个概念）
- `concept_prototypes`: `15 × (H*W)` 参数
- `channel_bias`: `15 × C` 参数
- `prompt_component_proj_level1`: `1 × 64 + 64 = 128` 参数
- **总计：** 约 128 + 15×(H*W+C) 个参数

**注意：** `H*W` 和 `C` 是动态的，取决于输入特征图的尺寸和 channel 数。

---

## 四、总结

### 新加入的训练参数（三部分）

1. **`concept_prototypes`** - 概念原型参数（空间模式）
   - 形状：`(num_concepts, H*W)`
   - 作用：定义每个概念的空间模式

2. **`channel_bias`** - Channel 偏置参数
   - 形状：`(num_concepts, C)`
   - 作用：调整每个概念对每个 channel 的注意力权重偏好

3. **`prompt_component_proj_level1/2/3`** - Prompt 投影层参数
   - 形状：1×1 卷积层
   - 作用：将概念 prompts 投影为 PromptGenBlock 需要的格式

### Channel Bias 的核心作用

- **调整注意力权重**：在 Softmax 归一化后，添加可学习的偏置项
- **学习任务特定偏好**：允许模型学习哪些 channel 对哪些概念更重要
- **平衡相似度和先验**：既考虑特征匹配（相似度），又考虑任务先验（bias）
- **提高灵活性**：不单纯依赖相似度，可以学习更复杂的 channel-概念关系

---

## 五、与论文的对应关系

**论文中的空间偏置 `bk,ij`：**
- 作用：调整每个概念在每个空间位置的注意力权重
- 形状：`(num_concepts, H, W)`

**我们的 Channel 偏置 `bk,c`：**
- 作用：调整每个概念对每个 channel 的注意力权重
- 形状：`(num_concepts, C)`
- **设计思路相同，但应用维度不同**（从空间维度改为 channel 维度）

