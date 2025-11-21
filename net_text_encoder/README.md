# Text Encoder based Concept Prototype Module

使用文本编码器初始化概念原型的IVPT模块。

## 功能说明

与原始的 `ConceptPrototypeChannel` 不同，`ConceptPrototypeChannelText` 使用文本编码器将restoration相关的词（如"derain", "dehaze", "denoise", "deblur"等）编码为概念原型的初始值，而不是随机初始化。

## 文件结构

```
net_text_encoder/
├── __init__.py                          # 模块导出
├── text_encoder.py                      # 文本编码器实现（SimpleTextEncoder, CLIPTextEncoder）
├── concept_prototype_channel_text.py    # 基于文本编码器的概念原型模块
└── README.md                            # 本文件
```

## 使用方法

### 基本使用

```python
from net_text_encoder import ConceptPrototypeChannelText, ConceptBasedPromptLearningChannelText

# 创建概念学习模块（使用文本编码器初始化）
concept_learning = ConceptBasedPromptLearningChannelText(
    num_concepts=5,  # 每层5个概念
    concept_texts=["derain", "dehaze", "denoise", "deblur", "restore"],  # 可选，默认使用这些词
    text_encoder_type="simple",  # 或 "clip"
    feature_dim=512,
    text_embedding_dim=256
)

# 前向传播
features = torch.randn(2, 512, 64, 64)  # (B, C, H, W)
prompts, concept_scores, concept_channel_maps = concept_learning(features)
# prompts: (2, 5, 64, 64)
```

### 自定义概念文本

```python
# 使用自定义的概念文本
concept_learning = ConceptBasedPromptLearningChannelText(
    num_concepts=5,
    concept_texts=["rain removal", "haze removal", "noise reduction", 
                   "motion blur", "image restoration"],
    text_encoder_type="simple",
    feature_dim=512
)
```

### 使用CLIP编码器（需要安装transformers）

```python
# 使用CLIP文本编码器（需要先安装: pip install transformers)
concept_learning = ConceptBasedPromptLearningChannelText(
    num_concepts=5,
    concept_texts=["derain", "dehaze", "denoise", "deblur", "restore"],
    text_encoder_type="clip",  # 使用CLIP编码器
    feature_dim=512
)
```

## 主要特点

1. **文本初始化**：概念原型不再随机初始化，而是从restoration相关的文本词编码得到
2. **可学习**：虽然初始值来自文本编码，但概念原型参数仍然是可学习的（nn.Parameter）
3. **兼容性**：接口与原始的 `ConceptBasedPromptLearningChannel` 兼容
4. **灵活性**：支持自定义概念文本和不同的文本编码器

## 参数说明

### ConceptPrototypeChannelText

- `num_concepts`: 概念数量（默认5）
- `concept_texts`: 概念文本列表，如 `["derain", "dehaze", "denoise", "deblur", "restore"]`
- `text_encoder_type`: 文本编码器类型，`"simple"` 或 `"clip"`
- `feature_dim`: 输入特征的channel维度
- `text_embedding_dim`: 文本嵌入维度（仅用于simple编码器）

### ConceptBasedPromptLearningChannelText

- 参数与 `ConceptPrototypeChannelText` 相同
- 输出：`(prompts, concept_scores, concept_channel_maps)`
  - `prompts`: `(B, num_concepts, H, W)` 生成的prompt
  - `concept_scores`: `(B, num_concepts)` 概念分数
  - `concept_channel_maps`: `(B, num_concepts, C)` 概念channel图

## 与原始版本的区别

| 特性 | 原始版本 | 文本编码器版本 |
|------|---------|---------------|
| 初始化方式 | 随机初始化 | 文本编码器初始化 |
| 语义性 | 无 | 有（来自文本语义） |
| 可学习性 | 是 | 是（初始值来自文本，但可学习） |
| 接口 | `ConceptBasedPromptLearningChannel` | `ConceptBasedPromptLearningChannelText` |

## 注意事项

1. 文本编码器在第一次forward时才会初始化（延迟初始化）
2. 概念原型参数仍然是可学习的，只是初始值来自文本编码
3. 如果使用CLIP编码器，需要安装 `transformers` 库：`pip install transformers`
4. 默认的概念文本列表会根据 `num_concepts` 自动扩展（如果 > 5）

