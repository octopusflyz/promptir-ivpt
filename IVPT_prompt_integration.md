## PromptIR 中 IVPT 模块集成说明（当前实现）

### 1. 整体思路概览

- **原始 PromptIR**：
  - 每个 decoder level 使用 `PromptGenBlock` 生成一组数据相关的 prompt features（记为 `P`）。
  - 将 `P` 与该层的特征图 `F` 在 channel 维度拼接，送入该层的 Transformer（PIM 模块：`noise_levelX`），再通过 `reduce_noise_levelX` 将通道数压回去。

- **当前 IVPT 集成方式**（`use_ivpt=True` 时）：
  - **移除了 `PromptGenBlock`**，改为使用：
    - `ConceptPrototypeChannel` + `ConceptBasedPromptLearningChannel`：从当前层的特征图中挖掘「概念原型」并生成空间域 prompts。
    - `HierarchicalPromptFusionChannel`：在层与层之间做细粒度→粗粒度的分组与一致性约束。
    - 若干 `1×1 Conv`：将融合后的 prompts 映射到目标 channel 维度，作为新的 `prompt components` 拼接到原特征上，再送入 PIM。
  - **PIM 模块本身的接口保持不变**：仍然是 `[F, P]` 拼接后输入 Transformer。

换句话说：  
> PromptGenBlock 被「概念原型 + 层次化分组 + 1×1 卷积」这一整套 IVPT 模块替换，但主干 UNet + PIM 的结构不动，只改变了 prompt 的来源和含义。

---

### 2. `ConceptPrototypeChannel` 的作用（channel 维度的概念原型）

文件：`net/concept_prototype_channel.py`

- **目标**：不再在空间维度上划分区域，而是从 **channel 维度** 学习一组可解释的概念原型，刻画「每个概念原型关注哪些 channels」。
- **关键设计**：
  - 概念原型 `q_k` 的维度是 \(H \times W\)（空间模式），而不是 channel 维度。
  - 对于输入特征 `features`，形状为 `(B, C, H, W)`：
    1. 将每个 channel 展开为长度为 \(H \times W\) 的向量，得到 `(B, C, H*W)`。
    2. 对每个 channel 与每个概念原型计算 **负平方欧氏距离**：
       \[
       -\| \text{channel}_c^{(b)} - q_k \|^2
       \]
    3. 在概念维度上做 Softmax，得到 `attention_weights_channel`，形状 `(B, num_concepts, C)`，表示每个概念对每个 channel 的注意力权重。
    4. 再加上可学习的 `channel_bias`，模拟论文中空间偏置在 channel 维度的版本。
  - 通过 `argmax`，为每个 channel 分配一个「主概念」，生成概念 channel 图 `concept_channel_maps`：
    - 形状 `(B, num_concepts, C)`；
    - 第 `k` 个概念对应的向量中，属于该概念的 channels 位置为相应注意力权重，其余为 0。

**输出**：
- `concept_scores`：每个概念的全局激活分数（对 channel 取平均）。
- `concept_activations_channel`：每个概念在每个 channel 上的激活（主要用于解释性）。
- `attention_weights_channel`：Softmax 后的注意力权重。
- `concept_channel_maps`：离散化后（带权）的概念 channel 图 \(R\)，每个 channel 对应唯一一个概念。

---

### 3. `ConceptBasedPromptLearningChannel` 的作用（从概念到空间 prompt）

文件：`net/concept_prototype_channel.py`

- **目标**：按照论文逻辑，从概念 channel 图 \(R\) 出发，对同一概念对应的所有 channels 做平均，生成该概念在空间上的 prompt。
- **输入**：当前层的 feature map `features`，形状 `(B, C, H, W)`。
- **过程**：
  1. 调用 `ConceptPrototypeChannel`，得到：
     - `concept_channel_maps` `(B, num_concepts, C)`。
  2. 对于每个概念 `k`：
     - 取出通道维度上的权重 `channel_map_k = concept_channel_maps[:, k, :]`。
     - 扩展为 `(B, C, 1, 1)` 与原始特征逐通道相乘，得到加权特征 `masked_features`。
     - 计算 `channel_sum = Σ_c channel_map_k[b, c]`，作为归一化因子。
     - 在 channel 维度上求和后除以 `channel_sum`，得到概念 `k` 的空间 prompt：
       \[
       \text{prompt}_k^{(b)}(i,j)
       = \frac{\sum_c \text{features}^{(b)}_{c,i,j} \cdot \text{channel\_map\_k}^{(b)}(c)}{\sum_c \text{channel\_map\_k}^{(b)}(c)}
       \]
  3. 将所有概念的 prompt 堆叠，得到：
     - `prompts`，形状 `(B, num_concepts, H, W)`。

- **输出**：
  - `prompts`：每个概念一张 H×W 的空间 prompt。
  - `concept_scores`：概念激活分数。
  - `concept_channel_maps`：概念对应的 channel 分配。

**在主网络中的角色**：  
> 它把「channel 维度的概念划分」转化为「空间域的 prompts」，作为后续层次化融合和 PIM 输入的原始 prompt 列表。

---

### 4. `HierarchicalPromptFusionChannel` 的作用（层次化分组 + 一致性约束）

文件：`net/hierarchical_fusion_channel.py`

#### 4.1 模块目的

1. **在细粒度和粗粒度 prompts 之间建立分组关系**：
   - 例如：
     - Level 1：15 个细粒度 prompts；
     - Level 2：10 个 prompts；
     - Level 3：5 个 prompts。
   - 使用线性层 + Gumbel-Softmax 学习“哪些细粒度 prompts 属于同一组”，使得：
     - Level1 的 15 个 prompts 分到 10 组；
     - Level2 的 10 个 prompts 分到 5 组。

2. **对 prompts 的 channel 关注模式施加跨层一致性约束**：
   - 同一组细粒度 prompts 聚合后的 channel 分布，应该接近对应粗粒度 prompt 的 channel 分布。
   - 通过 KL 散度定义概念一致性损失。

#### 4.2 具体流程

1. **分组（grouping）**：
   - 输入：
     - `fine_prompts`：形状 `(B, num_fine_prompts, prompt_dim)`；
     - `coarse_prompts`：形状 `(B, num_coarse_prompts, prompt_dim)`。
   - 使用 `grouping_layer`（线性层）得到 `grouping_logits`，再通过 `gumbel_softmax` 得到：
     - `grouping_weights`，形状 `(B, num_fine_prompts, num_groups)`。
   - 训练时：`hard=False`，一个细粒度 prompt 可以「软性地」参与多个组（不同组权重不同）。
   - 推理时：`hard=True`，每个细粒度 prompt 只会被分配到某一个确定组（one-hot）。

2. **向量级 prompt 融合**：
   - 使用 `einsum('bfd,bfg->bgd')` 按 `grouping_weights` 对 `fine_prompts` 进行加权平均：
     - 得到 `grouped_fine_prompts`，形状 `(B, num_groups, prompt_dim)`。
   - 这一步更多用于与 channel maps 的一致性约束配合，而不是直接喂给 UNet。

3. **channel 一致性损失（consistency loss）**：
   - 输入：
     - `fine_channel_maps`：形状 `(B, num_fine_prompts, C_fine)`；
     - `coarse_channel_maps`：形状 `(B, num_coarse_prompts, C_coarse)`；
     - `grouping_weights`：细粒度 prompt 到组的权重。
   - 若 `C_fine != C_coarse`，则通过可学习线性层 `channel_projection` 将细粒度 channel maps 投影到粗粒度维度：
     - `(B, num_fine_prompts, C_fine) -> (B, num_fine_prompts, C_coarse)`。
     - 可理解为网络学习「哪些细粒度通道应该聚合到同一个粗粒度通道」的映射矩阵。
   - 使用 `einsum('bfc,bfg->bgc')` 按组聚合细粒度 channel maps，得到每一组的细粒度 channel 分布。
   - 对每一组：
     - `grouped_fine_channels[b, g, :]` 与 `coarse_channel_maps[b, g, :]` 归一化为概率分布；
     - 计算 `KL( grouped_fine || coarse )`，作为概念一致性损失。

#### 4.3 与主网络实际使用的关系

- `HierarchicalPromptFusionChannel.forward` 返回：
  - `grouped_fine_prompts`：向量级的分组结果（主要用于结构与 loss）；
  - `grouping_weights`：细粒度 prompt 到组的分配权重；
  - `consistency_loss`：KL 散度损失。

- **真正喂给 UNet 的 fused prompts**：
  - 在 `model.py` 中，并不是直接使用 `grouped_fine_prompts` 作为输入，而是：
    - 使用 `grouping_weights` 对空间域的 prompts 做融合：
      - 例如 Level2 → Level3：
        - `prompts_level2`：`(B, 10, H, W)`；
        - `grouping_weights_2to3`：`(B, 10, 5)`；
        - 空间域融合：
          \[
          \text{grouped\_prompts\_2to3}[b, g, i, j]
          = \sum_f \text{prompts\_level2}[b, f, i, j] \cdot w_{b,f,g}
          \]
        - 得到 `(B, 5, H, W)` 的 fused prompts。
    - fused prompts 再经过对应的 `1×1 Conv` 投影到目标 channel 数，作为 `decX_param` 拼接到该层 feature 上。

因此：

> `HierarchicalPromptFusionChannel` 一方面为不同层的 prompts 建立「细粒度→粗粒度」的分组结构，并通过 KL 一致性损失约束这种结构；另一方面，它输出的 `grouping_weights` 被用来在**空间域**对原始 prompts 做加权融合，得到真正喂给 UNet 主干的 fused prompts。

---

### 5. 与原始 PromptIR 的对比总结（一句话版）

- **原始 PromptIR**：每层使用 PromptGenBlock 直接生成 prompts，与特征拼接后送入 PIM。
- **当前 IVPT 集成版本**：
  1. 每层从特征图中通过 `ConceptPrototypeChannel + ConceptBasedPromptLearningChannel` 挖掘一组 channel 概念，并生成空间 prompt 列表。
  2. 使用 `HierarchicalPromptFusionChannel` 建立细粒度与粗粒度 prompts 的分组关系，通过 Gumbel-Softmax 学习分组，并在 channel 维度上用 KL 散度做跨层一致性约束。
  3. 利用分组权重在空间域对 prompts 做融合，得到层次化 fused prompts，经 `1×1 Conv` 投影到目标通道后，与原始特征拼接送入 PIM。

这样就把原论文中「基于概念原型 + 多层次 prompt 分组 + 概念区域一致性损失」的思路，迁移并嵌入到了 PromptIR 的 UNet 解码器结构中。


