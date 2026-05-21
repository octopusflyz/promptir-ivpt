# ADMM 驱动的三层 Decoder 网络改造计划

## 一、理论基础回顾

### 1.1 退化模型与 MAP 目标

退化函数：
$$y = t \odot x + (1 - t) \odot A + S$$

MAP 优化目标（代入先验 $\Omega(P)$）：
$$\min_{x,\, t,\, A,\, S,\, w} \; \frac{1}{2\sigma^2}\|y - F(x, P)\|^2 + \lambda\,\|x\|_p^p + \alpha\!\left\|P - \sum_{i} w_i D_i\right\|_p^p + \beta\|w - s\|_p^p$$

其中 $P = \{t, A, S\}$，$\mathbf{D}=\{D_i\}$ 为离线预优化的字典。

### 1.2 ADMM 引入的辅助变量与约束

引入三个辅助变量解耦耦合项：

| 辅助变量 | 约束 | 近端/闭式解 |
|---------|------|-----------|
| $u$ | $u = x$ | 保真项的平滑版本 |
| $v$ | $v = P - \sum_i w_i D_i$ | 字典一致性残差 |
| $z$ | $z = w$ | $w$ 的近端约束版本 |

增广拉格朗日函数：
$$\mathcal{L}_\rho = \frac{1}{2\sigma^2}\|y - F(u, P)\|^2 + \lambda\,\|x\|_p^p + \alpha\,\|v\|_p^p + \beta\,\|z - s\|_p^p + \frac{\rho_1}{2}\|u - x + \mu_1\|^2 + \frac{\rho_2}{2}\left\|v - P + \sum_i w_i D_i + \mu_2\right\|^2 + \frac{\rho_3}{2}\|z - w + \mu_3\|^2$$

### 1.3 ADMM 各子问题的闭式解

**$x$-update（近端算子）：**
$$x^{k+1} = \operatorname{prox}_{\lambda/\rho_1}(u^k + \mu_1^k)$$

**$u$-update（线性最小二乘）：**
$$u^{k+1} = \left(\frac{1}{\sigma^2}J^\top J + \rho_1 I\right)^{-1}\left(\frac{1}{\sigma^2}J^\top(y - F_0) + \rho_1(x^{k+1} - \mu_1^k)\right)$$

**$(A, S)$-update（逐像素 $2\times2$ 闭式解）：**
对每像素 $j$，设 $a_j = 1 - t_j^k$，则：
$$\begin{bmatrix} A_j^{k+1} \\ S_j^{k+1} \end{bmatrix} = \left(\frac{1}{\sigma^2}\begin{bmatrix} a_j^2 & a_j \\ a_j & 1 \end{bmatrix} + \rho_2 I_2\right)^{-1}\left(\frac{r_j^k}{\sigma^2}\begin{bmatrix} a_j \\ 1 \end{bmatrix} + \rho_2\begin{bmatrix} \tilde{A}_j^k \\ \tilde{S}_j^k \end{bmatrix}\right)$$

**$w$-update（闭式解，$p=2$）：**
$$w^{k+1} = \frac{2\beta\,s + \rho_3(z^k + \mu_3^k)}{2\beta + \rho_3}$$

**$z$-update（近端算子）：**
$$z^{k+1} = \operatorname{prox}_{\beta/\rho_3}(w^k - \mu_3^k)$$

**$v$-update（近端算子）：**
$$v^{k+1} = \operatorname{prox}_{\alpha/\rho_2}\left(P^{k+1} - \sum_i w_i^{k+1} D_i + \mu_2^k\right)$$

**对偶更新：**
$$\mu_1^{k+1} = \mu_1^k + u^{k+1} - x^{k+1}$$
$$\mu_2^{k+1} = \mu_2^k + v^{k+1} - P^{k+1} + \sum_i w_i^{k+1} D_i$$
$$\mu_3^{k+1} = \mu_3^k + z^{k+1} - w^{k+1}$$

---

## 二、网络三层与三轮 ADMM 迭代的对应关系

### 2.1 整体架构映射

三层 decoder 堆叠对应三轮 ADMM 迭代，每层内部依次执行完整的一套 ADMM 子问题更新：

```
Level 3 (最小分辨率, 16×16)  ──→  ADMM 第 1 轮
Level 2 (中分辨率, 32×32)    ──→  ADMM 第 2 轮
Level 1 (大分辨率, 64×64)    ──→  ADMM 第 3 轮
Refinement                      ──→  最终精修
```

### 2.2 每层内部的 ADMM 迭代循环

进入该层时，使用上一层输出的结果作为初始值：
- $x$ ← 上一 decoder 层的输出特征
- $P$ ← 上一 PromptBlock 输出的物理地图
- $z$ ← 上一 PromptBlock 的权重（作为 $z$ 的初始值）
- $\mu_1, \mu_2, \mu_3$ ← 上一层的对偶残差累积量

---

## 三、每层四步 ADMM 更新与网络模块的精确对应

### Step 1（PromptGenBlock）：更新 $z$、$w$，并合成物理地图 $P = \{A, S\}$

**对应 ADMM 的 $z$-update + $w$-update，同时合成 $P$**

**Step 1a — $z$ 的近端更新：**
$$z^{k+1} = \operatorname{prox}_{\beta/\rho_3}(w^k - \mu_3^k)$$

网络对应：特征图与原型的相似度匹配隐式完成近端约束。相似度向量 $s$ 来自 `PrototypeBasedPrompt`（输入特征经 GAP → 与可学习原型 $\Pi$ 计算余弦相似度），$z$ 通过 softmax 后的权重 `prompt_weights` 得到。

**Step 1b — $w$ 的字典组合更新 + $P$ 合成：**
$$w^{k+1} = \frac{2\beta\,s + \rho_3(z^k + \mu_3^k)}{2\beta + \rho_3}$$
$$P^{k+1} = \sum_i w_i^{k+1} D_i$$

网络对应：`PromptGenBlock` 中 $w$ 经 Linear + Softmax 生成 `prompt_weights`，与可学习 prompt 基 $D^{(i)}$ 加权求和得到 $B\_map$。$B\_map$ 即为物理地图 $P$ 的近似（对应 $A$ 和 $S$ 的空间分布）。

**关于 $t$ 的处理：** $t$（透射率）直接从 decoder 当前层特征中提取，作为固定值参与退化模型。在退化模型 $y = t \odot x + (1-t) \odot A + S$ 中，$t$ 反映场景深度信息，与 $x$ 自然耦合，不在 PromptBlock 中更新——而是通过 **Step 3（MambaBlock）** 中的 $u$ 更新间接由雅可比 $J_F$ 影响。

---

### Step 2（TransformerBlock + ChannelReduce）：更新物理地图 $P = \{A, S\}$ 的特征表示

**对应 ADMM 的 $(A, S)$-update**

ADMM 中 $(A, S)$ 通过逐像素 $2\times2$ 线性系统闭式更新：
$$\begin{bmatrix} A_j^{k+1} \\ S_j^{k+1} \end{bmatrix} = \left(\frac{1}{\sigma^2}\begin{bmatrix} a_j^2 & a_j \\ a_j & 1 \end{bmatrix} + \rho_2 I_2\right)^{-1}\left(\frac{r_j^k}{\sigma^2}\begin{bmatrix} a_j \\ 1 \end{bmatrix} + \rho_2\begin{bmatrix} \tilde{A}_j^k \\ \tilde{S}_j^k \end{bmatrix}\right)$$

网络对应：`TransformerBlock`（`noise_level3/2/1`）承担这一角色：
- 输入：`decoder_level3` 特征（$u^{k+1}$ 的近似）和 PromptBlock 合成的 $P$（$A, S$）沿通道维拼接
- Transformer 自注意力在空间位置联合建模 $(A, S)$ 与 $F$ 的关系，隐式求解上述线性系统
- 输出：$F_m$（经过物理地图调制的降质特征），作为 Step 3 的近端梯度参照

---

### Step 3（MambaBlock）：更新 $u$ 和 $x$

**对应 ADMM 的 $x$-update + $u$-update 的联合近似**

**Step 3a — $x$ 的近端更新（先验约束）：**
$$x^{k+1} = \operatorname{prox}_{\lambda/\rho_1}(u^k + \mu_1^k)$$

网络对应：双向 Mamba（行方向 + 列方向）实现隐式近端算子。Mamba 的选择性状态空间机制根据输入内容自适应调整状态转移，实现非局部空间交互。

**Step 3b — $u$ 的保真项更新：**
$$u^{k+1} = \left(\frac{1}{\sigma^2}J^\top J + \rho_1 I\right)^{-1}\left(\frac{1}{\sigma^2}J^\top(y - F_0) + \rho_1(x^{k+1} - \mu_1^k)\right)$$

网络对应：skip 连接注入 encoder 特征（包含退化信息 $y$ 的高频残差），在 Mamba 内与 $P$ 调制的特征 $F_m$ 融合，相当于在 $u$ 的梯度中注入物理一致性约束。

**MambaBlock 内部的具体操作对应：**
```
残差 r = t ⊙ (F_m - t ⊙ x)        ← 近端梯度（由物理地图 t 调制）
x ← x + η' · r                    ← u-update（保真项梯度下降）
x ← x + Mamba(x_normed)           ← x-update（近端算子 prox_{λ/ρ₁}）
x ← x + FFN(x_normed)             ← 非线性近端映射
```

---

### Step 4（层间传递）：更新对偶变量 $\mu_1, \mu_2, \mu_3$

**对应 ADMM 的 dual update**

ADMM 对偶更新：
$$\mu_1^{k+1} = \mu_1^k + u^{k+1} - x^{k+1}$$
$$\mu_2^{k+1} = \mu_2^k + v^{k+1} - P^{k+1} + \sum_i w_i^{k+1} D_i$$
$$\mu_3^{k+1} = \mu_3^k + z^{k+1} - w^{k+1}$$

网络对应：相邻层之间传递对偶残差，形成迭代闭环。

---

## 四、需要加入或修改的内容（按优先级排序）

### 高优先级：保证 ADMM 结构完整性

#### 1. `z` 缓冲和对偶变量缓冲（层间传递）

**问题：** 当前网络层间没有传递 $z$ 和 $\mu_1, \mu_2, \mu_3$，三层之间是开环的。

**修改文件：** `net/model.py`

**具体修改：** 在 `PromptIR` 类中增加三个可学习的残差缓冲：

```python
# 在 PromptIR.__init__ 中新增
self.mu1_buffer = nn.Parameter(torch.zeros(1, dim*2, 64, 64))    # 对偶变量 μ₁
self.mu2_buffer = nn.Parameter(torch.zeros(1, dim*2, 16, 16))    # 对偶变量 μ₂ (Level3尺度)
self.mu3_buffer = nn.Parameter(torch.zeros(1, 5))               # 对偶变量 μ₃
self.z_buffer = nn.Parameter(torch.zeros(1, 5))                  # 辅助变量 z
```

在 forward 中，每层结束后更新对偶残差：
```python
# Level 3 结束后
self.mu1_buffer = self.mu1_buffer + (u3 - x3)      # 原始残差 u - x
self.mu2_buffer = self.mu2_buffer + (v3 - P3)     # 原始残差 v - P + ΣwD
self.mu3_buffer = self.mu3_buffer + (z3 - w3)     # 原始残差 z - w
```

---

#### 2. `v` 的残差追踪（字典一致性残差）

**问题：** 当前没有追踪 $v = P - \sum_i w_i D_i$。

**修改文件：** `net/model.py` 和 `net/prototype_based_prompt.py`

**具体修改：** 在 `PromptGenBlock.forward` 中显式计算：
```python
# v = P - Σw_i * D_i 的残差追踪
D_weighted = (prompt_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) *
              self.prompt_param.unsqueeze(0).repeat(B,1,1,1,1,1).squeeze(1)).sum(dim=1)
# 残差 v 用于对偶更新 μ₂
v_residual = P_map - D_weighted
```

---

#### 3. `t` 的轻量预测头

**问题：** 当前 $t$（透射率）没有显式建模。

**修改文件：** `net/model.py`

**具体修改：** 在每层 decoder 入口添加轻量预测头：
```python
# 在 PromptIR.__init__ 中新增
self.t_head = nn.Sequential(
    nn.Conv2d(dim*2, dim, kernel_size=3, padding=1),
    nn.GELU(),
    nn.Conv2d(dim, 1, kernel_size=3, padding=1),
    nn.Sigmoid()
)

# 在 forward 中每层调用
t = self.t_head(decoder_input)  # 输出 t ∈ (0,1)
```

---

### 中优先级：提升理论对应

#### 4. 约束 $w$ 和 $z$ 的更新来自 ADMM 闭式解

**问题：** 当前 `w` 直接由 softmax 生成，缺少 $z$-update 和对偶残差的交互。

**修改文件：** `net/prototype_based_prompt.py`

**具体修改：** 在 `PromptGenBlock` 中引入 $z$ 和 $\mu_3$ 的残差缓冲，并让 $w$ 的生成显式依赖 ADMM 闭式解：
```python
# w 的 ADMM 闭式解: w = (2β·s + ρ₃(z + μ₃)) / (2β + ρ₃)
# 当前网络取 ρ₃ → ∞, β 有限，则 w ≈ s（相似度向量）
# 但为了ADMM结构，需保留 z 和 μ₃ 的残差追踪
rho3 = torch.exp(self.rho3_param)  # 可学习的惩罚参数
w_admm = (2 * self.beta * s + rho3 * (z_buffer + mu3_buffer)) / (2 * self.beta + rho3)
```

---

#### 5. TransformerBlock 中 $(A, S)$ 的物理约束建模

**问题：** 当前 TransformerBlock 没有显式建模 $(A, S)$ 的物理意义。

**修改文件：** `net/model.py`

**具体修改：** 将 `noise_level3/2/1`（TransformerBlock）替换为物理感知的双分支结构：
```python
class PhysicalTransformerBlock(nn.Module):
    def __init__(self, dim, ...):
        super().__init__()
        # A, S 的特征分支（加性退化）
        self.as_branch = nn.Sequential(
            nn.Conv2d(dim + dim_prompt, dim, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim, 2, 1)  # 输出 A 和 S 的 2 通道
        )
        # u 的特征分支（保真项）
        self.u_branch = TransformerBlock(dim, ...)

    def forward(self, x, P, u, mu2):
        # F_m = u + μ₂（来自 (A,S)-update 的闭式参照）
        # AS = self.as_branch(torch.cat([x, P], 1))
        # P_new = AS  # 更新后的 (A, S) 即 P
        # u_new = self.u_branch(x)
        ...
```

---

### 低优先级：收敛性保障

#### 6. ADMM 残差监控损失

**修改文件：** `train.py`

**具体修改：** 添加残差监控损失驱动网络接近 ADMM 不动点：
```python
def admm_residual_loss(model, y):
    # 原始残差
    r_primal_v = model.v_buffer      # v = P - Σw_iD_i
    r_primal_z = model.z_buffer      # z = w
    r_primal_ux = model.u_buffer     # u = x

    # 对偶残差
    r_dual_mu2 = model.d_mu2_buffer  # μ₂ 的变化
    r_dual_mu3 = model.d_mu3_buffer  # μ₃ 的变化

    loss_rho = (
        torch.mean(r_primal_v ** 2) +
        torch.mean(r_primal_z ** 2) +
        torch.mean(r_primal_ux ** 2) +
        torch.mean(r_dual_mu2 ** 2) +
        torch.mean(r_dual_mu3 ** 2)
    )
    return 0.01 * loss_rho
```

---

## 五、修改文件清单

| 文件 | 改动内容 |
|------|---------|
| `net/model.py` | 新增 `mu1/2/3_buffer`、`z_buffer`；新增 `t_head` 预测头；替换 `TransformerBlock` 为 `PhysicalTransformerBlock`；修改 forward 层间传递残差 |
| `net/prototype_based_prompt.py` | 引入 $w$ 的 ADMM 闭式解近似；显式追踪 $v$ 残差 |
| `train.py` | 新增 ADMM 残差监控损失 |

---

## 六、三层 decoder 的数据流图

```mermaid
flowchart TD
    subgraph L3["Level 3 — ADMM 第 1 轮 (16×16)"]
        direction TB
        E3["encoder_skip_3 (y的信息)"]
        F3["decoder_level3特征 (x^{k})"]
        P3["PromptGenBlock\nz,w → P={A,S}"]
        T3["Transformer\n(A,S)-update"]
        M3["MambaBlock\nu,x-update"]
        V3["v = P - Σw_iD_i"]
        MU3["μ₁,μ₂,μ₃ 更新"]
    end

    subgraph L2["Level 2 — ADMM 第 2 轮 (32×32)"]
        direction TB
        E2["encoder_skip_2"]
        F2["decoder_level2特征"]
        P2["PromptGenBlock (接收μ₂,μ₃残差)"]
        T2["Transformer"]
        M2["MambaBlock"]
        V2["v = P - Σw_iD_i"]
        MU2["μ₁,μ₂,μ₃ 更新"]
    end

    subgraph L1["Level 1 — ADMM 第 3 轮 (64×64)"]
        direction TB
        E1["encoder_skip_1"]
        F1["decoder_level1特征"]
        P1["PromptGenBlock (接收μ₂,μ₃残差)"]
        T1["Transformer"]
        M1["MambaBlock"]
        V1["v = P - Σw_iD_i"]
        MU1["μ₁,μ₂,μ₃ 更新"]
    end

    subgraph Refine["Refinement — 最终精修"]
        R["MambaBlock堆叠\n最终 x 精修"]
        Out["out = x + inp_img"]
    end

    L3 -->|"x³, P³, μ₁/₂/₃"| L2
    L2 -->|"x², P², μ₁/₂/₃"| L1
    L1 -->|"x¹, P¹, μ₁/₂/₃"| Refine
    Refine --> Out

    E3 --> T3
    E2 --> T2
    E1 --> T1

    F3 --> P3
    F2 --> P2
    F1 --> P1

    P3 --> T3
    P2 --> T2
    P1 --> T1

    T3 --> M3
    T2 --> M2
    T1 --> M1

    M3 --> V3 --> MU3
    M2 --> V2 --> MU2
    M1 --> V1 --> MU1
```

---

## 七、总结对照表

| 当前模块 | 对应的 ADMM 步骤 | 需要补充/修改 |
|---------|---------------|-------------|
| `PromptGenBlock` | **Step 1: $z$-update + $w$-update** | 引入 $z$、`$\mu_3$` 残差缓冲；$w$ 应近似闭式解 $(2\beta s + \rho_3(z+\mu_3))/(2\beta+\rho_3)$ |
| `TransformerBlock` | **Step 2: $(A,S)$-update** | 拆分为 $A$/$S$ 双分支；显式建模逐像素 $2\times2$ 线性系统的物理意义 |
| `MambaBlock` | **Step 3: $x$-update + $u$-update** | 添加 $t$ 预测头；skip 特征注入对应 $J_F$ 的物理调制 |
| 层间传递 | **Step 4: dual update $\mu_1,\mu_2,\mu_3$** | 新增 `mu1/2/3_buffer`、`z_buffer`、`v_buffer` 作为可学习/可追踪参数 |
| `PrototypeBasedPrompt` | **$s$ 的计算（近端参考向量）** | $s$ 通过余弦相似度得到，直接驱动 $w$ 的生成 |
