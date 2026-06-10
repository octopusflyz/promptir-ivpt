## PromptIR: Prompting for All-in-One Blind Image Restoration
## Vaishnav Potlapalli, Syed Waqas Zamir, Salman Khan, and Fahad Shahbaz Khan
## https://arxiv.org/abs/2306.13090


import torch
# print(torch.__version__)
import torch.nn as nn
import torch.nn.functional as F
from pdb import set_trace as stx
import numbers

from einops import rearrange
from einops.layers.torch import Rearrange
import time


##########################################################################
## Layer Norm

def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x,h,w):
    return rearrange(x, 'b (h w) c -> b c h w',h=h,w=w)

class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma+1e-5) * self.weight
    




    

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma+1e-5) * self.weight + self.bias


class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type =='BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)



##########################################################################
## Gated-Dconv Feed-Forward Network (GDFN)
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)

        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)

        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1, groups=hidden_features*2, bias=bias)

        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x



##########################################################################
## Multi-DConv Head Transposed Self-Attention (MDTA)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        self.qkv = nn.Conv2d(dim, dim*3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim*3, dim*3, kernel_size=3, stride=1, padding=1, groups=dim*3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        


    def forward(self, x):
        b,c,h,w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q,k,v = qkv.chunk(3, dim=1)   
        
        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)
        
        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out



class resblock(nn.Module):
    def __init__(self, dim):

        super(resblock, self).__init__()
        # self.norm = LayerNorm(dim, LayerNorm_type='BiasFree')

        self.body = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PReLU(),
                                  nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False))

    def forward(self, x):
        res = self.body((x))
        res += x
        return res


##########################################################################
## Resizing modules
class Downsample(nn.Module):
    def __init__(self, n_feat):
        super(Downsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat//2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelUnshuffle(2))

    def forward(self, x):
        return self.body(x)

class Upsample(nn.Module):
    def __init__(self, n_feat):
        super(Upsample, self).__init__()

        self.body = nn.Sequential(nn.Conv2d(n_feat, n_feat*2, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.PixelShuffle(2))

    def forward(self, x):
        return self.body(x)


##########################################################################
## Transformer Block (原始 Attention 版本，保留以便对比)
class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(TransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x

##########################################################################
## MambaBlock: Mamba 风格的空间建模块（行/列双向序列处理）
class MambaBlock(nn.Module):
    def __init__(self, dim, num_heads=None, ffn_expansion_factor=2.66, bias=False, LayerNorm_type='WithBias'):
        """
        参数与 TransformerBlock 保持类似以便互换使用:
         - dim: 通道数
         - num_heads: 保留参数位置（Mamba 不使用）
         - ffn_expansion_factor, bias, LayerNorm_type: 用于内部 FFN / LayerNorm
        行为:
         - 优先使用 mamba_ssm.Mamba 对展平序列进行处理（需要外部安装 mamba_ssm）
         - 若不可用，回退到 depthwise conv 沿行/列方向进行聚合
        """
        super(MambaBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

        try:
            from mamba_ssm import Mamba
            self._use_mamba = True
            # Mamba expects (batch, seq_len, dim)
            self.mamba_row = Mamba(d_model=dim)
            self.mamba_col = Mamba(d_model=dim)
        except Exception:
            self._use_mamba = False
            print("no mamba")
            self.mamba_row = nn.Conv2d(dim, dim, kernel_size=(1,3), padding=(0,1), groups=dim, bias=bias)
            self.mamba_col = nn.Conv2d(dim, dim, kernel_size=(3,1), padding=(1,0), groups=dim, bias=bias)

    def forward(self, x, mu1_update=None):
        b, c, h, w = x.shape
        x_norm = self.norm1(x)

        # 行方向处理
        xr = rearrange(x_norm, 'b c h w -> (b h) w c')  # (B*H, W, C)
        if self._use_mamba:
            xr = self.mamba_row(xr)
            xr = rearrange(xr, '(b h) w c -> b c h w', b=b, h=h, w=w)
        else:
            xr_4d = rearrange(xr, '(b h) w c -> b c h w', b=b, h=h, w=w)
            xr_4d = self.mamba_row(xr_4d)
            xr = rearrange(xr_4d, 'b c h w -> b c h w')

        # 列方向处理
        xc = rearrange(x_norm, 'b c h w -> (b w) h c')  # (B*W, H, C)
        if self._use_mamba:
            xc = self.mamba_col(xc)
            xc = rearrange(xc, '(b w) h c -> b c h w', b=b, w=w, h=h)
        else:
            xc_4d = rearrange(xc, '(b w) h c -> b c h w', b=b, w=w, h=h)
            xc_4d = self.mamba_col(xc_4d)
            xc = rearrange(xc_4d, 'b c h w -> b c h w')

        spatial_out = (xr + xc) * 0.5
        x = x + spatial_out
        # u-update: μ1 注入在 spatial_out 之后、ffn 之前
        if mu1_update is not None:
            x = x + mu1_update
        x = x + self.ffn(self.norm2(x))
        return x


##########################################################################
## MambaBlockWithUpdate: 将 u-update μ1 注入封装到 decoder 内部，
## 在 spatial_out 注入之后、ffn 之前执行。
## 使用方式: decoder = MambaBlockWithUpdate(mamba_blocks, mu1_proj, eta)
##           out = decoder(x, mu)  # mu1 自动从 mu 投影并注入
##########################################################################
class MambaBlockWithUpdate(nn.Module):
    def __init__(self, mamba_blocks, mu1_proj, eta=0.05):
        super().__init__()
        self.blocks = mamba_blocks
        self.mu1_proj = mu1_proj
        self.eta = eta

    def forward(self, x, mu=None):
        if mu is None:
            for blk in self.blocks:
                x = blk(x)
            return x
        mu1_update = self.eta * F.interpolate(
            self.mu1_proj(mu), size=x.shape[-2:], mode='bilinear', align_corners=False
        )
        for blk in self.blocks:
            x = blk(x, mu1_update)
        return x



##########################################################################
## Overlapped image patch embedding with 3x3 Conv
class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=48, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)

        return x




##########################################################################
##---------- Prompt Gen Module -----------------------
from .prototype_based_prompt import PrototypeBasedPrompt #更改

class PromptGenBlock(nn.Module):
    def __init__(self,prompt_dim=128,prompt_len=5,prompt_size = 96,lin_dim = 192, in_channels=192):
        super(PromptGenBlock,self).__init__()
        # 从浅到深层（1 5 64 64 64） （1 5 128 32 32） （1 5 320 16 16）
        self.prompt_param = nn.Parameter(torch.rand(1,prompt_len,prompt_dim,prompt_size,prompt_size))
        self.linear_layer = nn.Linear(lin_dim,prompt_len)
        self.conv3x3 = nn.Conv2d(prompt_dim,prompt_dim,kernel_size=3,stride=1,padding=1,bias=False)
        
        # 初始化 prototype-based prompt 模块
        # 传入 prompt_size 作为 spatial_hw，确保 prototypes 参数在初始化时就被创建
        # 这避免了动态创建参数导致的参数顺序不一致问题
        # PrototypeBasedPrompt 内部直接使用固定常量 SIMILARITY_WEIGHT，确保模型结构固定
        self.prototype_prompt = PrototypeBasedPrompt(
            num_prototypes=5, #改成15
            spatial_hw=(prompt_size, prompt_size)  # 使用 prompt_size 确保参数总是初始化
        )

        # === 透射率细化模块（t_refine）===
        # 输入：原始特征 x (B, C, H, W)，其中 C 是 in_channels
        # 输出：和 latent 同维度的 (B, C, H, W) 传输扰动图
        # 结构：DW-Conv(k=3,p=1) → GELU → PW-Conv(k=1) → Sigmoid
        #   1. DW-Conv(C→C, k=3, p=1, groups=C)：轻量 3×3 空间上下文聚合
        #   2. GELU：非线性激活
        #   3. PW-Conv(C→C, k=1)：1×1 通道混合，实现跨通道感知
        #   4. Sigmoid：输出 (0,1)，作为传输扰动系数
        self.t_refine = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1, groups=in_channels),
            nn.GELU(),
            nn.Conv2d(in_channels, in_channels, kernel_size=1),
            nn.Sigmoid()
        )
        # 残差注入系数，可训练，方便后续调整
        self.alpha = nn.Parameter(torch.tensor(0.1))

        # ========== ADMM μ 投影层 ==========
        # mu3_proj: μ₃ (B, 5) → 投影到 (B, C, H, W) 再加到 latent 上
        # 对应 z-update: z^{k+1} = prox(w - μ₃)
        self.mu3_proj = nn.Linear(prompt_len, in_channels)
        # mu2_emb_proj: μ₂ (B, C, H, W) → GAP → (B, C) → 投影到 lin_dim 加到 emb 上
        # 对应 w-update: w 中含 μ₂ 项
        self.mu2_emb_proj = nn.Linear(in_channels, lin_dim)
        # mu3_emb_proj: μ₃ (B, 5) → 投影到 lin_dim 加到 emb 上（w-update 中含 μ₃ 项）
        self.mu3_emb_proj = nn.Linear(prompt_len, lin_dim)
        # mu2_w_proj: μ₂ (B, C, H, W) → GAP → (B, C) → 投影到 prompt_len 加到 prompt_weights 上
        # 对应 v-update: v^{k+1} = prox(P - Σw_iD_i - μ₂)
        self.mu2_w_proj = nn.Linear(in_channels, prompt_len)
        # mu2_conv_proj: μ₂ (B, C, H, W) → 投影到 prompt_dim，在 forward 中按实际尺寸插值
        # 对应 (A,S)-update: \tilde{b} = \hat{b} - v + μ₂，μ₂ 在 conv3x3 前注入
        self.mu2_conv_proj = nn.Conv2d(in_channels, prompt_dim, kernel_size=1)
        # 固定注入系数（ADMM 步长 η = 0.05，所有层统一）
        self.eta_fixed = 0.05
        
    def forward(self, x, mu1=None, mu2=None, mu3=None):
        """
        参数:
            x: 输入特征 (B, C, H, W)
            mu1: 对偶变量 μ₁ (B, C, H, W)，本层可能未使用（Level3 的 u-update 在 decoder_level3 后注入）
            mu2: 对偶变量 μ₂ (B, C, H, W)
            mu3: 对偶变量 μ₃ (B, 5)

        返回:
            prompt: torch.Tensor, 生成的prompt
            t_map: torch.Tensor, 透射率图 (B, C, H, W)，和输入特征同维度
        """
        B, C, H, W = x.shape

        # === z-update 注入 μ₃ ===
        # latent 进入 PromptGenBlock 前：latent = latent + η * proj(mu3)
        # 对应 ADMM 公式: z^{k+1} = prox(w^{k+1} - μ₃^k)
        if mu3 is not None:
            mu3_emb = self.mu3_proj(mu3)           # (B, 5) → (B, C)
            mu3_emb = mu3_emb.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
            x = x + self.eta_fixed * mu3_emb       # broadcast 加到 (B, C, H, W)

        # === 原有功能：channel-wise GAP → prototype matching → prompt weights → P={A,S} ===
        emb = x.mean(dim=(-2,-1))  # (B, C)
        emb = self.prototype_prompt.apply_to_embedding(x, emb, return_similarity=False)

        # === w-update 注入 μ₂, μ₃ ===
        # GAP 后的 embedding 进入 linear 前注入 μ₂, μ₃
        # 对应 ADMM w-update 公式含 μ₂, μ₃ 的项
        if mu2 is not None:
            mu2_emb = self.mu2_emb_proj(mu2.mean(dim=(-2,-1)))  # (B, C) → (B, lin_dim)
            emb = emb + self.eta_fixed * mu2_emb
        if mu3 is not None:
            mu3_emb = self.mu3_emb_proj(mu3)  # (B, 5) → (B, lin_dim)
            emb = emb + self.eta_fixed * mu3_emb

        prompt_weights = F.softmax(self.linear_layer(emb), dim=1)

        # === v-update 注入 μ₂ ===
        # prompt_weights 生成后、与 prompt_param 加权前注入 μ₂
        # 对应 ADMM 公式: v^{k+1} = prox(P - Σw_i^{k+1}D_i - μ₂^k)
        if mu2 is not None:
            mu2_w = self.mu2_w_proj(mu2.mean(dim=(-2,-1)))    # (B, C) → (B, prompt_len)
            prompt_weights = prompt_weights + self.eta_fixed * mu2_w
            prompt_weights = F.softmax(prompt_weights, dim=1)

        # 先加权求和，再上采样
        # 各个componets加权求和生成最终的prompt（小尺度）
        # 使用内部固定的 self.prompt_param
        prompt = prompt_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * self.prompt_param.unsqueeze(0).repeat(B,1,1,1,1,1).squeeze(1)
        prompt = torch.sum(prompt, dim=1)
        # 上采样到目标尺寸 原始大小 96*96
        prompt = F.interpolate(prompt, (H, W), mode="bilinear")

        # === (A,S)-update 注入 μ₂ ===
        # conv3x3 前对 prompt 注入 μ₂
        # 对应 ADMM (A,S)-update 公式: \tilde{b} = \hat{b} - v + μ₂
        if mu2 is not None:
            mu2_conv = self.mu2_conv_proj(
                F.interpolate(mu2, size=(H, W), mode='bilinear', align_corners=False)
            )  # (B, C, H, W) → (B, prompt_dim, H, W)
            prompt = prompt + self.eta_fixed * mu2_conv

        # conv细化
        prompt = self.conv3x3(prompt)

        # === 新增功能：pixel-wise 通道压缩 → t_map（透射率图）===
        # 直接将特征 x 送入 t_refine，由可学习的 Conv2d(C→C) 完成通道压缩
        # 替代原来不可学习的 x.mean(dim=1) 均等压缩
        # === t_map 生成（t 视为固定先验，不注入任何 μ）===
        t_map = self.t_refine(x)  # (B, C, H, W)，经细化后输出，和 x 同维度
        t_map = self.alpha * t_map  # 乘上可学习的残差系数

        return prompt, t_map

        # t_map = torch.zeros_like(x)  # 保持返回值维度兼容
        # ================================================================  



##########################################################################
##---------- PromptIR -----------------------

class PromptIR(nn.Module):
    def __init__(self, 
        inp_channels=3, 
        out_channels=3, 
        dim = 48,
        num_blocks = [4,6,6,8], 
        num_refinement_blocks = 4,
        heads = [1,2,4,8],
        ffn_expansion_factor = 2.66,
        bias = False,
        LayerNorm_type = 'WithBias',   ## Other option 'BiasFree'
        decoder = False,
    ):

        super(PromptIR, self).__init__()

        self.patch_embed = OverlapPatchEmbed(inp_channels, dim)
        
        
        self.decoder = decoder
        
        if self.decoder:
            # PromptGenBlock 内部使用固定常量，确保模型结构固定
            self.prompt1 = PromptGenBlock(prompt_dim=64,prompt_len=5,prompt_size = 64,lin_dim = 96,in_channels=96)
            self.prompt2 = PromptGenBlock(prompt_dim=128,prompt_len=5,prompt_size = 32,lin_dim = 192,in_channels=192)
            self.prompt3 = PromptGenBlock(prompt_dim=320,prompt_len=5,prompt_size = 16,lin_dim = 384,in_channels=384)
        
        
        self.chnl_reduce1 = nn.Conv2d(64,64,kernel_size=1,bias=bias)
        self.chnl_reduce2 = nn.Conv2d(128,128,kernel_size=1,bias=bias)
        self.chnl_reduce3 = nn.Conv2d(320,256,kernel_size=1,bias=bias)



        self.reduce_noise_channel_1 = nn.Conv2d(dim + 64,dim,kernel_size=1,bias=bias)
        self.encoder_level1 = nn.Sequential(*[MambaBlock(dim=dim, num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])
        
        self.down1_2 = Downsample(dim) ## From Level 1 to Level 2

        self.reduce_noise_channel_2 = nn.Conv2d(int(dim*2**1) + 128,int(dim*2**1),kernel_size=1,bias=bias)
        self.encoder_level2 = nn.Sequential(*[MambaBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])
        
        self.down2_3 = Downsample(int(dim*2**1)) ## From Level 2 to Level 3

        self.reduce_noise_channel_3 = nn.Conv2d(int(dim*2**2) + 256,int(dim*2**2),kernel_size=1,bias=bias)
        self.encoder_level3 = nn.Sequential(*[MambaBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])

        self.down3_4 = Downsample(int(dim*2**2)) ## From Level 3 to Level 4
        self.latent = nn.Sequential(*[MambaBlock(dim=int(dim*2**3), num_heads=heads[3], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[3])])
        
        self.up4_3 = Upsample(int(dim*2**2)) ## From Level 4 to Level 3
        self.reduce_chan_level3 = nn.Conv2d(int(dim*2**1)+192, int(dim*2**2), kernel_size=1, bias=bias)
        self.noise_level3 = TransformerBlock(dim=int(dim*2**2) + 512, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        self.reduce_noise_level3 = nn.Conv2d(int(dim*2**2)+512,int(dim*2**2),kernel_size=1,bias=bias)


        # --- μ₁ 投影层（decoder 内部 u-update 使用）---
        self.mu1_proj_L3_u = nn.Conv2d(dim*8, dim*4, kernel_size=1)   # 384→192
        self.mu1_proj_L2_u = nn.Conv2d(dim*4, dim*2, kernel_size=1)   # 192→96
        self.mu1_proj_L1_u = nn.Conv2d(dim*2, dim*2, kernel_size=1)  # 96→96

        # --- μ₁ update 投影层：concat 前将 μ₁ 投影到与 feat 相同通道数 ---
        self.mu1_proj_L3_to_L2 = nn.Conv2d(dim*8, dim*4, kernel_size=1)  # 384→192
        self.mu1_proj_L2_to_L1 = nn.Conv2d(dim*4, dim*2, kernel_size=1)  # 192→96

        # --- μ₂ update 投影层（独立于 μ₁）：concat 前将 μ₂ 投影到与 feat 相同通道数 ---
        self.mu2_proj_L3_to_L2 = nn.Conv2d(dim*8, dim*4, kernel_size=1)  # 384→192
        self.mu2_proj_L2_to_L1 = nn.Conv2d(dim*4, dim*2, kernel_size=1)  # 192→96

        # --- decoder（包装进 MambaBlockWithUpdate，自动在每个 block 内注入 u-update）---
        self.decoder_level3 = MambaBlockWithUpdate(
            nn.Sequential(*[MambaBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])]),
            self.mu1_proj_L3_u, eta=0.05
        )
        self.decoder_level2 = MambaBlockWithUpdate(
            nn.Sequential(*[MambaBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])]),
            self.mu1_proj_L2_u, eta=0.05
        )
        self.decoder_level1 = MambaBlockWithUpdate(
            nn.Sequential(*[MambaBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])]),
            self.mu1_proj_L1_u, eta=0.05
        )


        self.up3_2 = Upsample(int(dim*2**2)) ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(int(dim*2**2), int(dim*2**1), kernel_size=1, bias=bias)
        self.noise_level2 = TransformerBlock(dim=int(dim*2**1) + 224, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        self.reduce_noise_level2 = nn.Conv2d(int(dim*2**1)+224,int(dim*2**2),kernel_size=1,bias=bias)
        # （每层独立使用本层 t_map，以残差加法方式注入，系数 α=0.1）


        
        self.up2_1 = Upsample(int(dim*2**1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)

        self.noise_level1 = TransformerBlock(dim=int(dim*2**1)+64, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        self.reduce_noise_level1 = nn.Conv2d(int(dim*2**1)+64,int(dim*2**1),kernel_size=1,bias=bias)


        
        self.refinement = nn.Sequential(*[MambaBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])
                    
        self.output = nn.Conv2d(int(dim*2**1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

        # 固定注入系数（ADMM 步长 η = 0.05，所有层统一）
        self.eta_fixed = 0.05

        # ==============================================================
        # 链式 μ 传递设计
        # μ 的流向: init → Level3 → branch → Level2 → branch → Level1
        # 每个 Level 有独立的可学习 μ1, μ2, μ3（初始为零，训练中学到有用的方向）
        # ==============================================================

        # --- μ₁ 初始值生成器 ---
        # 从 Level3 的输入 latent（深层语义特征）预测初始 μ₁
        self.mu1_init = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
            nn.Linear(dim * 8, dim * 8),
            nn.ReLU(),
            nn.Linear(dim * 8, dim * 8 * 16 * 16),   # 输出 (384, 16, 16) 形状
            Rearrange('b (c h w) -> b c h w', c=dim*8, h=16, w=16)
        )

        # --- μ₂ 初始值生成器（独立于 μ₁）---
        # 从 Level3 的输入 latent（深层语义特征）预测初始 μ₂
        self.mu2_init = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),
            nn.Linear(dim * 8, dim * 8),
            nn.ReLU(),
            nn.Linear(dim * 8, dim * 8 * 16 * 16),   # 输出 (384, 16, 16) 形状
            Rearrange('b (c h w) -> b c h w', c=dim*8, h=16, w=16)
        )

        # --- μ₁ update 模块：融合当前层 μ₁ 和 feat，输出下一层分辨率的 μ₁ ---
        # Level3 → Level2: mu1_proj(384→192, 32x32) + feat(192, 32x32) → μ1_L2(192ch, 32x32)
        self.update_mu1_L3_to_L2 = nn.Sequential(
            nn.Conv2d(dim*4*2, dim*4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim*4, dim*4, kernel_size=3, padding=1),
        )
        # Level2 → Level1: mu1_proj(192→96, 64x64) + feat(96, 64x64) → μ1_L1(96ch, 64x64)
        self.update_mu1_L2_to_L1 = nn.Sequential(
            nn.Conv2d(dim*2*2, dim*2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim*2, dim*2, kernel_size=3, padding=1),
        )

        # --- μ₂ update 模块（独立于 μ₁）：融合当前层 μ₂ 和 feat，输出下一层分辨率的 μ₂ ---
        # Level3 → Level2: mu2_proj(384→192, 32x32) + feat(192, 32x32) → μ2_L2(192ch, 32x32)
        self.update_mu2_L3_to_L2 = nn.Sequential(
            nn.Conv2d(dim*4*2, dim*4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim*4, dim*4, kernel_size=3, padding=1),
        )
        # Level2 → Level1: mu2_proj(192→96, 64x64) + feat(96, 64x64) → μ2_L1(96ch, 64x64)
        self.update_mu2_L2_to_L1 = nn.Sequential(
            nn.Conv2d(dim*2*2, dim*2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(dim*2, dim*2, kernel_size=3, padding=1),
        )

        # --- μ3 初始值生成器 ---
        # 从 Level3 的输入 latent（深层语义特征）预测初始 prototype 权重 μ3
        self.mu3_init = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(start_dim=1),  # (B, C, 1, 1) → (B, C)
            nn.Linear(dim * 8, 5),
        )

        # --- μ3 update 模块：始终保持 (B, 5)，与当前层 feat 的 GAP 融合后更新 ---
        # Level3 → Level2: concat(mu3(5), GAP(feat_L3)(192)) → MLP → mu3_L2(5)
        self.update_mu3_L3_to_L2 = nn.Sequential(
            nn.Linear(5 + dim * 4, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, 5),
        )
        # Level2 → Level1: concat(mu3(5), GAP(feat_L2)(96)) → MLP → mu3_L1(5)
        self.update_mu3_L2_to_L1 = nn.Sequential(
            nn.Linear(5 + dim * 2, dim * 2),
            nn.ReLU(),
            nn.Linear(dim * 2, 5),
        )

        # μ1 投影层：用于 decoder feature 注入（保留，仅 decoder 外部预注入使用）
        self.mu1_proj_L3_inj = nn.Conv2d(dim*8, dim*4, kernel_size=1)   # 384→192
        self.mu1_proj_L2_inj = nn.Conv2d(dim*4, dim*2, kernel_size=1)   # 192→96
        self.mu1_proj_L1_inj = nn.Conv2d(dim*2, dim*2, kernel_size=1)   # 96→96

    def forward(self, inp_img, noise_emb=None):
        """
        链式 μ 传递设计：
          Level3 → Level2 → Level1（低分辨率到高分辨率）

        μ₁/μ₂/μ₃ 各自独立初始化、独立更新、独立注入各层：

        μ₁ 的流向（独立于 μ₂）:
          mu1_L3 = mu1_init(latent)          ← μ₁ 的源头
          Level3: mu1_L3 注入 → decoder_level3 → feat_L3
                  mu1_L2 = update_mu1_L3_to_L2(mu1_up, feat_L3)
          Level2: mu1_L2 注入 → decoder_level2 → feat_L2
                  mu1_L1 = update_mu1_L2_to_L1(mu1_up, feat_L2)
          Level1: mu1_L1 注入 → decoder_level1 → feat_L1 → 图像恢复 → loss → backward

        μ₂ 的流向（独立于 μ₁）:
          mu2_L3 = mu2_init(latent)          ← μ₂ 的源头
          Level3: mu2_L3 注入 → prompt3(w-update) → ...
                  mu2_L2 = update_mu2_L3_to_L2(mu2_up, feat_L3)
          Level2: mu2_L2 注入 → prompt2(w-update) → ...
                  mu2_L1 = update_mu2_L2_to_L1(mu2_up, feat_L2)
          Level1: mu2_L1 注入 → prompt1(w-update) → ...

        μ₃ 的流向（始终保持 (B, 5) 维度不变，通过 feat GAP 融合更新）:
          mu3_L3 = mu3_init(latent)        ← μ₃ 的源头 (B, 5)
          Level3: mu3_L3 注入 → prompt3(z-update) → ...
                  mu3_L2 = update_mu3_L3_to_L2(mu3, GAP(feat_L3))  → (B, 5)
          Level2: mu3_L2 注入 → prompt2(z-update) → ...
                  mu3_L1 = update_mu3_L2_to_L1(mu3, GAP(feat_L2))  → (B, 5)
          Level1: mu3_L1 注入 → prompt1(z-update) → ...

        参数:
            inp_img: 输入图像

        返回:
            out_dec_level1: 恢复的图像
        """
        device = inp_img.device
        B = inp_img.shape[0]

        # ========== 编码器（不涉及 μ）==========
        inp_enc_level1 = self.patch_embed(inp_img)
        out_enc_level1 = self.encoder_level1(inp_enc_level1)

        inp_enc_level2 = self.down1_2(out_enc_level1)
        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)
        out_enc_level3 = self.encoder_level3(inp_enc_level3)

        inp_enc_level4 = self.down3_4(out_enc_level3)
        latent = self.latent(inp_enc_level4)

        # ========== μ 源头初始化（μ₁、μ₂、μ₃ 独立初始化）==========
        mu1 = self.mu1_init(latent)  # (B, 384, 16, 16)
        mu2 = self.mu2_init(latent)  # (B, 384, 16, 16)
        mu3 = self.mu3_init(F.adaptive_avg_pool2d(latent, 1))  # (B, 5)

        # ==============================================================
        # Level3: 最低分辨率，通道数最高 (192ch, 16x16)
        # === prompt3 在 up4_3 之前注入（before dual 的原始顺序）===
        # === ADMM μ 链式更新：μ3 → μ_L2 → μ_L1 ===
        # ==============================================================
        if self.decoder:
            dec3_param, t3_map = self.prompt3(latent, mu1, mu2, mu3)
            latent = latent + t3_map
            latent = torch.cat([latent, dec3_param], 1)
            latent = self.noise_level3(latent)
            latent = self.reduce_noise_level3(latent)

        # --- up4_3 收到的是 reduce_noise_level3 输出的 192ch ---
        inp_dec_level3 = self.up4_3(latent)
        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)

        # μ₁ 注入（feature 注入）
        mu1_L3_in = F.interpolate(self.mu1_proj_L3_inj(mu1), size=inp_dec_level3.shape[-2:], mode='bilinear', align_corners=False)
        inp_dec_level3 = inp_dec_level3 + self.eta_fixed * mu1_L3_in

        # decoder 内部：每个 MambaBlock 在 spatial_out 后、ffn 前自动注入 u-update μ₁
        out_dec_level3 = self.decoder_level3(inp_dec_level3, mu1)

        # feat_L3 用于生成下一层 μ
        feat_L3 = out_dec_level3
        # μ₁ 链式更新：384ch/16×16 → 上采样到 32×32，投影到 192ch 以匹配 feat_L3
        mu1_up = self.mu1_proj_L3_to_L2(
            F.interpolate(mu1, size=feat_L3.shape[-2:], mode='bilinear', align_corners=False)
        )  # (B, 192, 32, 32)
        mu1 = self.update_mu1_L3_to_L2(torch.cat([mu1_up, feat_L3], dim=1))  # (B, 192, 32, 32)
        # μ₂ 链式更新：Level3 → Level2
        mu2_up = self.mu2_proj_L3_to_L2(
            F.interpolate(mu2, size=feat_L3.shape[-2:], mode='bilinear', align_corners=False)
        )  # (B, 192, 32, 32)
        mu2 = self.update_mu2_L3_to_L2(torch.cat([mu2_up, feat_L3], dim=1))  # (B, 192, 32, 32)
        # μ₃ 链式更新：始终保持 (B, 5)，与 feat 的 GAP 融合
        mu3_feat_gap = F.adaptive_avg_pool2d(feat_L3, 1).squeeze(-1).squeeze(-1)  # (B, 192)
        mu3 = self.update_mu3_L3_to_L2(torch.cat([mu3, mu3_feat_gap], dim=1))  # (B, 5)

        # ==============================================================
        # Level2: 中间分辨率 (192ch, 32x32)
        # === prompt2 在 decoder_level3 之后、up3_2 之前注入 ===
        # ==============================================================
        if self.decoder:
            dec2_param, t2_map = self.prompt2(out_dec_level3, mu1, mu2, mu3)
            out_dec_level3 = out_dec_level3 + t2_map
            out_dec_level3 = torch.cat([out_dec_level3, dec2_param], 1)
            out_dec_level3 = self.noise_level2(out_dec_level3)
            out_dec_level3 = self.reduce_noise_level2(out_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)

        # μ₁ 注入
        mu1_L2_in = F.interpolate(self.mu1_proj_L2_inj(mu1), size=inp_dec_level2.shape[-2:], mode='bilinear', align_corners=False)
        inp_dec_level2 = inp_dec_level2 + self.eta_fixed * mu1_L2_in

        # decoder 内部：每个 MambaBlock 在 spatial_out 后、ffn 前自动注入 u-update μ₁
        out_dec_level2 = self.decoder_level2(inp_dec_level2, mu1)

        # feat_L2 用于生成下一层 μ
        feat_L2 = out_dec_level2
        # μ₁ 链式更新：192ch/32×32 → 上采样到 64×64，投影到 96ch 以匹配 feat_L2
        mu1_up = self.mu1_proj_L2_to_L1(
            F.interpolate(mu1, size=feat_L2.shape[-2:], mode='bilinear', align_corners=False)
        )  # (B, 96, 64, 64)
        mu1 = self.update_mu1_L2_to_L1(torch.cat([mu1_up, feat_L2], dim=1))  # (B, 96, 64, 64)
        # μ₂ 链式更新：Level2 → Level1
        mu2_up = self.mu2_proj_L2_to_L1(
            F.interpolate(mu2, size=feat_L2.shape[-2:], mode='bilinear', align_corners=False)
        )  # (B, 96, 64, 64)
        mu2 = self.update_mu2_L2_to_L1(torch.cat([mu2_up, feat_L2], dim=1))  # (B, 96, 64, 64)
        # μ₃ 链式更新：始终保持 (B, 5)，与 feat 的 GAP 融合
        mu3_feat_gap = F.adaptive_avg_pool2d(feat_L2, 1).squeeze(-1).squeeze(-1)  # (B, 96)
        mu3 = self.update_mu3_L2_to_L1(torch.cat([mu3, mu3_feat_gap], dim=1))  # (B, 5)

        # ==============================================================
        # Level1: 最高分辨率 (96ch, 64x64)
        # === prompt1 在 decoder_level2 之后、up2_1 之前注入 ===
        # ==============================================================
        if self.decoder:
            dec1_param, t1_map = self.prompt1(out_dec_level2, mu1, mu2, mu3)
            out_dec_level2 = out_dec_level2 + t1_map
            out_dec_level2 = torch.cat([out_dec_level2, dec1_param], 1)
            out_dec_level2 = self.noise_level1(out_dec_level2)
            out_dec_level2 = self.reduce_noise_level1(out_dec_level2)

        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)

        # μ₁ 注入
        mu1_L1_in = F.interpolate(self.mu1_proj_L1_inj(mu1), size=inp_dec_level1.shape[-2:], mode='bilinear', align_corners=False)
        inp_dec_level1 = inp_dec_level1 + self.eta_fixed * mu1_L1_in

        # decoder 内部：每个 MambaBlock 在 spatial_out 后、ffn 前自动注入 u-update μ₁
        out_dec_level1 = self.decoder_level1(inp_dec_level1, mu1)

        out_dec_level1 = self.refinement(out_dec_level1)
        out_dec_level1 = self.output(out_dec_level1) + inp_img

        return out_dec_level1
