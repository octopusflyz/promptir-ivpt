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

    def forward(self, x):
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
        x = x + self.ffn(self.norm2(x))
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
        # 设计思路：
        #   1. Conv2d(C→8, k=1)：可学习的通道选择 + 压缩——替代原来均等的 mean(dim=1)
        #   2. Conv2d(8→8, k=3, p=1)：空间上下文聚合，3×3 邻域平滑
        #   3. Conv2d(8→4, k=1) + Sigmoid：输出 [0,1] 范围的 4 通道透射率图（满足 heads=4 整除）
        # 通道压缩路径：(B,C,H,W) → (B,8,H,W) → (B,8,H,W) → (B,4,H,W)
        # 空间维度全程不变（H×W），conv k=1 和 k=3（padding=1）均保持尺寸
        self.t_refine = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(8, 8, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(8, 4, kernel_size=1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        """
        参数:
            x: 输入特征 (B, C, H, W)

        返回:
            prompt: torch.Tensor, 生成的prompt
            t_map: torch.Tensor, 透射率图 (B, 1, H, W)
        """
        B, C, H, W = x.shape

        # === 原有功能：channel-wise GAP → prototype matching → prompt weights → P={A,S} ===
        emb = x.mean(dim=(-2,-1))  # (B, C)
        emb = self.prototype_prompt.apply_to_embedding(x, emb, return_similarity=False)
        prompt_weights = F.softmax(self.linear_layer(emb), dim=1)

        # 先加权求和，再上采样
        # 各个componets加权求和生成最终的prompt（小尺度）
        # 使用内部固定的 self.prompt_param
        prompt = prompt_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1) * self.prompt_param.unsqueeze(0).repeat(B,1,1,1,1,1).squeeze(1)
        prompt = torch.sum(prompt, dim=1)
        # 上采样到目标尺寸 原始大小 96*96
        prompt = F.interpolate(prompt, (H, W), mode="bilinear")
        # conv细化
        prompt = self.conv3x3(prompt)

        # === 新增功能：pixel-wise 通道压缩 → t_map（透射率图）===
        # 直接将特征 x 送入 t_refine，由可学习的 Conv2d(C→4) 完成通道压缩
        # 替代原来不可学习的 x.mean(dim=1) 均等压缩
        t_map = self.t_refine(x)  # (B, 4, H, W)，经细化后输出

        return prompt, t_map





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
        self.noise_level3 = TransformerBlock(dim=int(dim*2**2) + 512 + 4, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        self.reduce_noise_level3 = nn.Conv2d(int(dim*2**2)+512+4,int(dim*2**2),kernel_size=1,bias=bias)


        self.decoder_level3 = nn.Sequential(*[MambaBlock(dim=int(dim*2**2), num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[2])])


        self.up3_2 = Upsample(int(dim*2**2)) ## From Level 3 to Level 2
        self.reduce_chan_level2 = nn.Conv2d(int(dim*2**2), int(dim*2**1), kernel_size=1, bias=bias)
        self.noise_level2 = TransformerBlock(dim=int(dim*2**1) + 224 + 4, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        self.reduce_noise_level2 = nn.Conv2d(int(dim*2**1)+224+4,int(dim*2**2),kernel_size=1,bias=bias)
        # （每层独立使用本层 t_map，不再需要跨层 t_refine2）


        self.decoder_level2 = nn.Sequential(*[MambaBlock(dim=int(dim*2**1), num_heads=heads[1], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[1])])
        
        self.up2_1 = Upsample(int(dim*2**1))  ## From Level 2 to Level 1  (NO 1x1 conv to reduce channels)

        self.noise_level1 = TransformerBlock(dim=int(dim*2**1)+64+4, num_heads=heads[2], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type)
        self.reduce_noise_level1 = nn.Conv2d(int(dim*2**1)+64+4,int(dim*2**1),kernel_size=1,bias=bias)


        self.decoder_level1 = nn.Sequential(*[MambaBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_blocks[0])])
        
        self.refinement = nn.Sequential(*[MambaBlock(dim=int(dim*2**1), num_heads=heads[0], ffn_expansion_factor=ffn_expansion_factor, bias=bias, LayerNorm_type=LayerNorm_type) for i in range(num_refinement_blocks)])
                    
        self.output = nn.Conv2d(int(dim*2**1), out_channels, kernel_size=3, stride=1, padding=1, bias=bias)

    def forward(self, inp_img, noise_emb=None):
        """
        参数:
            inp_img: 输入图像
            noise_emb: 可选，噪声嵌入（保留原有接口兼容性）

        返回:
            out_dec_level1: 恢复的图像
        """

        inp_enc_level1 = self.patch_embed(inp_img)

        out_enc_level1 = self.encoder_level1(inp_enc_level1)
        
        inp_enc_level2 = self.down1_2(out_enc_level1)

        out_enc_level2 = self.encoder_level2(inp_enc_level2)

        inp_enc_level3 = self.down2_3(out_enc_level2)

        out_enc_level3 = self.encoder_level3(inp_enc_level3) 

        inp_enc_level4 = self.down3_4(out_enc_level3)        
        latent = self.latent(inp_enc_level4)
        if self.decoder:
            dec3_param, t3_map = self.prompt3(latent)
            # t3_map 上采样到 latent 空间分辨率后拼接（每层独立使用本层 t_map）
            t3_map_up = F.interpolate(t3_map, size=latent.shape[-2:], mode="bilinear", align_corners=False)
            latent = torch.cat([latent, dec3_param, t3_map_up], 1)
            latent = self.noise_level3(latent)
            # 作Conv得到Prompt block的输出
            latent = self.reduce_noise_level3(latent)
                        
        inp_dec_level3 = self.up4_3(latent)

        inp_dec_level3 = torch.cat([inp_dec_level3, out_enc_level3], 1)
        inp_dec_level3 = self.reduce_chan_level3(inp_dec_level3)

        out_dec_level3 = self.decoder_level3(inp_dec_level3)
        if self.decoder:
            dec2_param, t2_map = self.prompt2(out_dec_level3)
            # === AS-update：拼接 t_map（每层独立使用本层 t_map）===
            # t2_map 上采样到 level 2 空间分辨率后拼接
            t2_map_up = F.interpolate(t2_map, size=out_dec_level3.shape[-2:], mode="bilinear", align_corners=False)
            out_dec_level3 = torch.cat([out_dec_level3, dec2_param, t2_map_up], 1)
            out_dec_level3 = self.noise_level2(out_dec_level3)
            out_dec_level3 = self.reduce_noise_level2(out_dec_level3)

        inp_dec_level2 = self.up3_2(out_dec_level3)
        inp_dec_level2 = torch.cat([inp_dec_level2, out_enc_level2], 1)
        inp_dec_level2 = self.reduce_chan_level2(inp_dec_level2)

        out_dec_level2 = self.decoder_level2(inp_dec_level2)
        if self.decoder:
            dec1_param, t1_map = self.prompt1(out_dec_level2)
            # === AS-update：拼接 t_map（每层独立使用本层 t_map）===
            # t1_map 上采样到 level 1 空间分辨率后拼接
            t1_map_up = F.interpolate(t1_map, size=out_dec_level2.shape[-2:], mode="bilinear", align_corners=False)
            out_dec_level2 = torch.cat([out_dec_level2, dec1_param, t1_map_up], 1)
            out_dec_level2 = self.noise_level1(out_dec_level2)
            out_dec_level2 = self.reduce_noise_level1(out_dec_level2)
        
        inp_dec_level1 = self.up2_1(out_dec_level2)
        inp_dec_level1 = torch.cat([inp_dec_level1, out_enc_level1], 1)
        
        out_dec_level1 = self.decoder_level1(inp_dec_level1)

        out_dec_level1 = self.refinement(out_dec_level1)

        out_dec_level1 = self.output(out_dec_level1) + inp_img

        return out_dec_level1
