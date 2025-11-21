"""
Fine-to-Coarse Hierarchical Prompt Fusion Module for IVPT (Channel Dimension Version)
实现从细粒度到粗粒度的层次化提示融合 - 关注channel维度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def gumbel_softmax(logits, temperature=1.0, hard=False):
    """
    Gumbel-Softmax采样
    """
    gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-8) + 1e-8)
    y = logits + gumbel_noise
    y_soft = F.softmax(y / temperature, dim=-1)
    
    if hard:
        index = y_soft.argmax(dim=-1, keepdim=True)
        y_hard = torch.zeros_like(logits)
        y_hard.scatter_(-1, index, 1.0)
        y_soft = (y_hard - y_soft).detach() + y_soft
    
    return y_soft


class HierarchicalPromptFusionChannel(nn.Module):
    """
    层次化提示融合模块（Channel维度版本）
    按照论文逻辑：
    1. 细粒度prompt数量更多，粗粒度prompt数量更少，但维度相同
    2. 细粒度prompt通过grouping layer（线性层+Gumbel-Softmax）分组
    3. 通过consistency loss（KL散度）约束细粒度同组和粗粒度对应组的channel一致性
    """
    def __init__(self,
                 prompt_dim=512,  # prompt的维度（细粒度和粗粒度相同）
                 num_fine_prompts=10,  # 细粒度prompt数量（更多）
                 num_coarse_prompts=5,  # 粗粒度prompt数量（更少）
                 fine_channel_dim=None,  # 细粒度channel维度（可选，如果为None则动态适配）
                 coarse_channel_dim=None,  # 粗粒度channel维度（可选，如果为None则动态适配）
                 gumbel_temperature=1.0):
        """
        Args:
            prompt_dim: prompt的维度（细粒度和粗粒度相同）
            num_fine_prompts: 细粒度prompt数量
            num_coarse_prompts: 粗粒度prompt数量（分组数量必须等于此值）
            fine_channel_dim: 细粒度channel维度（如果为None，则在forward中动态适配）
            coarse_channel_dim: 粗粒度channel维度（如果为None，则在forward中动态适配）
            gumbel_temperature: Gumbel-Softmax的温度参数
        """
        super(HierarchicalPromptFusionChannel, self).__init__()
        self.prompt_dim = prompt_dim
        self.num_fine_prompts = num_fine_prompts
        self.num_coarse_prompts = num_coarse_prompts
        self.num_groups = num_coarse_prompts
        self.gumbel_temperature = gumbel_temperature
        
        # Grouping layer: 将细粒度prompt分组到粗粒度组
        self.grouping_layer = nn.Linear(prompt_dim, self.num_groups)
        
        # Channel维度投影层：将细粒度的channel maps投影到粗粒度的channel维度
        # 如果提供了channel维度，则初始化；否则在forward中动态创建
        self.fine_channel_dim = fine_channel_dim
        self.coarse_channel_dim = coarse_channel_dim
        self.channel_projection = None
        if fine_channel_dim is not None and coarse_channel_dim is not None:
            # 使用可学习的线性层将细粒度channel维度投影到粗粒度channel维度
            self.channel_projection = nn.Linear(fine_channel_dim, coarse_channel_dim)
        
    def forward(self, fine_prompts, coarse_prompts, fine_channel_maps=None, coarse_channel_maps=None, training=True):
        """
        层次化提示融合（Channel维度版本）
        
        Args:
            fine_prompts: (B, num_fine_prompts, prompt_dim) 细粒度prompt
            coarse_prompts: (B, num_coarse_prompts, prompt_dim) 粗粒度prompt
            fine_channel_maps: (B, num_fine_prompts, C) 细粒度概念channel图（用于consistency loss）
            coarse_channel_maps: (B, num_coarse_prompts, C) 粗粒度概念channel图（用于consistency loss）
            training: 是否处于训练模式
            
        Returns:
            grouped_fine_prompts: (B, num_groups, prompt_dim) 分组后的细粒度prompt
            grouping_weights: (B, num_fine_prompts, num_groups) 分组权重
            consistency_loss: 概念channel一致性损失（KL散度），如果提供了channel_maps
        """
        B = fine_prompts.shape[0]
        
        # Step 1: Grouping layer - 将细粒度prompt分组
        grouping_logits = self.grouping_layer(fine_prompts)  # (B, num_fine_prompts, num_groups)
        
        # Step 2: Gumbel-Softmax - 得到分组分配
        grouping_weights = gumbel_softmax(
            grouping_logits, 
            temperature=self.gumbel_temperature,
            hard=not training
        )  # (B, num_fine_prompts, num_groups)
        
        # Step 3: 根据分组权重聚合细粒度prompt
        grouped_fine_prompts = torch.einsum(
            'bfd,bfg->bgd', 
            fine_prompts, 
            grouping_weights
        )  # (B, num_groups, prompt_dim)
        
        # 归一化
        group_sums = torch.sum(grouping_weights, dim=1, keepdim=True)  # (B, num_groups, 1)
        group_sums = torch.clamp(group_sums, min=1e-8)
        grouped_fine_prompts = grouped_fine_prompts / group_sums
        
        # Step 4: 计算consistency loss（如果提供了channel_maps）
        consistency_loss = None
        if fine_channel_maps is not None and coarse_channel_maps is not None:
            consistency_loss = self.compute_consistency_loss(
                fine_channel_maps, 
                coarse_channel_maps, 
                grouping_weights
            )
        
        return grouped_fine_prompts, grouping_weights, consistency_loss
    
    def compute_consistency_loss(self, fine_channel_maps, coarse_channel_maps, grouping_weights):
        """
        计算概念channel一致性损失（KL散度）
        约束细粒度的同组prompt所关心的channel和粗粒度对应该组prompt关注的channel尽可能相同
        
        Args:
            fine_channel_maps: (B, num_fine_prompts, C_fine) 细粒度概念channel图
            coarse_channel_maps: (B, num_coarse_prompts, C_coarse) 粗粒度概念channel图
            grouping_weights: (B, num_fine_prompts, num_groups) 分组权重
            
        Returns:
            consistency_loss: 标量，KL散度损失
        """
        B, num_fine_prompts, C_fine = fine_channel_maps.shape
        num_coarse_prompts, C_coarse = coarse_channel_maps.shape[1], coarse_channel_maps.shape[2]
        num_groups = grouping_weights.shape[2]
        
        # ========== Step 0: 处理channel维度不匹配问题 ==========
        # 如果细粒度和粗粒度的channel维度不同，需要投影
        if C_fine != C_coarse:
            # 动态创建或使用已有的投影层
            if self.channel_projection is None or \
               (hasattr(self, '_fine_channel_dim') and self._fine_channel_dim != C_fine) or \
               (hasattr(self, '_coarse_channel_dim') and self._coarse_channel_dim != C_coarse):
                # 动态创建投影层
                if self.channel_projection is not None:
                    delattr(self, 'channel_projection')
                self.channel_projection = nn.Linear(C_fine, C_coarse).to(fine_channel_maps.device)
                self._fine_channel_dim = C_fine
                self._coarse_channel_dim = C_coarse
                # 注册为模块参数
                self.add_module('channel_projection', self.channel_projection)
            
            # 将细粒度的channel maps投影到粗粒度的channel维度
            # (B, num_fine_prompts, C_fine) -> (B, num_fine_prompts, C_coarse)
            fine_channel_maps = self.channel_projection(fine_channel_maps)
            # 投影后，fine_channel_maps的channel维度变为C_coarse
            C_fine = C_coarse
            # 由网络学习一个映射矩阵
            # 让模型自己学「哪些细粒度通道应该贡献到同一个粗粒度通道」
            # 最后再在 coarse 维度上 Softmax，形成合法的概率分布，用来做 KL 一致性约束
        
        # ========== Step 1: 对每个组，聚合属于该组的细粒度prompt的channel图 ==========
        # 使用einsum进行加权聚合：
        # 'bfc,bfg->bgc' 表示：
        #   对每个batch b，每个组g，每个channel c：
        #   grouped_fine_channels[b,g,c] = Σ_f (fine_channel_maps[b,f,c] * grouping_weights[b,f,g])
        # 注意：此时fine_channel_maps的channel维度已经是C_coarse（如果进行了投影）
        grouped_fine_channels = torch.einsum(
            'bfc,bfg->bgc',
            fine_channel_maps,
            grouping_weights
        )  # (B, num_groups, C_coarse)
        
        # 归一化：除以每个组的权重和
        group_sums = torch.sum(grouping_weights, dim=1, keepdim=True)  # (B, num_groups, 1)
        group_sums = torch.clamp(group_sums, min=1e-8)
        grouped_fine_channels = grouped_fine_channels / group_sums
        
        # ========== Step 2: 组与粗粒度prompt的对应关系 ==========
        # 强制要求：num_groups == num_coarse_prompts（在初始化时已保证）
        # 第g组对应第g个粗粒度prompt（一一对应）
        # grouped_fine_channels[b, g] <-> coarse_channel_maps[b, g]
        
        # ========== Step 3: 将channel图转换为概率分布并计算KL散度 ==========
        # 归一化为概率分布（每个组在每个channel的概率）
        # 对每个组g，在channel维度上归一化，使得 Σ_c prob[b,g,c] = 1
        grouped_fine_channels_prob = F.softmax(grouped_fine_channels + 1e-8, dim=-1)  # (B, num_groups, C)
        coarse_channel_maps_prob = F.softmax(coarse_channel_maps + 1e-8, dim=-1)  # (B, num_groups, C)
        
        # 计算KL散度：KL(grouped_fine_channels_prob || coarse_channel_maps_prob)
        kl_div = F.kl_div(
            torch.log(grouped_fine_channels_prob + 1e-8),
            coarse_channel_maps_prob,
            reduction='batchmean'
        )
        
        return kl_div

