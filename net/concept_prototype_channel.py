"""
Concept Prototype Module for IVPT (Channel Dimension Version)
实现基于概念原型的提示学习核心模块 - 关注channel维度而不是空间维度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ConceptPrototypeChannel(nn.Module):
    """
    概念原型模块（Channel维度版本）
    学习可解释的概念原型，每个原型关注哪些channel维度
    """
    def __init__(self, 
                 num_concepts=10, 
                 concept_dim=256,
                 feature_dim=512,
                 use_dimension_compression=False):
        """
        Args:
            num_concepts: 概念原型的数量
            concept_dim: 保留此参数以保持接口兼容性，但不再使用（概念原型维度是H*W）
            feature_dim: 输入特征的channel维度（C）
            use_dimension_compression: 保留此参数以保持接口兼容性，但不再使用
        """
        super(ConceptPrototypeChannel, self).__init__()
        self.num_concepts = num_concepts
        self.feature_dim = feature_dim
        
        if not use_dimension_compression:
            self.concept_dim = feature_dim
            self.concept_projection = None
        else:
            self.concept_dim = concept_dim
            self.concept_projection = nn.Sequential(
                nn.Linear(feature_dim, concept_dim * 2),
                nn.LayerNorm(concept_dim * 2),
                nn.GELU(),
                nn.Linear(concept_dim * 2, concept_dim)
            )
        
        # 可学习的概念原型参数 qk ∈ Q
        # 概念原型的维度是 H*W（空间维度），而不是channel维度
        # 注意：不同层的空间尺寸可能不同，所以我们在forward中动态初始化
        # 为了支持不同尺寸，我们使用一个参考尺寸，并通过插值适应实际尺寸
        self.concept_prototypes = None
        self._prototype_spatial_size = None
        self._reference_spatial_size = None  # 用于存储checkpoint中的参考尺寸
        self._checkpoint_prototypes = None  # 临时存储从checkpoint加载的尺寸不匹配的原型
        self._checkpoint_spatial_size = None  # checkpoint中原型的尺寸
        
        # 可学习的channel偏置（对应论文中的空间偏置，但这里是channel维度）
        # 注意：不同层的channel数可能不同，所以我们在forward中动态初始化
        self.channel_bias = None
        self._channel_bias_dim = None
        
    def forward(self, features):
        """
        计算每个概念原型关注哪些channel维度
        
        实现逻辑：
        1. 概念原型的维度是 H*W（空间维度），每个原型是一个空间模式
        2. 对每个channel，将其H*W的空间特征与每个概念原型的H*W模式计算相似度
        3. 得到每个概念对每个channel的注意力权重
        
        Args:
            features: (B, C, H, W) 输入特征
            
        Returns:
            concept_scores: (B, num_concepts) 每个概念的原型匹配分数
            concept_activations_channel: (B, num_concepts, C, H, W) 每个概念在每个channel的激活
            attention_weights_channel: (B, num_concepts, C) 注意力图A（channel维度）
                表示每个概念原型对每个channel的注意力权重
            concept_channel_maps: (B, num_concepts, C) 概念channel图R，每个channel对应唯一一个概念
        """
        B, C, H, W = features.shape
        spatial_size = H * W
        
        # 动态初始化概念原型（如果空间尺寸变化或首次使用）
        # 概念原型的维度是 H*W（空间维度），每个原型是一个空间模式
        if self.concept_prototypes is None or self._prototype_spatial_size != spatial_size:
            # 如果有从checkpoint加载的尺寸不匹配的原型，使用它来初始化
            if self._checkpoint_prototypes is not None and self.concept_prototypes is None:
                # 从checkpoint的原型插值到当前尺寸
                checkpoint_spatial = self._checkpoint_spatial_size
                checkpoint_size = int(checkpoint_spatial ** 0.5)
                if checkpoint_size * checkpoint_size != checkpoint_spatial:
                    checkpoint_H = checkpoint_size
                    checkpoint_W = (checkpoint_spatial + checkpoint_size - 1) // checkpoint_size
                else:
                    checkpoint_H = checkpoint_W = checkpoint_size
                
                new_size = int(spatial_size ** 0.5)
                if new_size * new_size != spatial_size:
                    new_H = new_size
                    new_W = (spatial_size + new_size - 1) // new_size
                else:
                    new_H = new_W = new_size
                
                # Reshape并插值
                checkpoint_prototypes_2d = self._checkpoint_prototypes.view(self.num_concepts, checkpoint_H, checkpoint_W)
                checkpoint_prototypes_4d = checkpoint_prototypes_2d.unsqueeze(1)  # (num_concepts, 1, H_ckpt, W_ckpt)
                new_prototypes_4d = F.interpolate(
                    checkpoint_prototypes_4d,
                    size=(new_H, new_W),
                    mode='bilinear',
                    align_corners=False
                )
                new_prototypes = new_prototypes_4d.squeeze(1).view(self.num_concepts, spatial_size)
                self.concept_prototypes = nn.Parameter(new_prototypes.to(features.device))
                self._reference_spatial_size = checkpoint_spatial
                # 清除临时存储
                self._checkpoint_prototypes = None
                self._checkpoint_spatial_size = None
            # 如果已有原型但尺寸不同，尝试通过插值适应新尺寸
            elif self.concept_prototypes is not None and self._prototype_spatial_size != spatial_size:
                # 计算参考尺寸（如果还没有，使用当前尺寸）
                if self._reference_spatial_size is None:
                    self._reference_spatial_size = self._prototype_spatial_size
                
                # 将原型从旧尺寸插值到新尺寸
                # 原型形状: (num_concepts, spatial_size) -> reshape to (num_concepts, H_old, W_old)
                # 需要知道旧的H和W，这里我们假设是正方形或通过sqrt估算
                old_spatial = self._prototype_spatial_size
                old_size = int(old_spatial ** 0.5)
                if old_size * old_size != old_spatial:
                    # 如果不是完全平方数，尝试找到最接近的H和W
                    old_size = int(old_spatial ** 0.5)
                    # 使用最接近的尺寸
                    old_H = old_size
                    old_W = (old_spatial + old_size - 1) // old_size
                else:
                    old_H = old_W = old_size
                
                new_size = int(spatial_size ** 0.5)
                if new_size * new_size != spatial_size:
                    new_size = int(spatial_size ** 0.5)
                    new_H = new_size
                    new_W = (spatial_size + new_size - 1) // new_size
                else:
                    new_H = new_W = new_size
                
                # Reshape并插值
                old_prototypes = self.concept_prototypes.data.view(self.num_concepts, old_H, old_W)
                # 使用双线性插值
                old_prototypes_4d = old_prototypes.unsqueeze(1)  # (num_concepts, 1, H_old, W_old)
                new_prototypes_4d = F.interpolate(
                    old_prototypes_4d, 
                    size=(new_H, new_W), 
                    mode='bilinear', 
                    align_corners=False
                )
                new_prototypes = new_prototypes_4d.squeeze(1)  # (num_concepts, H_new, W_new)
                new_prototypes = new_prototypes.view(self.num_concepts, spatial_size)
                
                # 删除旧参数并创建新参数
                delattr(self, 'concept_prototypes')
                self.concept_prototypes = nn.Parameter(new_prototypes.to(features.device))
            else:
                # 首次初始化：随机初始化
                self.concept_prototypes = nn.Parameter(
                    torch.randn(self.num_concepts, spatial_size, device=features.device)
                )
                if self._reference_spatial_size is None:
                    self._reference_spatial_size = spatial_size
            
            self._prototype_spatial_size = spatial_size
            # 将参数注册到模块
            self.register_parameter('concept_prototypes', self.concept_prototypes)
        
        # 动态初始化channel bias（如果channel数变化或首次使用）
        if self.channel_bias is None or self._channel_bias_dim != C:
            if self.channel_bias is not None:
                delattr(self, 'channel_bias')
            # 初始随机化的bias，用于计算负平方欧氏距离加上一个常数偏置
            self.channel_bias = nn.Parameter(
                torch.zeros(self.num_concepts, C, device=features.device)
            )
            self._channel_bias_dim = C
            self.register_parameter('channel_bias', self.channel_bias)
        
        # 将feature map reshape: (B, C, H, W) -> (B, C, H*W)
        # 每个channel的H*W空间特征
        channel_spatial_features = features.view(B, C, spatial_size)  # (B, C, H*W)
        
        # 扩展原型以匹配batch size（对应论文中的qk）
        prototypes = self.concept_prototypes.unsqueeze(0).expand(B, -1, -1)  # (B, num_concepts, H*W)
        
        # 计算每个channel的H*W特征与每个概念原型的H*W模式的相似度
        # 扩展维度以便批量计算
        prototypes_expanded = prototypes.unsqueeze(2)  # (B, num_concepts, 1, H*W)
        channel_features_expanded = channel_spatial_features.unsqueeze(1)  # (B, 1, C, H*W)
        
        # 计算平方欧氏距离: ||channel_c_spatial - qk||²
        # 对每个channel的H*W特征与每个概念原型的H*W模式计算距离
        squared_distances = torch.sum(
            (channel_features_expanded - prototypes_expanded) ** 2, 
            dim=-1
        )  # (B, num_concepts, C)
        
        # 计算负平方欧氏距离: -||channel_c_spatial - qk||²
        # 其中 channel_c_spatial 是第c个channel的H*W空间特征，qk是第k个概念原型的H*W模式
        negative_squared_distances = -squared_distances  # (B, num_concepts, C)
        
        # 准备channel偏置
        channel_bias_expanded = self.channel_bias.unsqueeze(0).expand(B, -1, -1)  # (B, num_concepts, C)
        
        # 计算注意力图 A ∈ [0,1]^{m×c} (论文公式7，但这里是channel维度)
        # ak,c = exp(-||channel_c_spatial - qk||²) / Σ_l exp(-||channel_c_spatial - ql||²) + bk,c
        # 表示第k个概念原型对第c个channel的注意力权重
        exp_negative_dist = torch.exp(negative_squared_distances)  # (B, num_concepts, C)
        
        # 计算分母：Σ_l exp(-||channel_c - ql||²) - 对概念维度求和
        sum_exp = torch.sum(exp_negative_dist, dim=1, keepdim=True)  # (B, 1, C)
        
        # 先计算Softmax: exp(-||channel_c - qk||²) / Σ_l exp(-||channel_c - ql||²)
        attention_weights_channel = exp_negative_dist / (sum_exp + 1e-8)  # (B, num_concepts, C)
        
        # 然后加上channel偏置: + bk,c
        attention_weights_channel = attention_weights_channel + channel_bias_expanded  # (B, num_concepts, C)
        
        # 构建channel激活：每个概念在每个channel的激活
        # attention_weights_channel: (B, num_concepts, C)
        # features: (B, C, H, W)
        # 得到 (B, num_concepts, C, H, W)
        attention_weights_expanded = attention_weights_channel.unsqueeze(-1).unsqueeze(-1)  # (B, num_concepts, C, 1, 1)
        features_expanded = features.unsqueeze(1)  # (B, 1, C, H, W)
        concept_activations_channel = attention_weights_expanded * features_expanded  # (B, num_concepts, C, H, W)
        
        # 生成概念channel图 R ∈ [0,1]^{m×c} (论文中的概念区域图，但这里是channel维度)
        # rn,c = an,c if n = argmax_k ak,c, else 0
        # 找到每个channel的最大注意力概念
        max_indices = torch.argmax(attention_weights_channel, dim=1)  # (B, C) - 每个channel对应的概念索引
        concept_channel_maps = torch.zeros_like(attention_weights_channel)  # (B, num_concepts, C)
        for k in range(self.num_concepts):
            mask = (max_indices == k)  # (B, C)
            concept_channel_maps[:, k] = attention_weights_channel[:, k] * mask.float()
        
        # 计算每个原型的全局激活分数（通过channel维度平均）
        concept_scores = torch.mean(attention_weights_channel, dim=-1)  # (B, num_concepts)
        
        return concept_scores, concept_activations_channel, attention_weights_channel, concept_channel_maps


class ConceptBasedPromptLearningChannel(nn.Module):
    """
    基于概念原型的提示学习模块（Channel维度版本）
    根据论文逻辑：使用概念channel图R，对同一概念的所有channel取均值，得到H*W的prompt
    """
    def __init__(self,
                 num_concepts=10,
                 feature_dim=512,
                 use_dimension_compression=False):
        """
        Args:
            num_concepts: 概念原型的数量
            feature_dim: 输入特征的channel维度（C）
            use_dimension_compression: 是否压缩概念原型维度（传递给ConceptPrototype）
        """
        super(ConceptBasedPromptLearningChannel, self).__init__()
        self.num_concepts = num_concepts
        self.feature_dim = feature_dim
        
        # 概念原型模块
        self.concept_prototype = ConceptPrototypeChannel(
            num_concepts=num_concepts,
            concept_dim=256,  # 这个参数在use_dimension_compression=False时会被忽略
            feature_dim=feature_dim,
            use_dimension_compression=use_dimension_compression
        )
        
    def forward(self, features):
        """
        根据论文逻辑：使用概念channel图R，对同一概念的所有channel取均值，得到H*W的prompt
        
        Args:
            features: (B, C, H, W) 原始feature map
            
        Returns:
            prompts: (B, num_concepts, H, W) 生成的提示，每个概念对应一个H*W的prompt
            concept_scores: (B, num_concepts) 概念激活分数
            concept_channel_maps: (B, num_concepts, C) 概念channel图
        """
        B, C, H, W = features.shape
        
        # 获取概念channel图R
        prototype_outputs = self.concept_prototype(features)
        
        # 处理返回值：应该返回4个值
        if len(prototype_outputs) == 4:
            concept_scores, concept_activations_channel, attention_weights_channel, concept_channel_maps = prototype_outputs
        else:
            raise ValueError("ConceptPrototypeChannel should return 4 values")
        
        # concept_channel_maps: (B, num_concepts, C) - 概念channel图R
        # 对于每个概念k，R[:, k, :] 中值为1的位置表示该概念对应的channel
        
        # 按照论文逻辑：对同一概念的所有channel取均值，得到H*W的prompt
        # 对于每个概念k，在原始feature map上，使用R[:, k, :]作为mask，对对应channel取均值
        # 
        # 注意：concept_channel_maps的值是注意力权重（如果channel属于该概念）或0（如果不属于）
        # 所以这里计算的是加权平均，权重是注意力权重
        # 如果需要简单平均（每个channel权重相等），应该使用binary mask
        concept_prompts = []
        
        for k in range(self.num_concepts):
            # 获取第k个概念的channel图
            channel_map_k = concept_channel_maps[:, k, :]  # (B, C)
            # channel_map_k的值：如果channel c属于概念k，则为attention_weights_channel[:, k, c]（注意力权重）
            #                    如果不属于，则为0
            
            # 扩展维度以便与feature map相乘
            channel_map_k_expanded = channel_map_k.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
            
            # 使用channel图对原始feature map进行加权
            masked_features = features * channel_map_k_expanded  # (B, C, H, W)
            
            # 计算每个概念对应channel的总权重（用于归一化）
            # channel_sum是所有属于概念k的channel的注意力权重之和
            channel_sum = torch.sum(channel_map_k, dim=1, keepdim=True)  # (B, 1)
            channel_sum = torch.clamp(channel_sum, min=1e-8)  # 避免除以0
            
            # 对加权后的feature map在channel维度上求和，然后除以channel权重
            # masked_sum是所有属于概念k的channel的加权和（权重是注意力权重）
            masked_sum = torch.sum(masked_features, dim=1)  # (B, H, W)
            # concept_prompt_k是加权平均，不是简单平均
            concept_prompt_k = masked_sum / channel_sum.view(B, 1, 1)  # (B, H, W)
            
            concept_prompts.append(concept_prompt_k)
        
        # 堆叠所有概念的prompt
        prompts = torch.stack(concept_prompts, dim=1)  # (B, num_concepts, H, W)
        
        return prompts, concept_scores, concept_channel_maps

