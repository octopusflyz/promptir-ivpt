"""
基于原型的 Prompt 生成模块

该模块通过计算 feature map 与 prototypes 之间的相似度，生成 channel 维度的权重向量，
用于增强特征表示。

逻辑：
1. 输入 feature map: (B, C, H, W)
2. prototypes: (B, num_prototypes, H*W) - 每个 prototype 是一个空间特征向量
3. 将 feature map reshape 为 (B, C, H*W)
4. 对每个 channel，计算该 channel 的空间特征 (B, H*W) 与所有 prototypes (B, num_prototypes, H*W) 的相似度
5. 得到 (B, num_prototypes, C) 的权重分布
6. 对 prototypes 维度取均值，得到 (B, C) 的向量
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_similarity_batch(feature_map_flat, prototypes_batch):
    """
    批量计算 feature map 的所有 channels 与所有 prototypes 的相似度
    
    参数:
        feature_map_flat: torch.Tensor, 形状为 (B, C, H*W)，reshape 后的 feature map
        prototypes_batch: torch.Tensor, 形状为 (B, num_prototypes, H*W)，prototypes 空间特征
    
    返回:
        similarity_weights: torch.Tensor, 形状为 (B, num_prototypes, C)，相似度权重矩阵
    """
    B, C, spatial_size = feature_map_flat.shape
    B_proto, num_prototypes, spatial_size_proto = prototypes_batch.shape
    
    assert B == B_proto, f"Batch size mismatch: feature_map {B} vs prototypes {B_proto}"
    assert spatial_size == spatial_size_proto, f"Spatial size mismatch: feature_map {spatial_size} vs prototypes {spatial_size_proto}"
    
    # 扩展维度以便广播计算:
    # feature_map_flat: (B, C, H*W) -> (B, 1, C, H*W)
    # prototypes_batch: (B, num_prototypes, H*W) -> (B, num_prototypes, 1, H*W)
    feature_expanded = feature_map_flat.unsqueeze(1)  # (B, 1, C, H*W)
    prototypes_expanded = prototypes_batch.unsqueeze(2)  # (B, num_prototypes, 1, H*W)
    
    # 方法1: 点积相似度（计算两个向量的点积）
    # 计算: (B, num_prototypes, C, H*W) -> sum over H*W -> (B, num_prototypes, C)
    similarity_weights = (feature_expanded * prototypes_expanded).sum(dim=3)  # (B, num_prototypes, C)
    
    # 如果需要使用余弦相似度，可以取消下面的注释：
    # feature_norm = torch.norm(feature_map_flat, dim=2, keepdim=True)  # (B, C, 1)
    # prototypes_norm = torch.norm(prototypes_batch, dim=2, keepdim=True)  # (B, num_prototypes, 1)
    # feature_norm_expanded = feature_norm.unsqueeze(1)  # (B, 1, C, 1)
    # prototypes_norm_expanded = prototypes_norm.unsqueeze(2)  # (B, num_prototypes, 1, 1)
    # similarity_weights = (feature_expanded * prototypes_expanded).sum(dim=3) / (feature_norm_expanded * prototypes_norm_expanded + 1e-8).squeeze(3)
    
    # 如果需要使用欧氏距离的负值作为相似度，可以取消下面的注释：
    # distance = torch.norm(feature_expanded - prototypes_expanded, dim=3)  # (B, num_prototypes, C)
    # similarity_weights = -distance  # 距离越小，相似度越高
    
    return similarity_weights


def compute_similarity(prototype_spatial, feature_channel_spatial):
    """
    计算单个 prototype 的空间特征与 feature map 某个 channel 的空间特征的相似度
    
    参数:
        prototype_spatial: torch.Tensor, 形状为 (B, H*W)，某个 prototype 的空间特征
        feature_channel_spatial: torch.Tensor, 形状为 (B, H*W)，feature map 某个 channel 的空间特征
    
    返回:
        similarity: torch.Tensor, 形状为 (B,)，表示每个 batch 的相似度分数
    """
    # 方法1: 点积相似度（计算两个向量的点积）
    # prototype_spatial: (B, H*W)
    # feature_channel_spatial: (B, H*W)
    similarity = (prototype_spatial * feature_channel_spatial).sum(dim=1)  # (B,)
    
    # 如果需要使用余弦相似度，可以取消下面的注释：
    # prototype_norm = torch.norm(prototype_spatial, dim=1, keepdim=True)  # (B, 1)
    # feature_norm = torch.norm(feature_channel_spatial, dim=1, keepdim=True)  # (B, 1)
    # similarity = (prototype_spatial * feature_channel_spatial).sum(dim=1) / (prototype_norm * feature_norm + 1e-8).squeeze(1)
    
    # 如果需要使用欧氏距离的负值作为相似度，可以取消下面的注释：
    # distance = torch.norm(prototype_spatial - feature_channel_spatial, dim=1)  # (B,)
    # similarity = -distance  # 距离越小，相似度越高
    
    return similarity


class PrototypeBasedPrompt(nn.Module):
    """
    基于原型的 Prompt 生成模块
    
    该模块通过计算 feature map 与多个 prototypes 之间的相似度，
    生成 channel 维度的权重向量，用于增强特征表示。
    
    逻辑：
    - prototypes 形状: (B, num_prototypes, H*W)
    - feature map reshape: (B, C, H, W) -> (B, C, H*W)
    - 对每个 channel，计算与所有 prototypes 的相似度
    - 得到 (B, num_prototypes, C) 的权重分布
    - 对 prototypes 维度取均值，得到 (B, C) 的向量
    """
    
    def __init__(self, num_prototypes=5, spatial_size=None, similarity_weight=0.001):
        """
        参数:
            num_prototypes: int, prototypes 的数量
            spatial_size: int, 空间尺寸 H*W（如果为 None，则在第一次 forward 时自动推断）
            similarity_weight: float, 生成的权重向量与原始 embedding 相加时的权重（默认 0.001）
        """
        super(PrototypeBasedPrompt, self).__init__()
        
        self.num_prototypes = num_prototypes
        self.spatial_size = spatial_size
        self.similarity_weight = similarity_weight
        
        # 定义 prototypes 参数，形状为 (1, num_prototypes, spatial_size)
        # 如果 spatial_size 为 None，则在第一次 forward 时初始化
        # 使用 (1, ...) 而不是 (num_prototypes, ...) 以便在 forward 时广播到 batch 维度
        if spatial_size is not None:
            self.prototypes = nn.Parameter(torch.randn(1, num_prototypes, spatial_size))
        else:
            self.prototypes = None
    
    def forward(self, feature_map):
        """
        前向传播
        
        参数:
            feature_map: torch.Tensor, 形状为 (B, C, H, W)，输入的 feature map
        
        返回:
            channel_weights: torch.Tensor, 形状为 (B, C)，channel 维度的权重向量
        """
        B, C, H, W = feature_map.shape
        spatial_size = H * W
        
        # 如果 prototypes 未初始化，则根据 feature map 的空间尺寸初始化
        if self.prototypes is None:
            # 创建并注册参数，形状为 (1, num_prototypes, spatial_size)
            self.prototypes = nn.Parameter(torch.randn(1, self.num_prototypes, spatial_size, device=feature_map.device))
            # 注册参数到模块中，以便在训练时能够被优化器追踪
            self.register_parameter('prototypes', self.prototypes)
            self.spatial_size = spatial_size
        else:
            # 确保 prototypes 的空间尺寸与 feature map 匹配
            assert self.prototypes.shape[2] == spatial_size, \
                f"Prototypes spatial size ({self.prototypes.shape[2]}) must match feature map spatial size ({spatial_size})"
        
        # 将 feature map reshape 为 (B, C, H*W)
        feature_map_flat = feature_map.view(B, C, spatial_size)  # (B, C, H*W)
        
        # 将 prototypes 广播到 batch 维度: (1, num_prototypes, H*W) -> (B, num_prototypes, H*W)
        prototypes_batch = self.prototypes.expand(B, -1, -1)  # (B, num_prototypes, H*W)
        
        # 使用相似度计算函数计算权重: (B, num_prototypes, C)
        # 这个函数可以单独修改，便于后续调整相似度计算方式
        similarity_weights = compute_similarity_batch(feature_map_flat, prototypes_batch)
        
        # 对 prototypes 维度取均值，得到 B x C 的向量
        # 注意：这里不对每个 prototype 进行归一化，因为确实可能某个 prototype 比另一些更相似
        channel_weights = similarity_weights.mean(dim=1)  # (B, C)
        
        return channel_weights
    
    def apply_to_embedding(self, feature_map, embedding):
        """
        将生成的权重向量应用到 embedding 上
        
        参数:
            feature_map: torch.Tensor, 形状为 (B, C, H, W)，输入的 feature map
            embedding: torch.Tensor, 形状为 (B, C)，原始的 embedding 向量
        
        返回:
            enhanced_embedding: torch.Tensor, 形状为 (B, C)，增强后的 embedding
        """
        # 生成 channel 权重向量
        channel_weights = self.forward(feature_map)
        
        # 以指定权重与原始 embedding 相加
        enhanced_embedding = embedding + self.similarity_weight * channel_weights
        
        return enhanced_embedding
    
    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
        """
        自定义加载逻辑，处理 prototypes 参数的加载
        
        当从 checkpoint 加载时，如果 checkpoint 中包含 prototypes 参数但当前模型中没有
        （因为 spatial_size=None 时 prototypes 在 __init__ 中为 None），
        则先创建该参数，然后再加载。
        
        参数:
            state_dict: dict, 要加载的状态字典
            prefix: str, 当前模块的前缀
            local_metadata: dict, 本地元数据
            strict: bool, 是否严格匹配
            missing_keys: list, 缺失的键列表
            unexpected_keys: list, 意外的键列表
            error_msgs: list, 错误消息列表
        """
        key = prefix + 'prototypes'
        
        # 如果 checkpoint 中有 prototypes 参数
        if key in state_dict:
            # 如果当前模型中没有 prototypes 参数（因为 spatial_size=None）
            if self.prototypes is None:
                # 从 state_dict 中获取形状信息
                prototypes_tensor = state_dict[key]
                prototypes_shape = prototypes_tensor.shape
                
                # 创建并注册参数
                self.prototypes = nn.Parameter(torch.empty(prototypes_shape))
                self.register_parameter('prototypes', self.prototypes)
                self.spatial_size = prototypes_shape[2]
        
        # 调用父类方法继续加载（这会实际加载参数值）
        super(PrototypeBasedPrompt, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )


# 使用示例：
# 在 model.py 的 PromptGenBlock.forward 方法中，第 230 行附近：
# 
# from .prototype_based_prompt import PrototypeBasedPrompt
# 
# # 在 __init__ 中初始化（假设在 PromptGenBlock 中）：
# # 注意：spatial_size 会在第一次 forward 时自动推断，也可以手动指定
# self.prototype_prompt = PrototypeBasedPrompt(
#     num_prototypes=5, 
#     spatial_size=None,  # 会自动从 feature map 推断 H*W
#     similarity_weight=0.001
# )
# 
# # 在 forward 方法中使用：
# emb = x.mean(dim=(-2,-1))  # 原始 embedding (B, C)
# # 使用 prototype-based prompt 增强 embedding
# emb = self.prototype_prompt.apply_to_embedding(x, emb)


