"""
Text Encoder based Concept Prototype Module for IVPT (Channel Dimension Version)
使用文本编码器初始化概念原型的模块
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from .text_encoder import SimpleTextEncoder, create_text_encoder


class ConceptPrototypeChannelText(nn.Module):
    """
    基于文本编码器的概念原型模块（Channel维度版本）
    使用文本编码器将restoration相关的词编码为概念原型
    """
    def __init__(self, 
                 num_concepts=5, 
                 concept_texts=None,
                 text_encoder_type="simple",
                 feature_dim=512,
                 text_embedding_dim=256,
                 use_dimension_compression=False):
        """
        Args:
            num_concepts: 概念原型的数量（默认5）
            concept_texts: 概念文本列表，如 ["derain", "dehaze", "denoise", "deblur", "restore"]
                         如果为None，使用默认的restoration相关词
            text_encoder_type: 文本编码器类型，"simple" 或 "clip"
            feature_dim: 输入特征的channel维度（C）
            text_embedding_dim: 文本嵌入维度（仅用于simple编码器）
            use_dimension_compression: 保留此参数以保持接口兼容性
        """
        super(ConceptPrototypeChannelText, self).__init__()
        self.num_concepts = num_concepts
        self.feature_dim = feature_dim
        
        # 设置概念文本
        if concept_texts is None:
            # 默认的restoration相关词
            default_texts = ["derain", "dehaze", "denoise", "deblur", "restore"]
            # 如果num_concepts > 5，添加更多相关词
            if num_concepts > 5:
                additional_texts = ["enhance", "sharpen", "clean", "repair", "improve", 
                                   "recover", "refine", "polish", "fix", "correct"]
                default_texts.extend(additional_texts[:num_concepts - 5])
            concept_texts = default_texts[:num_concepts]
        
        self.concept_texts = concept_texts[:num_concepts]
        print(f"Initializing {num_concepts} concept prototypes with texts: {self.concept_texts}")
        
        # 创建文本编码器
        # 输出维度需要匹配空间尺寸，但空间尺寸是动态的，所以先编码到固定维度，然后在forward中投影
        self.text_encoder_type = text_encoder_type
        self.text_embedding_dim = text_embedding_dim
        self.text_encoder = None  # 延迟初始化，在forward中创建
        
        # 文本到空间原型的投影层（在forward中动态创建）
        # 文本特征 -> 空间原型 (H*W)
        self.text_to_spatial_proj = None
        self._spatial_size = None
        
        # 概念原型参数（在forward中动态初始化，初始值来自文本编码）
        self.concept_prototypes = None
        
        # 可学习的channel偏置（对应论文中的空间偏置，但这里是channel维度）
        # 注意：不同层的channel数可能不同，所以我们在forward中动态初始化
        self.channel_bias = None
        self._channel_bias_dim = None
        
        # 创建文本token IDs（用于simple编码器）
        # 简单实现：将每个词映射到一个唯一的token ID
        self._text_token_ids = None
        self._init_text_tokens()
    
    def _init_text_tokens(self):
        """初始化文本token IDs（用于simple编码器）"""
        # 简单的词汇表映射：将每个概念文本映射为一个唯一的token ID
        # 这样每个概念文本对应一个唯一的token
        self._text_token_ids = []
        for idx, text in enumerate(self.concept_texts):
            # 每个概念文本使用其索引作为token ID（简化处理）
            # 或者使用文本的hash值
            token_id = hash(text.lower()) % 1000  # 映射到0-999范围
            self._text_token_ids.append(torch.tensor([token_id], dtype=torch.long))
        
        # 保存词汇表大小（用于初始化embedding）
        self._vocab_size = 1000  # 固定为1000
    
    def _encode_concept_texts(self, device):
        """
        使用文本编码器编码概念文本
        
        Args:
            device: 设备（用于初始化编码器）
        
        Returns:
            text_features: (num_concepts, text_dim) 文本特征
        """
        # 延迟初始化文本编码器
        if self.text_encoder is None:
            self.text_encoder = create_text_encoder(
                encoder_type=self.text_encoder_type,
                vocab_size=self._vocab_size,
                embedding_dim=self.text_embedding_dim,
                output_dim=512,  # 中间维度
                model_name=None
            ).to(device)
        
        # 对于simple编码器，使用token IDs
        if isinstance(self.text_encoder, SimpleTextEncoder):
            # 编码每个概念文本
            text_features_list = []
            for token_ids in self._text_token_ids:
                token_ids = token_ids.to(device)
                text_feat = self.text_encoder(token_ids)  # (text_dim,)
                text_features_list.append(text_feat)
            
            text_features = torch.stack(text_features_list, dim=0)  # (num_concepts, text_dim)
        
        else:
            # 对于CLIP编码器，直接使用文本字符串
            text_features = self.text_encoder(self.concept_texts)  # (num_concepts, text_dim)
        
        return text_features
    
    def forward(self, features):
        """
        计算每个概念原型关注哪些channel维度
        
        Args:
            features: (B, C, H, W) 输入特征
            
        Returns:
            concept_scores: (B, num_concepts) 每个概念的原型匹配分数
            concept_activations_channel: (B, num_concepts, C, H, W) 每个概念在每个channel的激活
            attention_weights_channel: (B, num_concepts, C) 注意力图A（channel维度）
            concept_channel_maps: (B, num_concepts, C) 概念channel图R，每个channel对应唯一一个概念
        """
        B, C, H, W = features.shape
        spatial_size = H * W
        
        # 动态创建文本到空间原型的投影层（如果空间尺寸变化）
        if self.text_to_spatial_proj is None or self._spatial_size != spatial_size:
            # 编码文本特征
            text_features = self._encode_concept_texts(features.device)  # (num_concepts, text_dim)
            
            text_dim = text_features.shape[1]
            
            # 创建投影层：text_dim -> spatial_size
            self.text_to_spatial_proj = nn.Linear(text_dim, spatial_size).to(features.device)
            self._spatial_size = spatial_size
            
            # 将文本特征投影到空间原型（初始值）
            with torch.no_grad():
                concept_prototypes_init = self.text_to_spatial_proj(text_features)  # (num_concepts, spatial_size)
            
            # 注册为参数（可学习，但初始值来自文本编码）
            if self.concept_prototypes is None:
                self.concept_prototypes = nn.Parameter(concept_prototypes_init)
                self.register_parameter('concept_prototypes', self.concept_prototypes)
            else:
                # 如果空间尺寸变化，需要重新初始化
                # 先删除旧的
                if hasattr(self, 'concept_prototypes'):
                    delattr(self, 'concept_prototypes')
                self.concept_prototypes = nn.Parameter(concept_prototypes_init)
                self.register_parameter('concept_prototypes', self.concept_prototypes)
        else:
            # 如果空间尺寸相同，直接使用现有的原型
            # 但需要确保在正确的设备上
            if self.concept_prototypes.device != features.device:
                self.concept_prototypes = self.concept_prototypes.to(features.device)
            if self.text_to_spatial_proj.weight.device != features.device:
                self.text_to_spatial_proj = self.text_to_spatial_proj.to(features.device)
        
        # 动态初始化channel bias（如果channel数变化或首次使用）
        if self.channel_bias is None or self._channel_bias_dim != C:
            if self.channel_bias is not None:
                delattr(self, 'channel_bias')
            self.channel_bias = nn.Parameter(
                torch.zeros(self.num_concepts, C, device=features.device)
            )
            self._channel_bias_dim = C
            self.register_parameter('channel_bias', self.channel_bias)
        
        # 将feature map reshape: (B, C, H, W) -> (B, C, H*W)
        # 每个channel的H*W空间特征
        channel_spatial_features = features.view(B, C, H * W)  # (B, C, H*W)
        
        # 扩展维度以便批量计算相似度
        # concept_prototypes: (num_concepts, H*W)
        # channel_spatial_features: (B, C, H*W)
        prototypes_expanded = self.concept_prototypes.unsqueeze(0).unsqueeze(2)  # (1, num_concepts, 1, H*W)
        channel_features_expanded = channel_spatial_features.unsqueeze(1)  # (B, 1, C, H*W)
        
        # 计算平方欧氏距离: ||eij - qk||²
        squared_distances = torch.sum(
            (channel_features_expanded - prototypes_expanded) ** 2, 
            dim=-1
        )  # (B, num_concepts, C)
        
        # 计算负平方欧氏距离: -||eij - qk||²
        negative_squared_distances = -squared_distances  # (B, num_concepts, C)
        
        # 计算注意力图 A ∈ [0,1]^{m×c} (论文公式7，但这里是channel维度)
        # ak,c = exp(-||ec - qk||²) / Σ_l exp(-||ec - ql||²) + bk,c
        # 先计算分子：exp(-||ec - qk||²)
        exp_negative_dist = torch.exp(negative_squared_distances)  # (B, num_concepts, C)
        
        # 计算分母：Σ_l exp(-||ec - ql||²) - 对概念维度求和
        sum_exp = torch.sum(exp_negative_dist, dim=1, keepdim=True)  # (B, 1, C)
        
        # 先计算Softmax: exp(-||ec - qk||²) / Σ_l exp(-||ec - ql||²)
        attention_weights_channel = exp_negative_dist / (sum_exp + 1e-8)  # (B, num_concepts, C)
        
        # 然后加上channel偏置: + bk,c
        attention_weights_channel = attention_weights_channel + self.channel_bias.unsqueeze(0)  # (B, num_concepts, C)
        
        # 归一化（确保注意力权重在合理范围内）
        attention_weights_channel = F.softmax(attention_weights_channel, dim=1)  # (B, num_concepts, C)
        
        # 计算概念分数（全局激活分数）
        concept_scores = torch.mean(attention_weights_channel, dim=-1)  # (B, num_concepts)
        
        # 生成概念channel图 R ∈ [0,1]^{m×c}
        # rn,c = an,c if n = argmax_k ak,c, else 0
        max_indices = torch.argmax(attention_weights_channel, dim=1)  # (B, C)
        concept_channel_maps = torch.zeros_like(attention_weights_channel)  # (B, num_concepts, C)
        for k in range(self.num_concepts):
            mask = (max_indices == k)  # (B, C)
            concept_channel_maps[:, k] = attention_weights_channel[:, k] * mask.float()
        
        # 计算每个概念在每个channel的激活（用于可视化）
        # 扩展attention_weights到空间维度
        attention_weights_spatial = attention_weights_channel.unsqueeze(-1).unsqueeze(-1)  # (B, num_concepts, C, 1, 1)
        features_expanded = features.unsqueeze(1)  # (B, 1, C, H, W)
        concept_activations_channel = attention_weights_spatial * features_expanded  # (B, num_concepts, C, H, W)
        
        return concept_scores, concept_activations_channel, attention_weights_channel, concept_channel_maps


class ConceptBasedPromptLearningChannelText(nn.Module):
    """
    基于文本编码器的概念提示学习模块（Channel维度版本）
    使用文本编码器初始化的概念原型生成prompt
    """
    def __init__(self, 
                 num_concepts=5,
                 concept_texts=None,
                 text_encoder_type="simple",
                 feature_dim=512,
                 text_embedding_dim=256):
        """
        Args:
            num_concepts: 概念数量（默认5）
            concept_texts: 概念文本列表
            text_encoder_type: 文本编码器类型
            feature_dim: 输入特征的channel维度
            text_embedding_dim: 文本嵌入维度
        """
        super(ConceptBasedPromptLearningChannelText, self).__init__()
        self.num_concepts = num_concepts
        
        # 使用文本编码器的概念原型模块
        self.concept_prototype = ConceptPrototypeChannelText(
            num_concepts=num_concepts,
            concept_texts=concept_texts,
            text_encoder_type=text_encoder_type,
            feature_dim=feature_dim,
            text_embedding_dim=text_embedding_dim,
            use_dimension_compression=False
        )
    
    def forward(self, features):
        """
        基于概念channel图生成prompt
        
        Args:
            features: (B, C, H, W) 输入特征
            
        Returns:
            prompts: (B, num_concepts, H, W) 生成的prompt
            concept_scores: (B, num_concepts) 概念分数
            concept_channel_maps: (B, num_concepts, C) 概念channel图
        """
        # 获取概念channel图
        concept_scores, concept_activations_channel, attention_weights_channel, concept_channel_maps = \
            self.concept_prototype(features)
        
        B, C, H, W = features.shape
        
        # 按照论文逻辑：在每个概念对应channel对原始feature map取均值
        # 对于每个概念k，使用concept_channel_maps[:, k, :]作为mask，对对应channel取均值
        concept_prompts = []
        
        for k in range(self.num_concepts):
            # 获取第k个概念的channel图
            channel_map_k = concept_channel_maps[:, k, :]  # (B, C)
            
            # 扩展维度以便与feature map相乘
            channel_map_k_expanded = channel_map_k.unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
            
            # 使用channel图对原始feature map进行加权
            masked_features = features * channel_map_k_expanded  # (B, C, H, W)
            
            # 计算每个概念对应channel的总权重（用于归一化）
            channel_sum = torch.sum(channel_map_k, dim=1, keepdim=True)  # (B, 1)
            channel_sum = torch.clamp(channel_sum, min=1e-8)  # 避免除以0
            
            # 对加权后的feature map在channel维度上求和，然后除以channel权重
            masked_sum = torch.sum(masked_features, dim=1)  # (B, H, W)
            concept_prompt_k = masked_sum / channel_sum.view(B, 1, 1)  # (B, H, W)
            
            concept_prompts.append(concept_prompt_k)
        
        # 堆叠所有概念的prompt
        prompts = torch.stack(concept_prompts, dim=1)  # (B, num_concepts, H, W)
        
        return prompts, concept_scores, concept_channel_maps

