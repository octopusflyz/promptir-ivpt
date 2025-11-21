"""
文本编码器模块
将restoration相关的文本词编码为特征向量
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleTextEncoder(nn.Module):
    """
    简单的文本编码器
    使用embedding + MLP将文本词编码为特征向量
    """
    def __init__(self, vocab_size=1000, embedding_dim=256, output_dim=512):
        """
        Args:
            vocab_size: 词汇表大小
            embedding_dim: 词嵌入维度
            output_dim: 输出特征维度
        """
        super(SimpleTextEncoder, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.encoder = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.GELU(),
            nn.Linear(embedding_dim * 2, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.GELU(),
            nn.Linear(embedding_dim * 2, output_dim)
        )
    
    def forward(self, token_ids):
        """
        Args:
            token_ids: (B, seq_len) 或 (seq_len,) 词ID序列
        Returns:
            text_features: (B, output_dim) 或 (output_dim,) 文本特征
        """
        if token_ids.dim() == 1:
            token_ids = token_ids.unsqueeze(0)  # (1, seq_len)
        
        # 词嵌入
        embeddings = self.embedding(token_ids)  # (B, seq_len, embedding_dim)
        
        # 平均池化（简单处理，也可以使用其他方式）
        pooled = embeddings.mean(dim=1)  # (B, embedding_dim)
        
        # 编码
        text_features = self.encoder(pooled)  # (B, output_dim)
        
        return text_features


class CLIPTextEncoder(nn.Module):
    """
    使用CLIP的文本编码器（如果可用）
    需要安装 transformers 库
    """
    def __init__(self, model_name="openai/clip-vit-base-patch32", output_dim=512):
        """
        Args:
            model_name: CLIP模型名称
            output_dim: 输出特征维度
        """
        super(CLIPTextEncoder, self).__init__()
        try:
            from transformers import CLIPProcessor, CLIPModel
            self.clip_model = CLIPModel.from_pretrained(model_name)
            self.processor = CLIPProcessor.from_pretrained(model_name)
            self.use_clip = True
            # CLIP的文本特征维度通常是512
            if output_dim != 512:
                self.projection = nn.Linear(512, output_dim)
            else:
                self.projection = nn.Identity()
        except ImportError:
            print("Warning: transformers library not found. Falling back to SimpleTextEncoder.")
            self.use_clip = False
            self.projection = nn.Linear(512, output_dim)
    
    def forward(self, texts):
        """
        Args:
            texts: List[str] 或 str，文本列表或单个文本
        Returns:
            text_features: (B, output_dim) 文本特征
        """
        if not self.use_clip:
            raise RuntimeError("CLIP not available. Please install transformers library.")
        
        if isinstance(texts, str):
            texts = [texts]
        
        # 使用CLIP编码文本
        inputs = self.processor(text=texts, return_tensors="pt", padding=True, truncation=True)
        inputs = {k: v.to(next(self.clip_model.parameters()).device) for k, v in inputs.items()}
        
        with torch.no_grad():
            text_features = self.clip_model.get_text_features(**inputs)  # (B, 512)
        
        # 投影到目标维度
        text_features = self.projection(text_features)  # (B, output_dim)
        
        return text_features


def create_text_encoder(encoder_type="simple", vocab_size=1000, embedding_dim=256, output_dim=512, model_name=None):
    """
    创建文本编码器
    
    Args:
        encoder_type: "simple" 或 "clip"
        vocab_size: 词汇表大小（仅用于simple）
        embedding_dim: 词嵌入维度（仅用于simple）
        output_dim: 输出特征维度
        model_name: CLIP模型名称（仅用于clip）
    
    Returns:
        text_encoder: 文本编码器模块
    """
    if encoder_type == "simple":
        return SimpleTextEncoder(vocab_size=vocab_size, embedding_dim=embedding_dim, output_dim=output_dim)
    elif encoder_type == "clip":
        if model_name is None:
            model_name = "openai/clip-vit-base-patch32"
        return CLIPTextEncoder(model_name=model_name, output_dim=output_dim)
    else:
        raise ValueError(f"Unknown encoder_type: {encoder_type}. Choose 'simple' or 'clip'.")

