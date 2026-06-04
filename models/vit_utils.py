import timm
import torch
from torch import nn

class DropPath(nn.Module):
    def __init__(self, drop_prob=None):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if not self.training or self.drop_prob == 0.:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = torch.rand(shape, dtype=x.dtype, device=x.device) < keep_prob
        output = x.div(keep_prob) * mask

        return output


def load_pretrained(
        model: nn.Module,
        pretrained_model: str = "vit_base_patch16_224.augreg_in21k",
        num_classes: int = 101,
        num_frames: int = 8,
        variant: str = "III",
        cross_modal_attn: str = "merged",
):
    """加载预训练的ViT-B/16权重到MMViT

           权重映射策略:
           1. Patch Embedding:
              - patch_embed_I: 直接复制3通道权重
              - patch_embed_R: 直接复制3通道权重（残差也是RGB图像）
              - patch_embed_M: 复制前2通道权重（运动向量只有x,y两个方向）
           2. Position Embedding:
              - CLS token: 直接复制
              - Patch tokens: 复制第一个时间步的权重，然后在整个时间维度上重复
           3. Transformer Blocks:
              - 每个MMViTBlock中的norms[0], mlp, norms[-1]对应ViT的norm1, mlp, norm2
              - 注意力层使用预训练的qkv权重初始化
           4. Final LayerNorm: 直接复制

           Args:
               model: 原始模型
               pretrained_model: timm模型名称，默认使用ImageNet-21K预训练的ViT-B/16
               num_classes: 最终分类类别数
               num_frames: 时间维度
               variant: 原始模型 transformer block 类别
               cross_modal_attn: 交叉模态注意力类型

           """
    pretrained_vit = timm.create_model(pretrained_model, pretrained=True, num_classes=num_classes)
    state_dict = pretrained_vit.state_dict()
    new_state_dict = state_dict.copy()
    for key in state_dict.keys():
        # 迁移 patch_embed
        if "patch_embed" in key and "weight" in key:
            new_state_dict["patch_embed_I.weight"] = state_dict[key]
            new_state_dict["patch_embed_R.weight"] = state_dict[key]
            new_state_dict["patch_embed_M.weight"] = state_dict[key][:, :2]
            del new_state_dict[key]
        if "patch_embed" in key and "bias" in key:
            new_state_dict["patch_embed_I.bias"] = state_dict[key]
            new_state_dict["patch_embed_R.bias"] = state_dict[key]
            new_state_dict["patch_embed_M.bias"] = state_dict[key]
            del new_state_dict[key]
        # 迁移 pos_embed
        if "pos_embed" in key:
            pos_cls_embed = state_dict[key][:, 0, :]
            new_state_dict["pos_embed_cls"] = pos_cls_embed.unsqueeze(1)
            pos_modal_embed = state_dict[key][:, 1:, :].unsqueeze(1).repeat(1, num_frames, 1, 1)
            new_state_dict["pos_embed_I"] = pos_modal_embed
            new_state_dict["pos_embed_M"] = pos_modal_embed
            new_state_dict["pos_embed_R"] = pos_modal_embed
            del new_state_dict[key]
        # 迁移 transformer block
        if variant == "III":
            if "blocks" in key and "attn" in key:
                new_key = key.replace("attn", "temporal_attn")
                if new_key not in state_dict:
                    new_state_dict[new_key] = state_dict[key]
                new_key = key.replace("attn", "spatial_attn")
                if new_key not in state_dict:
                    new_state_dict[new_key] = state_dict[key]
                if cross_modal_attn != "shift_merge":
                    new_key = key.replace("attn", "cross_modal_attn")
                    if new_key not in state_dict:
                        new_state_dict[new_key] = state_dict[key]
                del new_state_dict[key]
            if "blocks" in key and "norm1" in key:
                new_key = key.replace("norm1", "temporal_norm")
                if new_key not in state_dict:
                    new_state_dict[new_key] = state_dict[key]
                new_key = key.replace("norm1", "spatial_norm")
                if new_key not in state_dict:
                    new_state_dict[new_key] = state_dict[key]
                new_key = key.replace("norm1", "cross_modal_norm")
                if new_key not in state_dict:
                    new_state_dict[new_key] = state_dict[key]
                del new_state_dict[key]

    model.load_state_dict(new_state_dict, strict=False)