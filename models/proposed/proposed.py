import torch
import torch.nn as nn
import torch.nn.functional as F

from models.official.sconv import SConv_2d


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features, out_features, drop=0.):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=4, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        assert dim % num_heads == 0, f"dim {dim} should be divided by num_heads {num_heads}."

        self.dim = dim
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5  
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        q = self.q(x)  # (B,N,C) --> (B,N,C)
        q = q.reshape(B, N, self.num_heads, C // self.num_heads)  # (B,N,C) --> (B,N,H,C//H)
        q = q.permute(0, 2, 1, 3)  # (B,N,H,C//H) --> (B,H,N,C//H)

        k = self.k(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v(x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        attn = (q @ k.transpose(-2, -1)) * self.scale  # attn: (B,H,N,N)
        attn = F.relu(attn) * (1/N)  # attn: (B,H,N,N)
        attn = self.attn_drop(attn)  # attn: (B,H,N,N)
        x = (attn @ v)  # x: (B,H,N,C//H)
        x = x.transpose(1, 2)  # x: (B,N,H,C//H)
        x = x.reshape(B, N, C)  # x: (B,N,C)
        x = self.proj(x)  # x: (B,N,C)
        x = self.proj_drop(x)  # x: (B,N,C)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, qkv_bias=False, attn_drop=0., drop=0., mlp_ratio=1):
        super().__init__()
        self.norm1 = nn.LayerNorm(normalized_shape=dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = nn.LayerNorm(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, out_features=dim, drop=drop)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=64):
        super().__init__()
        self.new_H = img_size // patch_size
        self.new_W = img_size // patch_size
        self.proj = SConv_2d(in_chans, embed_dim, kernel_size=3, stride=1, padding=1)
        self.batchnorm = nn.BatchNorm2d(embed_dim)
        self.maxpool = nn.MaxPool2d(kernel_size=patch_size, stride=patch_size, padding=0)

    def forward(self, x):
        x = self.proj(x)
        x = F.relu(self.batchnorm(x))
        x = self.maxpool(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x  # (B,C,H,W) --> (B, (H//ps)*(W//ps), C')


class RIFormerPlus(nn.Module):
    def __init__(self, img_size=224, patch_sizes=[4,2,2,2], in_chans=3, embed_dims=[32,64,128,128],
                 num_heads=[1,2,4,4], mlp_ratios=[1,1,1,1], qkv_bias=False, drop_rate=0.,
                 attn_drop_rate=0., depths=[2,2,2,2], num_stages=4, num_classes=1000):
        super().__init__()
        self.img_size = img_size
        self.num_stages = num_stages
        self.depths = depths
        for i in range(num_stages):
            patch_embed = PatchEmbed(img_size=img_size if i == 0 else img_size // (2 ** (i + 1)),
                                     patch_size=patch_sizes[i],
                                     in_chans=in_chans if i == 0 else embed_dims[i - 1],
                                     embed_dim=embed_dims[i])
            block = nn.ModuleList([Block(
                dim=embed_dims[i], num_heads=num_heads[i], qkv_bias=qkv_bias, 
                attn_drop=attn_drop_rate, drop=drop_rate, mlp_ratio=mlp_ratios[i])
                for _ in range(depths[i])])
            
            setattr(self, f"patch_embed{i + 1}", patch_embed)
            setattr(self, f"block{i + 1}", block)
        
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=1)
        self.classify_head = nn.Linear(embed_dims[-1], num_classes)

    def forward(self, x):
        B = x.shape[0]
        for i in range(self.num_stages):
            patch_embed = getattr(self, f"patch_embed{i + 1}")
            block = getattr(self, f"block{i + 1}")

            x = patch_embed(x)
            for one_block in block:
                x = one_block(x)
            cur_H_W = self.img_size // (2 ** (i + 2))
            x = x.reshape(B, cur_H_W, cur_H_W, -1).permute(0, 3, 1, 2).contiguous()
        x = self.avgpool(x).flatten(1)
        x = self.classify_head(x)
        return x