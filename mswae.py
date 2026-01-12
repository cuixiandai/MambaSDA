import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange, reduce

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).
    """
    def __init__(self, drop_prob=0.):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0. or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        output = x.div(keep_prob) * random_tensor
        return output


class SqueezeExcite(nn.Module):
    """Squeeze-and-Excitation module from EfficientNet"""
    def __init__(self, in_channels, rd_ratio=1/16, rd_channels=None, act_layer=nn.ReLU, gate_layer=nn.Sigmoid):
        super(SqueezeExcite, self).__init__()
        if rd_channels is None:
            rd_channels = max(1, int(in_channels * rd_ratio))
        self.conv_reduce = nn.Conv2d(in_channels, rd_channels, 1, bias=True)
        self.act1 = act_layer #if act_layer != nn.GELU else act_layer()
        self.conv_expand = nn.Conv2d(rd_channels, in_channels, 1, bias=True)
        self.gate = gate_layer()

    def forward(self, x):
        x_se = x.mean((2, 3), keepdim=True)
        x_se = self.conv_reduce(x_se)
        x_se = self.act1(x_se)
        x_se = self.conv_expand(x_se)
        return x * self.gate(x_se)

def get_act(act_name, inplace=True):
    if act_name == 'relu':
        return nn.ReLU(inplace=inplace)
    elif act_name == 'silu':
        return nn.SiLU(inplace=inplace)
    elif act_name == 'gelu':
        # GELU does NOT support inplace
        return nn.GELU()
    elif act_name == 'none' or act_name is None:
        return nn.Identity()
    else:
        raise ValueError(f"Unknown activation: {act_name}")

def get_norm(norm_name):
    if norm_name == 'bn_2d' or norm_name == 'bn':
        return nn.BatchNorm2d
    elif norm_name == 'ln_2d' or norm_name == 'ln':
        return lambda num_features: nn.GroupNorm(1, num_features)
    elif norm_name == 'none' or norm_name is None:
        return nn.Identity
    else:
        raise ValueError(f"Unknown norm: {norm_name}")


class ConvNormAct(nn.Module):
    """Convolution -> Normalization -> Activation"""
    def __init__(self, in_channels, out_channels, kernel_size=1, stride=1, dilation=1, groups=1,
                 bias=False, norm_layer='bn_2d', act_layer='relu', inplace=True):
        super(ConvNormAct, self).__init__()
        padding = ((kernel_size - 1) // 2) * dilation
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, 
                              dilation=dilation, groups=groups, bias=bias)
        self.norm = get_norm(norm_layer)(out_channels) if norm_layer != 'none' else nn.Identity()
        self.act = get_act(act_layer, inplace) if act_layer != 'none' else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.norm(x)
        x = self.act(x)
        return x


class MSWAEB(nn.Module):
    """Inverted Residual Mobile Block"""
    
    def __init__(self, dim_in, dim_out, norm_in=True, has_skip=True, exp_ratio=1.0, norm_layer='bn_2d',
                 act_layer='relu', v_proj=True, dw_ks=3, stride=1, dilation=1, se_ratio=0.0, dim_head=64, window_size=7,
                 attn_s=True, qkv_bias=False, attn_drop=0., drop=0., drop_path=0., v_group=False, attn_pre=False):
        super().__init__()
        self.norm = get_norm(norm_layer)(dim_in) if norm_in else nn.Identity()
        dim_mid = int(dim_in * exp_ratio)
        self.has_skip = (dim_in == dim_out and stride == 1) and has_skip
        self.attn_s = attn_s
        
        if self.attn_s:
            assert dim_in % dim_head == 0, 'dim should be divisible by num_heads'
            self.dim_head = dim_head
            self.window_size = window_size
            self.num_head = dim_in // dim_head
            self.scale = self.dim_head ** -0.5
            self.attn_pre = attn_pre
            self.qk = ConvNormAct(dim_in, int(dim_in * 2), kernel_size=1, bias=qkv_bias, norm_layer='none', act_layer='none')
            self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, groups=self.num_head if v_group else 1, 
                                bias=qkv_bias, norm_layer='none', act_layer=act_layer, inplace=True)
            self.attn_drop = nn.Dropout(attn_drop)
        else:
            if v_proj:
                self.v = ConvNormAct(dim_in, dim_mid, kernel_size=1, bias=qkv_bias, norm_layer='none', act_layer=act_layer, inplace=True)
            else:
                self.v = nn.Identity()
        
        self.conv_local = ConvNormAct(dim_mid, dim_mid, kernel_size=dw_ks, stride=stride, dilation=dilation, 
                                     groups=dim_mid, norm_layer='bn_2d', act_layer='silu', inplace=True)
        self.se = SqueezeExcite(dim_mid, rd_ratio=se_ratio, act_layer=get_act(act_layer)) if se_ratio > 0.0 else nn.Identity()
        
        self.proj_drop = nn.Dropout(drop)
        self.proj = ConvNormAct(dim_mid, dim_out, kernel_size=1, norm_layer='none', act_layer='none', inplace=True)
        self.drop_path = DropPath(drop_path) if drop_path else nn.Identity()
    
    def forward(self, x):
        shortcut = x
        x = self.norm(x)
        B, C, H, W = x.shape
        
        if self.attn_s:
            # padding
            if self.window_size <= 0:
                window_size_W, window_size_H = W, H
            else:
                window_size_W, window_size_H = self.window_size, self.window_size
            pad_l, pad_t = 0, 0
            pad_r = (window_size_W - W % window_size_W) % window_size_W
            pad_b = (window_size_H - H % window_size_H) % window_size_H
            x = F.pad(x, (pad_l, pad_r, pad_t, pad_b, 0, 0,))
            n1, n2 = (H + pad_b) // window_size_H, (W + pad_r) // window_size_W
            x = rearrange(x, 'b c (h1 n1) (w1 n2) -> (b n1 n2) c h1 w1', n1=n1, n2=n2).contiguous()
            
            # attention
            b, c, h, w = x.shape
            qk = self.qk(x)
            qk = rearrange(qk, 'b (qk heads dim_head) h w -> qk b heads (h w) dim_head', 
                          qk=2, heads=self.num_head, dim_head=self.dim_head).contiguous()
            q, k = qk[0], qk[1]
            attn_spa = (q @ k.transpose(-2, -1)) * self.scale
            attn_spa = attn_spa.softmax(dim=-1)
            attn_spa = self.attn_drop(attn_spa)
            
            if self.attn_pre:
                x = rearrange(x, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                x_spa = attn_spa @ x
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', 
                                 heads=self.num_head, h=h, w=w).contiguous()
                x_spa = self.v(x_spa)
            else:
                v = self.v(x)
                v = rearrange(v, 'b (heads dim_head) h w -> b heads (h w) dim_head', heads=self.num_head).contiguous()
                x_spa = attn_spa @ v
                x_spa = rearrange(x_spa, 'b heads (h w) dim_head -> b (heads dim_head) h w', 
                                 heads=self.num_head, h=h, w=w).contiguous()
            
            # unpadding
            x = rearrange(x_spa, '(b n1 n2) c h1 w1 -> b c (h1 n1) (w1 n2)', n1=n1, n2=n2).contiguous()
            if pad_r > 0 or pad_b > 0:
                x = x[:, :, :H, :W].contiguous()
        else:
            x = self.v(x)

        x = x + self.se(self.conv_local(x)) if self.has_skip else self.se(self.conv_local(x))
        
        x = self.proj_drop(x)
        x = self.proj(x)
        
        x = (shortcut + self.drop_path(x)) if self.has_skip else x
        return x

class MSWAEBlock(nn.Module):
    def __init__(self,ic,window_size=7):
        super().__init__()
        self.MSWAEB=MSWAEB(
        dim_in=ic,
        dim_out=ic,
        window_size=window_size,
        exp_ratio=2.0,
        stride=1,
        attn_s=True, 
        dim_head=8,
        se_ratio=0.25)
    def forward(self,x):
        return self.MSWAEB(x)

if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # input: B x C x H x W
    ic=128
    ws=13
    B, C, H, W = 2, ic, ws, ws
    x = torch.randn(B, C, H, W).to(device)
    print(f"Input shape: {x.shape}")

    MSWAEB2=MSWAEBlock(ic).to(device)
    y2 = MSWAEB2(x)

    print(f"MSWAEB2 output shape: {y2.shape}")  # [2, 64, 56, 56]
