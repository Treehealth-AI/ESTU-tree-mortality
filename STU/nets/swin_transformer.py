import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from functools import partial

# Try to import from timm, use fallback implementation if failed
try:
    from timm.models.layers import DropPath, to_2tuple, trunc_normal_
    TIMM_AVAILABLE = True
except ImportError:
    try:
        from timm.layers import DropPath, to_2tuple, trunc_normal_
        TIMM_AVAILABLE = True
    except ImportError:
        TIMM_AVAILABLE = False

        # Fallback implementation
        def to_2tuple(x):
            if isinstance(x, int):
                return (x, x)
            return tuple(x)

        def trunc_normal_(tensor, mean=0., std=1., a=-2., b=2.):
            """Truncated normal distribution initialization"""
            with torch.no_grad():
                tensor.normal_(mean, std)
                tensor.clamp_(min=a, max=b)
                return tensor

        class DropPath(nn.Module):
            """Drop paths (Stochastic Depth) per sample"""
            def __init__(self, drop_prob=None):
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

print(f"TIMM available: {TIMM_AVAILABLE}")


def window_partition(x, window_size):
    """
    Partition feature map into non-overlapping windows
    Args:
        x: (B, H, W, C)
        window_size (int): window size
    Returns:
        windows: (num_windows*B, window_size, window_size, C)
    """
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, window_size, window_size, C)
    return windows


def window_reverse(windows, window_size, H, W):
    """
    Reverse windows back to feature map
    Args:
        windows: (num_windows*B, window_size, window_size, C)
        window_size (int): window size
        H (int): image height
        W (int): image width
    Returns:
        x: (B, H, W, C)
    """
    B = windows.shape[0] // ((H // window_size) * (W // window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


class WindowAttention(nn.Module):
    """
    Window based multi-head self attention (W-MSA) module with relative position bias.
    Supports Swin Transformer V2 improvements
    """

    def __init__(self, dim, window_size, num_heads, qkv_bias=True, attn_drop=0., proj_drop=0.,
                 pretrained_window_size=[0, 0]):
        super().__init__()
        self.dim = dim
        self.window_size = window_size  # Wh, Ww
        self.pretrained_window_size = pretrained_window_size
        self.num_heads = num_heads

        self.logit_scale = nn.Parameter(torch.log(10 * torch.ones((num_heads, 1, 1))), requires_grad=True)

        # MLP to generate continuous relative position bias
        self.cpb_mlp = nn.Sequential(nn.Linear(2, 512, bias=True),
                                     nn.ReLU(inplace=True),
                                     nn.Linear(512, num_heads, bias=False))

        # Get relative_coords_table
        relative_coords_h = torch.arange(-(self.window_size[0] - 1), self.window_size[0], dtype=torch.float32)
        relative_coords_w = torch.arange(-(self.window_size[1] - 1), self.window_size[1], dtype=torch.float32)
        relative_coords_table = torch.stack(
            torch.meshgrid([relative_coords_h,
                            relative_coords_w], indexing="ij")).permute(1, 2, 0).contiguous().unsqueeze(0)  # 1, 2*Wh-1, 2*Ww-1, 2
        if pretrained_window_size[0] > 0:
            relative_coords_table[:, :, :, 0] /= (pretrained_window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (pretrained_window_size[1] - 1)
        else:
            relative_coords_table[:, :, :, 0] /= (self.window_size[0] - 1)
            relative_coords_table[:, :, :, 1] /= (self.window_size[1] - 1)
        relative_coords_table *= 8  # normalize to -8, 8
        relative_coords_table = torch.sign(relative_coords_table) * torch.log2(
            torch.abs(relative_coords_table) + 1.0) / np.log2(8)

        self.register_buffer("relative_coords_table", relative_coords_table)

        # Get pair-wise relative position index for each token inside the window
        coords_h = torch.arange(self.window_size[0])
        coords_w = torch.arange(self.window_size[1])
        coords = torch.stack(torch.meshgrid([coords_h, coords_w], indexing="ij"))  # 2, Wh, Ww
        coords_flatten = torch.flatten(coords, 1)  # 2, Wh*Ww
        relative_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]  # 2, Wh*Ww, Wh*Ww
        relative_coords = relative_coords.permute(1, 2, 0).contiguous()  # Wh*Ww, Wh*Ww, 2
        relative_coords[:, :, 0] += self.window_size[0] - 1  # shift to start from 0
        relative_coords[:, :, 1] += self.window_size[1] - 1
        relative_coords[:, :, 0] *= 2 * self.window_size[1] - 1
        relative_position_index = relative_coords.sum(-1)  # Wh*Ww, Wh*Ww
        self.register_buffer("relative_position_index", relative_position_index)

        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        if qkv_bias:
            self.q_bias = nn.Parameter(torch.zeros(dim))
            self.v_bias = nn.Parameter(torch.zeros(dim))
        else:
            self.q_bias = None
            self.v_bias = None

        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, mask=None):
        """
        Args:
            x: input features with shape of (num_windows*B, N, C)
            mask: (0/-inf) mask with shape of (num_windows, Wh*Ww, Wh*Ww) or None
        """
        B_, N, C = x.shape
        qkv_bias = None
        if self.q_bias is not None:
            qkv_bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias, requires_grad=False), self.v_bias))
        qkv = F.linear(input=x, weight=self.qkv.weight, bias=qkv_bias)
        qkv = qkv.reshape(B_, N, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        # Cosine attention
        attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1))
        logit_scale = torch.clamp(self.logit_scale,
                                  max=torch.log(torch.tensor(1. / 0.01)).to(self.logit_scale.device)).exp()
        attn = attn * logit_scale

        relative_position_bias_table = self.cpb_mlp(self.relative_coords_table).view(-1, self.num_heads)
        relative_position_bias = relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1], self.window_size[0] * self.window_size[1], -1)  # Wh*Ww,Wh*Ww,nH
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()  # nH, Wh*Ww, Wh*Ww
        relative_position_bias = 16 * torch.sigmoid(relative_position_bias)
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, self.num_heads, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Mlp(nn.Module):
    """Multi-Layer Perceptron"""
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class SwinTransformerBlock(nn.Module):
    """Swin Transformer Block"""

    def __init__(self, dim, input_resolution, num_heads, window_size=7, shift_size=0,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0., drop_path=0.,
                 act_layer=nn.GELU, norm_layer=nn.LayerNorm, pretrained_window_size=0):
        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_ratio = mlp_ratio
        if min(self.input_resolution) <= self.window_size:
            # if window size is larger than input resolution, we don't partition windows
            self.shift_size = 0
            self.window_size = min(self.input_resolution)
        assert 0 <= self.shift_size < self.window_size, "shift_size must in 0-window_size"

        self.norm1 = norm_layer(dim)
        self.attn = WindowAttention(
            dim, window_size=to_2tuple(self.window_size), num_heads=num_heads,
            qkv_bias=qkv_bias, attn_drop=attn_drop, proj_drop=drop,
            pretrained_window_size=to_2tuple(pretrained_window_size))

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.register_buffer("attn_mask", self.calculate_mask(self.input_resolution))

    def calculate_mask(self, x_size):
        """Mask cyclic wraparound and padded keys in the same window coordinates."""
        H, W = x_size
        ws, shift = self.window_size, self.shift_size
        Hp, Wp = H + (-H) % ws, W + (-W) % ws
        if not shift and (Hp, Wp) == (H, W):
            return None

        regions = torch.zeros((1, Hp, Wp, 1))
        if shift:
            slices = (slice(0, -ws), slice(-ws, -shift), slice(-shift, None))
            for i, rows in enumerate(slices):
                for j, cols in enumerate(slices):
                    regions[:, rows, cols, :] = 3 * i + j
        labels = window_partition(regions, ws).view(-1, ws * ws)
        mask = labels.unsqueeze(1) - labels.unsqueeze(2)
        mask.masked_fill_(mask != 0, -100.0)

        if (Hp, Wp) != (H, W):
            valid = torch.zeros((1, Hp, Wp, 1), dtype=torch.bool)
            valid[:, :H, :W, :] = True
            if shift:
                valid = torch.roll(valid, shifts=(-shift, -shift), dims=(1, 2))
            valid = window_partition(valid, ws).view(-1, ws * ws)
            # A padded query may attend to itself to avoid an all-masked row.
            # Such queries are cropped before the residual connection.
            diagonal = torch.eye(ws * ws, dtype=torch.bool)
            mask.masked_fill_(~valid[:, None, :] & ~diagonal, float("-inf"))
        return mask

    def forward(self, x, x_size):
        H, W = x_size
        B, L, C = x.shape
        if L != H * W:
            raise ValueError(f"Expected {H * W} tokens for {H} x {W}, got {L}")
        shortcut = x
        ws, shift = self.window_size, self.shift_size
        x = self.norm1(x).view(B, H, W, C)
        pad_h, pad_w = (-H) % ws, (-W) % ws
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        if shift:
            x = torch.roll(x, shifts=(-shift, -shift), dims=(1, 2))

        windows = window_partition(x, ws).view(-1, ws * ws, C)
        mask = self.attn_mask
        if tuple(x_size) != tuple(self.input_resolution):
            mask = self.calculate_mask(x_size)
            if mask is not None:
                mask = mask.to(x.device)
        windows = self.attn(windows, mask=mask).view(-1, ws, ws, C)
        x = window_reverse(windows, ws, H + pad_h, W + pad_w)
        if shift:
            x = torch.roll(x, shifts=(shift, shift), dims=(1, 2))
        x = x[:, :H, :W, :].reshape(B, L, C)

        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class PatchMerging(nn.Module):
    """Patch Merging Layer"""

    def __init__(self, input_resolution, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(4 * dim)

    def forward(self, x):
        """
        x: B, H*W, C
        """
        H, W = self.input_resolution
        B, L, C = x.shape
        assert L == H * W, "input feature has wrong size"
        assert H % 2 == 0 and W % 2 == 0, f"x size ({H}*{W}) are not even."

        x = x.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]  # B H/2 W/2 C
        x1 = x[:, 1::2, 0::2, :]  # B H/2 W/2 C
        x2 = x[:, 0::2, 1::2, :]  # B H/2 W/2 C
        x3 = x[:, 1::2, 1::2, :]  # B H/2 W/2 C
        x = torch.cat([x0, x1, x2, x3], -1)  # B H/2 W/2 4*C
        x = x.view(B, -1, 4 * C)  # B H/2*W/2 4*C

        x = self.norm(x)
        x = self.reduction(x)

        return x


class BasicLayer(nn.Module):
    """A basic Swin Transformer layer for one stage"""

    def __init__(self, dim, input_resolution, depth, num_heads, window_size,
                 mlp_ratio=4., qkv_bias=True, drop=0., attn_drop=0.,
                 drop_path=0., norm_layer=nn.LayerNorm, downsample=None, use_checkpoint=False,
                 pretrained_window_size=0):

        super().__init__()
        self.dim = dim
        self.input_resolution = input_resolution
        self.depth = depth
        self.use_checkpoint = use_checkpoint

        # Build blocks
        self.blocks = nn.ModuleList([
            SwinTransformerBlock(dim=dim, input_resolution=input_resolution,
                                 num_heads=num_heads, window_size=window_size,
                                 shift_size=0 if (i % 2 == 0) else window_size // 2,
                                 mlp_ratio=mlp_ratio,
                                 qkv_bias=qkv_bias,
                                 drop=drop, attn_drop=attn_drop,
                                 drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path,
                                 norm_layer=norm_layer,
                                 pretrained_window_size=pretrained_window_size)
            for i in range(depth)])

        # Patch merging layer
        if downsample is not None:
            self.downsample = downsample(input_resolution, dim=dim, norm_layer=norm_layer)
        else:
            self.downsample = None

    def forward(self, x, x_size):
        for blk in self.blocks:
            if self.use_checkpoint:
                x = torch.utils.checkpoint.checkpoint(blk, x, x_size)
            else:
                x = blk(x, x_size)
        if self.downsample is not None:
            x = self.downsample(x)
            x_size = (x_size[0] // 2, x_size[1] // 2)
        return x, x_size


class PatchEmbed(nn.Module):
    """Image to Patch Embedding"""

    def __init__(self, img_size=224, patch_size=4, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        patches_resolution = [img_size[0] // patch_size[0], img_size[1] // patch_size[1]]
        self.img_size = img_size
        self.patch_size = patch_size
        self.patches_resolution = patches_resolution
        self.num_patches = patches_resolution[0] * patches_resolution[1]

        self.in_chans = in_chans
        self.embed_dim = embed_dim

        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        if norm_layer is not None:
            self.norm = norm_layer(embed_dim)
        else:
            self.norm = None

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.proj(x).flatten(2).transpose(1, 2)  # B Ph*Pw C
        if self.norm is not None:
            x = self.norm(x)
        return x


class SwinTransformerV2(nn.Module):
    """
    Swin Transformer V2 for Semantic Segmentation
    A PyTorch implementation of: `Swin Transformer V2: Scaling Up Capacity and Resolution`
    """

    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1000,
                 embed_dim=96, depths=[2, 2, 6, 2], num_heads=[3, 6, 12, 24],
                 window_size=7, mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.1,
                 norm_layer=nn.LayerNorm, ape=False, patch_norm=True,
                 use_checkpoint=False, pretrained_window_sizes=[0, 0, 0, 0], **kwargs):
        super().__init__()

        self.num_classes = num_classes
        self.num_layers = len(depths)
        self.embed_dim = embed_dim
        self.ape = ape
        self.patch_norm = patch_norm
        self.num_features = int(embed_dim * 2 ** (self.num_layers - 1))
        self.mlp_ratio = mlp_ratio

        # Split image into non-overlapping patches
        self.patch_embed = PatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim,
            norm_layer=norm_layer if self.patch_norm else None)
        num_patches = self.patch_embed.num_patches
        patches_resolution = self.patch_embed.patches_resolution
        self.patches_resolution = patches_resolution

        # Absolute position embedding
        if self.ape:
            self.absolute_pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
            trunc_normal_(self.absolute_pos_embed, std=.02)

        self.pos_drop = nn.Dropout(p=drop_rate)

        # Stochastic depth
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth decay rule

        # Build layers
        self.layers = nn.ModuleList()
        for i_layer in range(self.num_layers):
            layer_input_resolution = (patches_resolution[0] // (2 ** i_layer),
                                      patches_resolution[1] // (2 ** i_layer))

            layer = BasicLayer(dim=int(embed_dim * 2 ** i_layer),
                               input_resolution=layer_input_resolution,
                               depth=depths[i_layer],
                               num_heads=num_heads[i_layer],
                               window_size=window_size,
                               mlp_ratio=self.mlp_ratio,
                               qkv_bias=qkv_bias,
                               drop=drop_rate, attn_drop=attn_drop_rate,
                               drop_path=dpr[sum(depths[:i_layer]):sum(depths[:i_layer + 1])],
                               norm_layer=norm_layer,
                               downsample=PatchMerging if (i_layer < self.num_layers - 1) else None,
                               use_checkpoint=use_checkpoint,
                               pretrained_window_size=pretrained_window_sizes[i_layer])
            self.layers.append(layer)

        self.norm = norm_layer(self.num_features)

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward_features(self, x):
        if tuple(x.shape[-2:]) != tuple(self.patch_embed.img_size):
            raise ValueError(f"Expected image size {self.patch_embed.img_size}, got {tuple(x.shape[-2:])}")
        x = self.patch_embed(x)
        if self.ape:
            x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        x_size = (self.patch_embed.patches_resolution[0], self.patch_embed.patches_resolution[1])
        features = []

        for layer in self.layers:
            x, x_size = layer(x, x_size)
            # Save features from each stage for UNet skip connections
            features.append(x.view(x.size(0), x_size[0], x_size[1], -1).permute(0, 3, 1, 2))

        x = self.norm(x)  # B L C

        return features

    def forward(self, x):
        features = self.forward_features(x)
        return features


def swin_transformer_v2_small(pretrained=False, img_size=224, **kwargs):
    """
    Swin Transformer V2 Small model
    Suitable for limited GPU memory
    """
    model = SwinTransformerV2(
        img_size=img_size,
        embed_dim=96,
        depths=[2, 2, 18, 2],
        num_heads=[3, 6, 12, 24],
        window_size=8,  # Suitable for 256x256 input
        **kwargs
    )

    if pretrained:
        print("🔄 Loading Swin Transformer V2 Small pretrained weights...")
        # Pretrained weight loading logic can be added here

    return model


def swin_transformer_v2_base(pretrained=False, img_size=224, **kwargs):
    """
    Swin Transformer V2 Base model
    Recommended balanced choice for forest segmentation tasks
    """
    model = SwinTransformerV2(
        img_size=img_size,
        embed_dim=128,
        depths=[2, 2, 18, 2],
        num_heads=[4, 8, 16, 32],
        window_size=8,  # Suitable for 256x256 input
        **kwargs
    )

    if pretrained:
        print("🔄 Loading Swin Transformer V2 Base pretrained weights...")
        # Pretrained weight loading logic can be added here

    return model


def swin_transformer_v2_large(pretrained=False, img_size=224, **kwargs):
    """
    Swin Transformer V2 Large model
    Highest accuracy but requires more GPU memory
    🔧 Optimized for 256×256 input, compatible with 192×192 pretrained weights
    """
    # Intelligently adjust window size based on input size
    if img_size <= 224:
        window_size = 7  # Smaller window for small input
    elif img_size <= 256:
        window_size = 8  # For 256×256, use window=8, divisible by 32
    else:
        window_size = 12  # Original window size for large input

    model = SwinTransformerV2(
        img_size=img_size,
        embed_dim=192,
        depths=[2, 2, 18, 2],
        num_heads=[6, 12, 24, 48],
        window_size=window_size,  # 🔧 Intelligently adjusted window size
        pretrained_window_sizes=[12, 12, 12, 12],  # Pretrained weights window size
        **kwargs
    )

    print(f"🔧 Swin Transformer V2 Large configuration:")
    print(f"  - Input size: {img_size}×{img_size}")
    print(f"  - Window size: {window_size}×{window_size}")
    print(f"  - Embedding dimension: 192")
    print(f"  - Depths: [2, 2, 18, 2]")
    print(f"  - Number of heads: [6, 12, 24, 48]")

    if pretrained:
        print("🔄 Will use ImageNet-22K pretrained weights...")

    return model


def load_pretrained_weights(model, checkpoint_path):
    """Load compatible Swin parameters, keeping the target grid's own buffers."""
    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    for field in ("model", "state_dict", "model_state_dict"):
        if field in weights:
            weights = weights[field]
            break
    params = dict(model.named_parameters())
    matched = {}
    for key, tensor in weights.items():
        for prefix in ("module.", "model.", "backbone."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        if key in params and isinstance(tensor, torch.Tensor) and params[key].shape == tensor.shape:
            matched[key] = tensor

    # Segmentation checkpoints must be loaded strictly in test.py. Here the
    # classification head, geometric buffers and incompatible shapes are excluded.
    required = ["patch_embed.proj.weight"] + [
        f"layers.{i}.blocks.0.attn.qkv.weight" for i in range(len(model.layers))
    ]
    if any(key not in matched for key in required):
        raise ValueError(f"Missing or incompatible Swin stages in {checkpoint_path}")
    model.load_state_dict(matched, strict=False)
    missing = sorted(params.keys() - matched.keys())
    print(f"Swin initialization: loaded {len(matched)}/{len(params)} parameter tensors from {checkpoint_path}")
    if missing:
        print("Parameters retaining initial values:", ", ".join(missing))
    return model
