"""MedFormer (R-Super's 3D encoder/decoder), inference only.

The module and parameter names are the original ones, so the backbone part (`net.*`) of a Disease Foundation
checkpoint loads strictly. Only the configuration Disease Foundation uses is kept: BasicBlock convolutions,
InstanceNorm (no affine, no running statistics), ReLU, depthwise-separable attention projections.
Dropout layers are omitted (all rates are 0 in this configuration).
"""
import torch
import torch.nn.functional as F
from torch import nn

NORM = nn.InstanceNorm3d
ACT = nn.ReLU


class ConvNormAct(nn.Module):
    """conv(act(norm(x))) (pre-activation order, as in R-Super)."""

    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, padding=1, groups=1, norm=True, act=True, preact=True):
        super().__init__()
        self.conv = nn.Conv3d(in_ch, out_ch, kernel_size, stride=stride, padding=padding, groups=groups, bias=False)
        self.norm = NORM(in_ch if preact else out_ch, eps=1e-4) if norm else nn.Identity()
        self.act = ACT() if act else nn.Identity()

    def forward(self, x):
        """x [B, in_ch, D, H, W] -> [B, out_ch, D', H', W']."""
        return self.conv(self.act(self.norm(x)))


class BasicBlock(nn.Module):
    """Two 3x3x3 ConvNormAct with a residual shortcut."""

    def __init__(self, in_ch, out_ch, kernel_size=(3, 3, 3), stride=1):
        super().__init__()
        pad = [k // 2 for k in kernel_size]
        self.conv1 = ConvNormAct(in_ch, out_ch, kernel_size, stride=stride, padding=pad)
        self.conv2 = ConvNormAct(out_ch, out_ch, kernel_size, padding=pad)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_ch != out_ch:
            self.shortcut = ConvNormAct(in_ch, out_ch, kernel_size, stride=stride, padding=pad)

    def forward(self, x):
        """x [B, in_ch, D, H, W] -> [B, out_ch, D, H, W]."""
        return self.conv2(self.conv1(x)) + self.shortcut(x)


class DepthwiseSeparableConv(nn.Module):
    """Depthwise k x k x k convolution followed by a pointwise 1x1x1 convolution (no bias)."""

    def __init__(self, in_ch, out_ch, kernel_size=(3, 3, 3)):
        super().__init__()
        self.depthwise = nn.Conv3d(in_ch, in_ch, kernel_size, padding=[k // 2 for k in kernel_size], groups=in_ch, bias=False)
        self.pointwise = nn.Conv3d(in_ch, out_ch, 1, bias=False)

    def forward(self, x):
        """x [B, in_ch, D, H, W] -> [B, out_ch, D, H, W]."""
        return self.pointwise(self.depthwise(x))


class SEBlock(nn.Module):
    """Squeeze-and-excitation: x * sigmoid(MLP(mean over voxels of x))."""

    def __init__(self, in_ch, ratio=4):
        super().__init__()
        self.squeeze = nn.AdaptiveAvgPool3d(1)
        self.excitation = nn.Sequential(nn.Conv3d(in_ch, in_ch // ratio, 1), nn.ReLU(),
                                        nn.Conv3d(in_ch // ratio, in_ch, 1), nn.Sigmoid())

    def forward(self, x):
        """x [B, C, D, H, W] -> [B, C, D, H, W]."""
        return x * self.excitation(self.squeeze(x))


class MBConv(nn.Module):
    """Inverted residual: 1x1 expand, depthwise conv, squeeze-excitation, 1x1 project, plus x."""

    def __init__(self, ch, expansion=4, kernel_size=(3, 3, 3)):
        super().__init__()
        wide = expansion * ch
        pad = [(k - 1) // 2 for k in kernel_size]
        self.expand_proj = ConvNormAct(ch, wide, 1, padding=0)
        self.depthwise = ConvNormAct(wide, wide, kernel_size, padding=pad, groups=wide)
        self.se = SEBlock(wide)
        self.pointwise = ConvNormAct(wide, ch, 1, padding=0, act=False)

    def forward(self, x):
        """x [B, C, D, H, W] -> [B, C, D, H, W]."""
        return self.pointwise(self.se(self.depthwise(self.expand_proj(x)))) + x


class Mlp(nn.Module):
    """Linear -> GELU -> Linear."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

    def forward(self, x):
        """x [..., dim] -> [..., dim]."""
        return self.fc2(self.act(self.fc1(x)))


class PreNorm(nn.Module):
    """fn(LayerNorm(x))."""

    def __init__(self, dim, fn):
        super().__init__()
        self.norm, self.fn = nn.LayerNorm(dim), fn

    def forward(self, x):
        return self.fn(self.norm(x))


class Attention(nn.Module):
    """Multi-head self-attention over a token sequence [B, L, C]."""

    def __init__(self, dim, heads, dim_head):
        super().__init__()
        self.heads, self.scale = heads, dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, dim_head * heads * 3, bias=False)
        self.to_out = nn.Linear(dim_head * heads, dim)

    def forward(self, x):
        """x [B, L, C] -> [B, L, C]."""
        b, n = x.shape[:2]
        q, k, v = (t.view(b, n, self.heads, -1).permute(0, 2, 1, 3) for t in self.to_qkv(x).chunk(3, dim=-1))
        attn = (torch.einsum('bhid,bhjd->bhij', q, k) * self.scale).softmax(-1)
        out = torch.einsum('bhij,bhjd->bhid', attn, v).permute(0, 2, 1, 3).reshape(b, n, -1)
        return self.to_out(out)


class TransformerBlock(nn.Module):
    """`depth` pre-norm attention + MLP layers with residuals."""

    def __init__(self, dim, depth, heads, dim_head, mlp_dim):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([PreNorm(dim, Attention(dim, heads, dim_head)),
                                                    PreNorm(dim, Mlp(dim, mlp_dim))]) for _ in range(depth)])

    def forward(self, x):
        """x [B, L, C] -> [B, L, C]."""
        for attn, ffn in self.layers:
            x = attn(x) + x
            x = ffn(x) + x
        return x


def _heads_first(x, heads):
    """[B, heads * dh, *spatial] -> [B, heads, N, dh] (MedFormer's channel split: dh-major)."""
    b, c = x.shape[:2]
    return x.reshape(b, c // heads, heads, -1).permute(0, 2, 3, 1)


def _heads_back(x, shape):
    """[B, heads, N, dh] -> [B, heads * dh, *shape]."""
    b, h, n, dh = x.shape
    return x.permute(0, 3, 1, 2).reshape(b, h * dh, *shape)


class BidirectionAttention(nn.Module):
    """Cross-attention between the voxel features and the small semantic map, in both directions."""

    def __init__(self, feat_dim, map_dim, out_dim, heads, dim_head, map_size, kernel_size, no_map_out=False):
        super().__init__()
        inner = dim_head * heads
        self.heads, self.scale, self.map_size = heads, dim_head ** -0.5, map_size
        self.feat_qv = DepthwiseSeparableConv(feat_dim, inner * 2, kernel_size)
        self.feat_out = DepthwiseSeparableConv(inner, out_dim, kernel_size)
        self.map_qv = nn.Conv3d(map_dim, inner * 2, 1, bias=False)
        self.map_out = nn.Identity() if no_map_out else nn.Conv3d(inner, map_dim, 1, bias=False)

    def forward(self, feat, semantic_map):
        """feat [B, C, D, H, W], semantic_map [B, M, *map_size] -> (feat_out [B, out, D, H, W], map_out)."""
        feat_q, feat_v = (_heads_first(t, self.heads) for t in self.feat_qv(feat).chunk(2, dim=1))
        map_q, map_v = (_heads_first(t, self.heads) for t in self.map_qv(semantic_map).chunk(2, dim=1))
        attn = torch.einsum('bhid,bhjd->bhij', feat_q, map_q) * self.scale
        feat_out = _heads_back(torch.einsum('bhij,bhjd->bhid', attn.softmax(-1), map_v), feat.shape[-3:])
        map_out = _heads_back(torch.einsum('bhji,bhjd->bhid', attn.softmax(-2), feat_v), self.map_size)
        return self.feat_out(feat_out), self.map_out(map_out)


class BidirectionAttentionBlock(nn.Module):
    """Norm -> BidirectionAttention -> residual -> MBConv feed-forward (and a residual on the map)."""

    def __init__(self, feat_dim, map_dim, out_dim, heads, dim_head, expansion, map_size, kernel_size, no_map_out=False):
        super().__init__()
        self.norm1, self.norm2 = NORM(feat_dim), NORM(map_dim)
        self.attn = BidirectionAttention(feat_dim, map_dim, out_dim, heads, dim_head, map_size, kernel_size, no_map_out)
        self.shortcut = nn.Sequential()
        if feat_dim != out_dim:
            self.shortcut = ConvNormAct(feat_dim, out_dim, 1, padding=0)
        self.feedforward = MBConv(out_dim, expansion, kernel_size)

    def forward(self, x, semantic_map):
        out, new_map = self.attn(self.norm1(x), self.norm2(semantic_map))
        return self.feedforward(out + self.shortcut(x)), new_map + semantic_map


class BasicLayer(nn.Module):
    """A stack of BidirectionAttentionBlocks (one stage)."""

    def __init__(self, feat_dim, map_dim, out_dim, num_blocks, heads, dim_head, expansion, map_size, kernel_size,
                 no_map_out=False):
        super().__init__()
        self.blocks = nn.ModuleList()
        for i in range(num_blocks):
            self.blocks.append(BidirectionAttentionBlock(feat_dim if i == 0 else out_dim, map_dim, out_dim, heads,
                                                         dim_head, expansion, map_size, kernel_size,
                                                         no_map_out and i == num_blocks - 1))

    def forward(self, x, semantic_map):
        for block in self.blocks:
            x, semantic_map = block(x, semantic_map)
        return x, semantic_map


class PatchMerging(nn.Module):
    """2x down-sampling: stack the 8 sub-grids on channels, norm, depthwise-separable projection."""

    def __init__(self, dim, out_dim, kernel_size):
        super().__init__()
        self.norm = NORM(8 * dim)
        self.reduction = DepthwiseSeparableConv(8 * dim, out_dim, kernel_size)

    def forward(self, x):
        """x [B, C, D, H, W] -> [B, out, D/2, H/2, W/2]."""
        parts = [x[:, :, i::2, j::2, k::2] for i in range(2) for j in range(2) for k in range(2)]
        return self.reduction(self.norm(torch.cat(parts, 1)))


class SemanticMapGeneration(nn.Module):
    """Pools a feature map into a map_size^3 'semantic map' with learned soft assignments."""

    def __init__(self, feat_dim, map_dim, map_size):
        super().__init__()
        self.map_size, self.map_dim = map_size, map_dim
        n_codes = map_size[0] * map_size[1] * map_size[2]
        self.base_proj = nn.Conv3d(feat_dim, map_dim, 3, padding=1, bias=False)
        self.semantic_proj = nn.Conv3d(feat_dim, n_codes, 3, padding=1, bias=False)

    def forward(self, x):
        """x [B, C, D, H, W] -> [B, map_dim, *map_size]."""
        b = x.shape[0]
        feat = self.base_proj(x).view(b, self.map_dim, -1)
        weights = self.semantic_proj(x).view(b, -1, feat.shape[-1]).softmax(2)
        return torch.einsum('bij,bkj->bik', feat, weights).view(b, self.map_dim, *self.map_size)


class SemanticMapFusion(nn.Module):
    """Joint transformer over the semantic maps of down2..down4."""

    def __init__(self, in_dims, dim, heads, depth):
        super().__init__()
        self.dim = dim
        self.in_proj = nn.ModuleList([nn.Conv3d(c, dim, 1, bias=False) for c in in_dims])
        self.fusion = TransformerBlock(dim, depth, heads, dim // heads, dim)
        self.out_proj = nn.ModuleList([nn.Conv3d(dim, c, 1, bias=False) for c in in_dims])

    def forward(self, maps):
        """maps: list of [B, C_i, *map_size] -> list of the same shapes."""
        b, _, d, h, w = maps[0].shape
        tokens = torch.cat([p(m).view(b, self.dim, -1).permute(0, 2, 1) for p, m in zip(self.in_proj, maps)], 1)
        parts = self.fusion(tokens).chunk(len(maps), dim=1)
        return [p(t.permute(0, 2, 1).reshape(b, self.dim, d, h, w)) for p, t in zip(self.out_proj, parts)]


class InConv(nn.Module):
    """Stem: 3x3x3 convolution + BasicBlock."""

    def __init__(self, in_ch, out_ch, kernel_size):
        super().__init__()
        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size, padding=[k // 2 for k in kernel_size], bias=False)
        self.conv2 = BasicBlock(out_ch, out_ch, kernel_size)

    def forward(self, x):
        return self.conv2(self.conv1(x))


class DownBlock(nn.Module):
    """Patch merging, conv blocks, optional semantic map, attention blocks."""

    def __init__(self, in_ch, out_ch, conv_num, trans_num, kernel_size, heads=4, dim_head=64, expansion=4,
                 map_size=(3, 3, 3), map_generate=False):
        super().__init__()
        self.map_generate = map_generate
        if map_generate:
            self.map_gen = SemanticMapGeneration(out_ch, out_ch, map_size)
        self.patch_merging = PatchMerging(in_ch, out_ch, kernel_size)
        self.conv_blocks = nn.Sequential(*[BasicBlock(out_ch, out_ch, kernel_size) for _ in range(conv_num)])
        self.trans_blocks = BasicLayer(out_ch, out_ch, out_ch, trans_num, heads, dim_head, expansion, map_size, kernel_size)

    def forward(self, x):
        """x [B, in, D, H, W] -> (out [B, out, D/2, H/2, W/2], semantic map or None)."""
        out = self.conv_blocks(self.patch_merging(x))
        semantic_map = self.map_gen(out) if self.map_generate else None
        return self.trans_blocks(out, semantic_map)


class UpBlock(nn.Module):
    """Trilinear up-sampling, skip concatenation, attention blocks, conv blocks."""

    def __init__(self, in_ch, out_ch, conv_num, trans_num, kernel_size, heads=4, dim_head=64, expansion=4,
                 map_size=(3, 3, 3), map_shortcut=False, no_map_out=False):
        super().__init__()
        self.map_shortcut = map_shortcut
        self.map_reduction = nn.Conv3d(in_ch + out_ch, out_ch, 1, bias=False) if map_shortcut else nn.Identity()
        self.trans_blocks = BasicLayer(in_ch + out_ch, out_ch, out_ch, trans_num, heads, dim_head, expansion, map_size,
                                       kernel_size, no_map_out)
        dims = [in_ch + out_ch if trans_num == 0 else out_ch] + [out_ch] * conv_num
        self.conv_blocks = nn.Sequential(*[BasicBlock(dims[i], out_ch, kernel_size) for i in range(conv_num)])

    def forward(self, x1, x2, map1, map2=None):
        """x1 the coarser features, x2 the skip -> (out at x2's resolution, semantic map)."""
        x1 = F.interpolate(x1, size=x2.shape[-3:], mode='trilinear', align_corners=True)
        semantic_map = self.map_reduction(torch.cat([map1, map2], 1)) if self.map_shortcut and map2 is not None else map1
        out, semantic_map = self.trans_blocks(torch.cat([x1, x2], 1), semantic_map)
        return self.conv_blocks(out), semantic_map


class MedFormer(nn.Module):
    """MedFormer with R-Super's settings (base width 32, map 3^3, attention in down2-4 / up1-2).

    forward(x [B, 1, D, H, W], D/H/W multiples of 16) -> dict(
        out_features [B, 32, D, H, W]: the last decoder features (the head's input),
        segmentation [B, num_classes, D, H, W]: organ logits (sigmoid per channel)).
    """

    def __init__(self, num_classes, in_chan=1, base_chan=32):
        super().__init__()
        conv_num, trans_num = [2, 0, 0, 0, 0, 0, 2, 2], [0, 2, 4, 6, 4, 2, 0, 0]
        chans, heads = [64, 128, 256, 320, 256, 128, 64, 32], [1, 4, 8, 10, 8, 4, 1, 1]
        dh = [c // h for c, h in zip(chans, heads)]
        k = (3, 3, 3)
        self.inc = InConv(in_chan, base_chan, k)
        self.down1 = DownBlock(base_chan, chans[0], conv_num[0], trans_num[0], k)
        self.down2 = DownBlock(chans[0], chans[1], conv_num[1], trans_num[1], k, heads[1], dh[1], map_generate=True)
        self.down3 = DownBlock(chans[1], chans[2], conv_num[2], trans_num[2], k, heads[2], dh[2], map_generate=True)
        self.down4 = DownBlock(chans[2], chans[3], conv_num[3], trans_num[3], k, heads[3], dh[3], map_generate=True)
        self.map_fusion = SemanticMapFusion(chans[1:4], 320, 10, depth=2)
        self.up1 = UpBlock(chans[3], chans[4], conv_num[4], trans_num[4], k, heads[4], dh[4], map_shortcut=True)
        self.up2 = UpBlock(chans[4], chans[5], conv_num[5], trans_num[5], k, heads[5], dh[5], map_shortcut=True,
                           no_map_out=True)
        self.up3 = UpBlock(chans[5], chans[6], conv_num[6], trans_num[6], k)
        self.up4 = UpBlock(chans[6], chans[7], conv_num[7], trans_num[7], k)
        self.outc = nn.Conv3d(chans[7], num_classes, 1)

    def forward(self, x):
        x0 = self.inc(x)
        x1, _ = self.down1(x0)
        x2, map2 = self.down2(x1)
        x3, map3 = self.down3(x2)
        x4, map4 = self.down4(x3)
        fused = self.map_fusion([map2, map3, map4])
        u1, semantic_map = self.up1(x4, x3, fused[2], fused[1])
        u2, semantic_map = self.up2(u1, x2, semantic_map, fused[0])
        u3, semantic_map = self.up3(u2, x1, semantic_map)
        u4, _ = self.up4(u3, x0, semantic_map)
        return dict(out_features=u4, segmentation=self.outc(u4))
