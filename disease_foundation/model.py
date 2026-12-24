"""The Disease Foundation disease-presence model, inference only.

    backbone   MedFormer: CT crop [1, 1, 128, 128, 128] -> organ logits [1, 26, ...] and features u4 [1, 32, ...]
    residual   f = P u4 + W2 GELU(W1 u4), 1x1x1 convolutions -> [1, 128, ...]
    text       one TextMLP per prompt family ('name', 'snomed', 'radlex'): Qwen3 vector [4096] -> z [256]
    mask       per prompt, logit_v = w(z) . LN(f_v) + b(z) at every voxel v of the keep region M
    pool       ranked pool of sigmoid(logit_v) over M with a term-conditioned rank profile (mixture of experts),
               then presence logit = gamma(z) * logit(score) + beta(z)

The backbone runs once per crop; the prompts are scored in chunks over the same voxel features.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

from .backbone import MedFormer

# Organ channels of the backbone's segmentation head, by head size. ORGAN_CHANNELS (26 channels) is also the set of
# mask files infer.py reads and whose union defines the normalisation box.
ORGAN_CHANNELS = ['adrenal_gland_left', 'adrenal_gland_right', 'aorta', 'bladder', 'colon', 'common_bile_duct',
                  'duodenum', 'esophagus', 'femur_left', 'femur_right', 'gall_bladder', 'hepatic_vessel', 'intestine',
                  'kidney_left', 'kidney_right', 'liver', 'lung_left', 'lung_right', 'pancreas',
                  'portal_vein_and_splenic_vein', 'postcava', 'prostate', 'spleen', 'stomach',
                  'superior_mesenteric_artery', 'veins']
ORGANS25 = ['adrenal_gland_left', 'adrenal_gland_right', 'aorta', 'bladder', 'colon', 'duodenum', 'esophagus', 'femur_left',
            'femur_right', 'gall_bladder', 'heart', 'hepatic_vessel', 'intestine', 'kidney_left', 'kidney_right', 'liver',
            'lung_left', 'lung_right', 'pancreas', 'portal_vein_and_splenic_vein', 'postcava', 'prostate', 'spleen',
            'stomach', 'thyroid']                    # 25-channel heads
HEAD_ORGANS = {26: ORGAN_CHANNELS, 25: ORGANS25}
PROFILE_FLOOR = 1e-8


# ---------------------------------------------------------------- ranked pool ------------------------------------------
def _rank_structure(n, scales, bins, device):
    """Per scale, the index of each of n ranks into that scale's factor table, and the leaf size of each rank.

    Each scale splits every group of ranks into `bins` near-equal contiguous groups; a group smaller than `bins` gives one
    weight per rank (renormalised over its first entries) and stops splitting.

    Returns:
        codes: list (one per scale reached) of [n] long; leaf: [n] number of ranks sharing each final group.
    """
    i = torch.arange(n, device=device)
    start, size = torch.zeros_like(i), torch.full_like(i, n)
    leaf, active, codes = size.clone(), torch.ones(n, dtype=torch.bool, device=device), []
    for _ in range(scales):
        r = i - start
        j = (torch.div((r + 1) * bins + size - 1, size, rounding_mode='floor') - 1).clamp(0, bins - 1)
        child_start = start + torch.div(j * size, bins, rounding_mode='floor')
        child_end = start + torch.div((j + 1) * size, bins, rounding_mode='floor')
        splits, stops = active & (size >= bins), active & (size < bins)
        index = torch.where(splits, j, r.clamp(0, bins - 1))
        tail = (size - 1).clamp(0, bins - 1)
        codes.append(torch.where(splits, index, torch.where(stops, bins + index * bins + tail,
                                                            torch.full_like(index, bins + bins * bins))))
        leaf = torch.where(splits, child_end - child_start, torch.where(stops, torch.ones_like(i), leaf))
        start = torch.where(splits, child_start, start)
        size = torch.where(splits, child_end - child_start, size)
        active = splits
        if not bool(active.any()):
            break
    return codes, leaf


_STRUCTURE_CACHE = {}


def ranked_score(values, profiles):
    """Rank-weighted mean of each row's values (largest first) under hierarchical rank profiles.

    Args:
        values: [K, n] probabilities; profiles: [K, scales, bins], each scale's profile summing to one.
    Returns:
        [K] scores in [0, 1].
    """
    v = values.float().sort(dim=-1, descending=True).values
    K, n = v.shape
    scales, bins = profiles.shape[-2:]
    w = profiles.float()
    m, factors = n, []                                  # exact splits (n = bins^k * m): a product of small factors
    for s in range(scales):
        if m >= bins:
            if m % bins:
                factors = None
                break
            factors.append(w[:, s])
            m //= bins
        else:
            factors.append(w[:, s, :m] / w[:, s].cumsum(-1)[:, m - 1:m].clamp_min(1e-12))
            m = 1
            break
    if factors is not None:
        if m > 1:
            factors.append(w.new_full((K, m), 1.0 / m))
        out = v
        for factor in reversed(factors):
            out = (out.reshape(K, -1, factor.shape[-1]) * factor[:, None, :]).sum(-1)
        return out.reshape(-1)
    key = (n, scales, bins, str(v.device))
    if key not in _STRUCTURE_CACHE:
        if len(_STRUCTURE_CACHE) >= 4:
            _STRUCTURE_CACHE.pop(next(iter(_STRUCTURE_CACHE)))
        _STRUCTURE_CACHE[key] = _rank_structure(n, scales, bins, v.device)
    codes, leaf = _STRUCTURE_CACHE[key]
    weights = None
    for s, code in enumerate(codes):
        p = w[:, s]
        table = torch.cat([p, (p[:, :, None] / p.cumsum(-1)[:, None, :].clamp_min(1e-12)).flatten(1), p.new_ones(K, 1)], 1)
        factor = table.index_select(-1, code)
        weights = factor if weights is None else weights * factor
    return ((weights / leaf.to(weights.dtype)) * v).sum(-1)


# ---------------------------------------------------------------- head layers ------------------------------------------
class Residual1x1(nn.Module):
    """f = skip(x) + down(GELU(up(x))), 1x1x1 convolutions: [B, 32, ...] -> [B, width, ...]."""

    def __init__(self, in_ch=32, width=128):
        super().__init__()
        self.skip = nn.Conv3d(in_ch, width, 1, bias=False)
        self.up = nn.Conv3d(in_ch, width, 1)
        self.down = nn.Conv3d(width, width, 1)

    def forward(self, x):
        return self.skip(x) + self.down(F.gelu(self.up(x)))


class TextMLP(nn.Module):
    """z = LayerNorm(t + down(GELU(up(t)))), t = proj(e / |e|): [K, 4096] -> [K, dim]."""

    def __init__(self, embed_dim=4096, dim=256, hidden=1024):
        super().__init__()
        self.proj, self.up, self.down = nn.Linear(embed_dim, dim), nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, e):
        e = e.float()
        t = self.proj(e / e.norm(dim=-1, keepdim=True))
        return F.layer_norm(t + self.down(F.gelu(self.up(t))), t.shape[-1:])


class ConvMask(nn.Module):
    """Per-prompt voxel logits: kernel(z) = [w | b], logit[k, v] = w_k . LN(f_v) + b_k."""

    def __init__(self, dim=256, width=128):
        super().__init__()
        self.width = width
        self.kernel = nn.Linear(dim, width + 1)

    @staticmethod
    def features(f):
        """f [C, n] -> channel LayerNorm (no affine) [C, n]."""
        f = f.float()
        mean, var = f.mean(0, keepdim=True), f.var(0, unbiased=False, keepdim=True)
        return (f - mean) * torch.rsqrt(var + 1e-5)

    def forward(self, voxels, z):
        """voxels [C, n] (features()), z [K, dim] -> logits [K, n]."""
        kernel = self.kernel(z.float())
        return kernel[:, :self.width] @ voxels + kernel[:, self.width:]


class TermRankPool(nn.Module):
    """Presence logit of each prompt from its mask probabilities inside M.

    profile = normalized softmax over bins of (sum_e router(z)_e * expert_e + delta(z)); score = ranked_score(p, profile);
    presence logit = gamma(z) * logit(score) + beta(z), gamma = 0.25 + softplus(film_0(z)), beta = film_1(z).
    """

    def __init__(self, dim=256, scales=5, bins=16, experts=4):
        super().__init__()
        self.scales, self.bins = scales, bins
        self.expert_logits = nn.Parameter(torch.zeros(experts, scales, bins))
        self.router, self.delta, self.film = nn.Linear(dim, experts), nn.Linear(dim, scales * bins), nn.Linear(dim, 2)

    def forward(self, probabilities, z):
        """probabilities [K, n], z [K, dim] -> (presence logit [K], ranked score [K])."""
        z = z.float()
        logits = torch.einsum('ke,esn->ksn', self.router(z).softmax(-1), self.expert_logits.float())
        weights = (logits + self.delta(z).reshape(-1, self.scales, self.bins)).softmax(-1)
        repaired = weights.clamp_min(PROFILE_FLOOR)
        weights = torch.where((weights < PROFILE_FLOOR).any(-1, keepdim=True), repaired / repaired.sum(-1, keepdim=True),
                              weights)
        score = ranked_score(probabilities, weights)
        film = self.film(z)
        score = score.clamp(0.0, 1.0)                      # a weighted mean of probabilities; guards rounding above 1
        logit = torch.log(score + 1e-4) - torch.log1p(-score + 1e-4)
        return (0.25 + F.softplus(film[:, 0])) * logit + film[:, 1], score


class DiseaseFoundation(nn.Module):
    """Backbone + residual layer + per-family TextMLP + ConvMask + TermRankPool (checkpoint names: net, residual, text,
    mask, pool). Built from a checkpoint's head_kwargs."""

    def __init__(self, n_organs=26, families=('name', 'snomed', 'radlex'), embed_dim=4096, feat_ch=32, width=128,
                 dim=256, text_hidden=1024, **unused):
        super().__init__()
        self.net = MedFormer(n_organs)
        self.residual = Residual1x1(feat_ch, width)
        self.text = nn.ModuleDict({f: TextMLP(embed_dim, dim, text_hidden) for f in families})
        self.mask = ConvMask(dim, width)
        self.pool = TermRankPool(dim)
        self.width, self.dim = width, dim

    def encode_prompts(self, vectors, families):
        """vectors [K, 4096], families: K family names -> z [K, dim]."""
        z = vectors.new_zeros(vectors.shape[0], self.dim, dtype=torch.float32)
        for family in sorted(set(families)):
            rows = torch.tensor([i for i, f in enumerate(families) if f == family], device=vectors.device)
            z = z.index_copy(0, rows, self.text[family](vectors.index_select(0, rows)))
        return z

    def score_prompts(self, out_features, keep, z, chunk=128, return_masks=False):
        """Presence of K prompts on one crop.

        Args:
            out_features: backbone features [1, 32, D, H, W]; keep: M, [D, H, W] bool; z: [K, dim] (encode_prompts);
            chunk: prompts per call (memory only); return_masks: also return the voxel logits inside M.
        Returns:
            dict(logit [K], score [K] (ranked pool score before FiLM), keep_index [n] flat voxels of M,
                 mask_logits [K, n] or None).
        """
        f = self.residual(out_features)[0].reshape(self.width, -1)
        index = keep.reshape(-1).nonzero(as_tuple=True)[0]
        if index.numel() == 0:                              # empty M: the whole crop (as in training)
            index = torch.arange(f.shape[1], device=f.device)
        voxels = self.mask.features(f.index_select(1, index))
        logits, scores, masks = [], [], []
        for k in range(0, z.shape[0], chunk):
            m = self.mask(voxels, z[k:k + chunk])
            logit, score = self.pool(torch.sigmoid(m), z[k:k + chunk])
            logits.append(logit), scores.append(score)
            if return_masks:
                masks.append(m.half())
        return dict(logit=torch.cat(logits), score=torch.cat(scores), keep_index=index,
                    mask_logits=torch.cat(masks) if return_masks else None)


def load_model(path, device, ema=0.999):
    """DiseaseFoundation with a checkpoint's weights: its EMA of decay `ema` when stored (training checkpoints), else 'model'.

    Returns:
        (model in eval mode on device, keep_mm: the keep-region radius in mm the checkpoint was trained with,
         organs: the names of the backbone's segmentation channels: the checkpoint's 'organs', else by head size).
    """
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    averages = {float(k): v for k, v in (ckpt.get('ema') or {}).items()}
    if ema is not None and float(ema) in averages:
        weights = averages[float(ema)]['model']
    elif ema is not None and averages:
        raise SystemExit(f'{path}: no EMA of decay {ema} (has {sorted(averages)})')
    else:
        weights = ckpt['model']
    kwargs = ckpt['head_kwargs']
    if (kwargs.get('mask'), kwargs.get('pool'), kwargs.get('pool_affine')) != ('conv', 'moe', None):
        raise SystemExit(f'{path}: only the conv mask + MoE pool head is supported')
    n_organs = weights['net.outc.weight'].shape[0]
    organs = list(ckpt.get('organs') or HEAD_ORGANS.get(n_organs) or [])
    if len(organs) != n_organs:
        raise SystemExit(f'{path}: {n_organs} organ channels and no organ list (store it as checkpoint["organs"])')
    model = DiseaseFoundation(n_organs=n_organs, **kwargs)
    model.load_state_dict(weights, strict=True)
    keep_mm = float(ckpt.get('keep_mm', (ckpt.get('recipe') or {}).get('s_keep_mm', 0.0)) or 0.0)
    if keep_mm <= 0:
        raise SystemExit(f'{path}: the checkpoint has no keep-region radius (s_keep_mm)')
    return model.to(device).eval(), keep_mm, organs


# ---------------------------------------------------------------- keep region M ----------------------------------------
def ball(diameter):
    """Binary ball kernel [d, d, d] of odd diameter d (R-Super's create_ball_kernel)."""
    c = torch.arange(diameter, dtype=torch.float32) - (diameter - 1) / 2.0
    d2 = c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2
    return (d2 <= (diameter / 2.0) ** 2).float()


def dilate(mask, kernel):
    """R-Super's dilation: chained radius-3 ball passes (then a radius-1/2 pass) of total radius (kernel - 1) / 2.

    mask [D, H, W] float -> [D, H, W] float in {0, 1}."""
    x, radius = mask[None, None].float(), (kernel - 1) // 2
    passes = [7] * (radius // 3) + ([2 * (radius % 3) + 1] if radius % 3 else [])
    if kernel <= 7:
        passes = [kernel]
    for k in passes:
        x = (F.conv3d(x, ball(k).to(x)[None, None], padding=k // 2) > 0).float()
    return x[0, 0]


def keep_region(organ, spacing, keep_mm, other=None):
    """M: the organ dilated by keep_mm (kernel 2 * round(keep_mm / max spacing) + 1 voxels), minus the other side's organ
    where it is not this organ (paired organs).

    Args:
        organ: [D, H, W] mask of the crop's organ; spacing: crop spacing (z, y, x) in mm; keep_mm: radius in mm;
        other: [D, H, W] mask of the other side's organ, or None.
    Returns:
        [D, H, W] bool.
    """
    kernel = 2 * int(math.floor(keep_mm / max(spacing) + 0.5)) + 1
    keep = dilate(organ.float(), kernel) > 0.5
    if other is not None:
        keep = keep & ~((other > 0.5) & ~(organ > 0.5))
    return keep
