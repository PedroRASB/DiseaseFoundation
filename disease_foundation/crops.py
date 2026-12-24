"""Organ crops of 128^3 voxels, built as the training loader builds its organ crops (test mode: deterministic).

Per organ leaf (one side of a paired organ, or the organ):
  1. If the leaf fits a 128^3 box (1-voxel margin) it is cropped at 1 mm, centred.
  2. If not, the loader's auto-resample: when its largest connected piece (after a 3-step opening) fits and holds
     >= 85% of its voxels, the 1 mm crop is centred on that piece; otherwise a window holding the whole organ (pieces
     >= 1% of its voxels) is shrunk isotropically (factor <= 3, organ <= 85% of the crop) onto 168^3, then centre-cropped.
  3. A leaf that still does not fit is "refused"; its organ then also gets deterministic tiles of every leaf at the
     resampled spacing (the evaluation's repair step), each tile a 128^3 view.
Random choices (window placement) are seeded by sha256(case/leaf[/tile]), so crops depend on the case id.
"""
import hashlib
import itertools
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation, binary_erosion, label

CROP = (128, 128, 128)
FIT, MAX_FACTOR, CC_SHARE = 0.85, 3.0, 0.85
LEAVES = {'adrenal_gland': ['adrenal_gland_left', 'adrenal_gland_right'], 'kidney': ['kidney_left', 'kidney_right'],
          'lung': ['lung_left', 'lung_right'], 'gallbladder': ['gall_bladder']}


def leaves(organ):
    """The mask channels (leaves) of an organ: its two sides for paired organs, else the organ itself."""
    return LEAVES.get(organ, [organ])


def seed_of(text):
    """The 32-bit seed sha256(text)[:8]."""
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def _extent(m):
    """First and last nonzero index per axis of a [D, H, W] tensor or array, or None if empty."""
    a = m.numpy() if torch.is_tensor(m) else m
    a = a if a.dtype == bool else a != 0
    zy = a.any(axis=2)
    out = []
    for proj in (zy.any(axis=1), zy.any(axis=0), a.any(axis=1).any(axis=0)):
        idx = np.flatnonzero(proj)
        if idx.size == 0:
            return None
        out.append((int(idx[0]), int(idx[-1])))
    return tuple(out)


def _bbox(extent, dims, offset=(0, 0, 0)):
    """Inclusive box of an extent with a 1-voxel margin, clipped to dims."""
    if extent is None:
        return None
    return tuple((max(extent[a][0] + offset[a] - 1, 0), min(extent[a][1] + offset[a] + 1, dims[a] - 1)) for a in range(3))


def _fits(box, size=CROP):
    return all(box[a][1] - box[a][0] + 1 <= size[a] for a in range(3))


def denoise(mask, iterations=3):
    """Opening (erosions then dilations, AND the mask) and the largest 6-connected component: bool numpy [D, H, W]."""
    m = mask.cpu().numpy().astype(bool) if torch.is_tensor(mask) else mask.astype(bool)
    final = binary_dilation(binary_erosion(m, iterations=iterations), iterations=iterations) & m
    labels, n = label(final)
    if n > 1:
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        final = labels == np.argmax(counts)
    return final


def denoise_in_box(mask):
    """denoise() computed on the mask's box + 8 voxels (identical to the whole-volume result, much faster).
    mask [D, H, W] tensor -> bool tensor of the same shape."""
    ext = _extent(mask)
    out = torch.zeros(tuple(mask.shape), dtype=torch.bool)
    if ext is None:
        return out
    sub = tuple(slice(max(e[0] - 8, 0), min(e[1] + 9, n)) for e, n in zip(ext, mask.shape))
    out[sub] = torch.from_numpy(denoise(mask[sub]))
    return out


def resample_window(ct, lab, masks, box, out_size, factor, rng):
    """Cut a window containing `box` (inclusive, source grid) and shrink it onto `out_size`.

    Args:
        ct: [1, 1, D, H, W] float image (area-averaged); lab: [1, 1, D, H, W] label (nearest); masks: list of masks
        like lab; box: ((z0, z1), (y0, y1), (x0, x1)); factor: source voxels per output voxel (>= 1); rng: RandomState
        choosing the window start among those that keep the box (and, if possible, the window) inside the volume.
    Returns:
        (ct, lab, masks, spacing (z, y, x) mm); outside the volume reads 0.
    """
    dims = tuple(int(s) for s in ct.shape[-3:])
    starts, lengths, idx, valid = [], [], [], []
    for ax in range(3):
        o = int(out_size[ax])
        length = max(o, int(math.ceil(float(factor) * o - 1e-9)))
        lo, hi = int(box[ax][0]), int(box[ax][1])
        if hi - lo + 1 > length:
            raise ValueError(f'resample_window: box extent {hi - lo + 1} > window {length} on axis {ax}')
        a, b = max(hi - length + 1, 0), min(lo, dims[ax] - length)
        start = int(rng.randint(a, b + 1)) if a <= b else int(rng.randint(hi - length + 1, lo + 1))
        centres = start + np.floor((np.arange(o) + 0.5) * (length / o)).astype(np.int64)
        starts.append(start), lengths.append(length)
        idx.append(np.clip(centres, 0, dims[ax] - 1)), valid.append((centres >= 0) & (centres < dims[ax]))

    def gather(t):
        g = t[..., torch.as_tensor(idx[0])[:, None, None], torch.as_tensor(idx[1])[None, :, None],
              torch.as_tensor(idx[2])[None, None, :]]
        ok = (torch.as_tensor(valid[0])[:, None, None] & torch.as_tensor(valid[1])[None, :, None]
              & torch.as_tensor(valid[2])[None, None, :])
        if not bool(ok.all()):
            g = g * ok.to(g.dtype) if g.dtype != torch.bool else (g & ok)
        return g.contiguous()

    win = torch.zeros(ct.shape[:-3] + tuple(lengths), dtype=torch.float32)
    src = tuple(slice(max(starts[a], 0), min(starts[a] + lengths[a], dims[a])) for a in range(3))
    dst = tuple(slice(s.start - starts[a], s.stop - starts[a]) for a, s in enumerate(src))
    win[(..., *dst)] = ct[(..., *src)].float()
    image = F.adaptive_avg_pool3d(win.reshape((-1, 1) + tuple(lengths)), tuple(out_size)).reshape(
        ct.shape[:-3] + tuple(out_size))
    spacing = tuple(float(lengths[a]) / float(out_size[a]) for a in range(3))
    return image, gather(lab), [gather(m) for m in masks], spacing


def auto_resample(ct, lab, fg, rng):
    """The loader's auto-resample decision for an organ that does not fit at 1 mm.

    Args:
        ct [1, 1, D, H, W] float; lab [1, 1, D, H, W] uint8 leaf mask; fg [1, 1, D, H, W] bool leaf mask; rng.
    Returns:
        None (crop at 1 mm), 'refuse' (cannot be shrunk enough), or (ct, lab, fg, spacing) on a 168^3 grid.
    """
    fg3 = fg[0, 0]
    dims = tuple(int(x) for x in fg3.shape)
    box = _bbox(_extent(fg3), dims)
    if box is None or _fits(box):
        return None
    ext = _extent(fg3)
    opened = denoise_in_box(fg3)
    box = _bbox(_extent(opened), dims)
    if box is None:
        return None
    share = int(opened.sum()) / int(np.count_nonzero(fg3.numpy()))
    vetoed = False
    if _fits(box):
        if share >= CC_SHARE:
            return None
        vetoed = True
    sub = tuple(slice(ext[a][0], ext[a][1] + 1) for a in range(3))   # pieces holding >= 1% of the organ
    labels, n = label((fg3[sub] != 0).cpu().numpy())
    kept = None
    if n:
        sizes = np.bincount(labels.ravel())[1:]
        kept_sub = np.isin(labels, np.flatnonzero(sizes >= 0.01 * sizes.sum()) + 1)
        kept = torch.zeros(dims, dtype=torch.bool)
        kept[sub] = torch.from_numpy(kept_sub)
        whole = _bbox(_extent(torch.from_numpy(kept_sub)), dims, tuple(ext[a][0] for a in range(3)))
        box = tuple((min(box[a][0], whole[a][0]), max(box[a][1], whole[a][1])) for a in range(3))
    factor = max(1.0, max((box[a][1] - box[a][0] + 1) / (FIT * CROP[a]) for a in range(3)))
    if factor > MAX_FACTOR:
        return 'refuse' if vetoed else None
    fg_kept = fg * kept.reshape(fg.shape).to(fg.dtype) if kept is not None else fg
    image, lab_r, (fg_r,), spacing = resample_window(ct, lab, [fg_kept], box, tuple(c + 40 for c in CROP), factor, rng)
    return image, lab_r, fg_r, spacing


def crop_foreground(ct, lab, fg):
    """The centred 128^3 crop containing fg's box (1-voxel margin); if the box is too large, that of fg's opened largest
    piece. Returns (image crop, label crop) or an error string."""
    label3 = fg[0, 0].clone()
    D, H, W = ct.shape[-3:]
    if torch.count_nonzero(label3) == 0:
        return 'zero mask in input'
    if any(c > s for c, s in zip(CROP, (D, H, W))):
        return 'requesting crop larger than the CT'
    box = _bbox(_extent(label3), (D, H, W))
    if not _fits(box):
        label3 = denoise_in_box(label3)
        if torch.count_nonzero(label3) == 0:
            return 'zero mask 2'
        box = _bbox(_extent(label3), (D, H, W))
        if not _fits(box):
            return 'mask does not fit crop size'
    start = []
    for (lo, hi), n, c in zip(box, (D, H, W), CROP):
        low, high = max(hi - (c - 1), 0), min(lo, n - c)
        if low > high:
            return 'mask does not fit crop size'
        start.append((low + high) // 2)
    sl = (..., *(slice(s, s + c) for s, c in zip(start, CROP)))
    inside = torch.count_nonzero(label3[sl[1:]])
    total = torch.count_nonzero(label3)
    if inside == 0 or inside >= total * 1.5 or inside <= total * 0.5:
        raise ValueError('zero mask after crop')
    return ct[sl], lab[sl]


def _record(organ, leaf, image, mask, spacing, seed, **extra):
    return dict(organ=organ, leaf=leaf, image=image, organ_mask=mask, spacing=[float(s) for s in spacing],
                voxels=int(mask.sum()), seed=seed, **extra)


def _tiles(case, organ, leaf, raw, ct):
    """Deterministic resampled tiles covering a leaf that cannot be cropped whole (the evaluation's repair step)."""
    lab = torch.from_numpy(raw.copy()).reshape(1, 1, *raw.shape).to(torch.uint8)
    coords = np.where(raw)
    lo, hi = [int(x.min()) for x in coords], [int(x.max()) for x in coords]
    factor = min(3., max(1.0, max((b - a + 1) / (FIT * c) for a, b, c in zip(lo, hi, CROP))))
    width = int(np.ceil(128 * factor))
    starts = []
    for a, b in zip(lo, hi):
        values = list(range(a, max(a + 1, b - width + 2), max(1, int(width * .75))))
        if max(a, b - width + 1) not in values:
            values.append(max(a, b - width + 1))
        starts.append(sorted(set(values)))
    out, tile = [], 0
    for start in itertools.product(*starts):
        end = [min(raw.shape[i], start[i] + width) for i in range(3)]
        sub = raw[tuple(slice(start[i], end[i]) for i in range(3))]
        if not sub.any():
            continue
        zz = np.where(sub)
        box = tuple((start[i] + int(zz[i].min()), start[i] + int(zz[i].max())) for i in range(3))
        seed = seed_of(f'{case}/{leaf}/{tile}')
        image, m, _, spacing = resample_window(ct, lab, [], box, CROP, factor, np.random.RandomState(seed))
        if not m.any():                              # the window missed the leaf: 1 mm crop at its first voxel
            voxel = tuple(start[i] + int(zz[i][0]) for i in range(3))
            image, m, _, spacing = resample_window(ct, lab, [], tuple((v, v) for v in voxel), CROP, 1.,
                                                      np.random.RandomState(seed))
        out.append(_record(organ, leaf, image.reshape(CROP).float().numpy(), m.reshape(CROP).bool().numpy(), spacing,
                           seed, tile=tile))
        tile += 1
    return out


def organ_crops(case, image, masks, organs):
    """All crops of the requested organs.

    Args:
        case: case id (seeds the window placement); image: [D, H, W] float32 normalized CT (>= 128 per axis);
        masks: {leaf: [D, H, W] bool}; organs: organ names (crops.leaves gives their leaves).
    Returns:
        (crops, issues): crops = list of dict(organ, leaf, image [128^3] float32, organ_mask [128^3] bool, spacing,
        voxels, seed[, tile]); issues = list of dict(organ[, leaf], error) for organs without any crop.
    """
    ct = torch.from_numpy(image).reshape(1, 1, *image.shape)
    crops, issues = [], []
    for organ in organs:
        made = False
        for leaf in leaves(organ):
            raw = masks.get(leaf)
            if raw is None or not raw.any():
                continue
            seed = seed_of(f'{case}/{leaf}')
            mask = torch.from_numpy(raw.copy()).reshape(1, 1, *image.shape)
            lab = mask.to(torch.uint8)
            rs = auto_resample(ct, lab, mask, np.random.RandomState(seed))
            if isinstance(rs, str):
                issues.append(dict(organ=organ, leaf=leaf, error=rs))
                continue
            ci, cl, cm, spacing = (ct, lab, mask, (1., 1., 1.)) if rs is None else rs
            cropped = crop_foreground(ci, cl, cm)
            if isinstance(cropped, str):
                issues.append(dict(organ=organ, leaf=leaf, error=cropped))
                continue
            crops.append(_record(organ, leaf, cropped[0].reshape(CROP).float().contiguous().numpy(),
                                 cropped[1].reshape(CROP).bool().numpy(), spacing, seed))
            made = True
        if any(i['organ'] == organ and 'leaf' in i for i in issues):
            for leaf in leaves(organ):                   # repair: tiles of every nonempty leaf of the organ
                if masks.get(leaf) is not None and masks[leaf].any():
                    crops += _tiles(case, organ, leaf, masks[leaf], ct)
                    made = True
            if made:
                issues = [i for i in issues if i['organ'] != organ]
        if not made:
            issues.append(dict(organ=organ, error='no usable organ mask'))
    return crops, issues
