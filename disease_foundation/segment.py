"""Organ segmentation of a whole CT with the model's backbone (used when no organ masks are given)."""
import itertools

import numpy as np
import torch
from scipy.ndimage import label

WINDOW = 128


def _gaussian(size, sigma_scale=0.25):
    """Separable Gaussian importance map [size^3] (sigma = size / 4), max 1, floored at 1e-3."""
    x = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-x ** 2 / (2 * (size * sigma_scale) ** 2))
    w = g[:, None, None] * g[None, :, None] * g[None, None, :]
    return (w / w.max()).clamp_min(1e-3)


def _starts(n, step):
    """Window starts covering [0, n) with the given step, the last window flush with the end."""
    s = list(range(0, max(n - WINDOW, 0) + 1, step))
    return s if s[-1] == n - WINDOW else s + [n - WINDOW]


@torch.no_grad()
def segment(model, organs, image, device, overlap=0.5, min_piece=0.05):
    """Sliding-window organ masks.

    Args:
        model: DiseaseFoundation; organs: its segmentation channel names (load_model); image: [Z, Y, X] float32 normalized CT, every axis >= 128; overlap: window overlap;
        min_piece: connected pieces smaller than this fraction of the channel's largest piece are removed.
    Returns:
        {channel name: [Z, Y, X] bool} for every backbone channel.
    """
    shape = image.shape
    step = int(WINDOW * (1 - overlap))
    weight = _gaussian(WINDOW).to(device)
    x = torch.from_numpy(image).to(device)
    acc = torch.zeros((len(organs),) + shape, dtype=torch.float32, device=device)
    norm = torch.zeros(shape, dtype=torch.float32, device=device)
    for z, y, w in itertools.product(*(_starts(n, step) for n in shape)):
        sl = (slice(z, z + WINDOW), slice(y, y + WINDOW), slice(w, w + WINDOW))
        prob = torch.sigmoid(model.net(x[sl][None, None])['segmentation'][0].float())
        acc[(slice(None),) + sl] += prob * weight
        norm[sl] += weight
    out = {}
    for name, prob in zip(organs, acc):
        m = prob > 0.5 * norm
        if not bool(m.any()):
            out[name] = np.zeros(shape, dtype=bool)
            continue
        zy = m.any(dim=2)
        box = tuple(slice(int(i[0]), int(i[-1]) + 1) for i in
                    (torch.nonzero(zy.any(dim=1)).flatten(), torch.nonzero(zy.any(dim=0)).flatten(),
                     torch.nonzero(m.any(dim=1).any(dim=0)).flatten()))
        sub = m[box].cpu().numpy()
        labels, n = label(sub)
        if n > 1:
            sizes = np.bincount(labels.ravel())[1:]
            sub = np.isin(labels, np.flatnonzero(sizes >= min_piece * sizes.max()) + 1)
        full = np.zeros(shape, dtype=bool)
        full[box] = sub
        out[name] = full
    return out


def dice(a, b):
    """Dice of two bool masks (nan when both are empty)."""
    s = int(a.sum()) + int(b.sum())
    return 2.0 * int((a & b).sum()) / s if s else float('nan')
