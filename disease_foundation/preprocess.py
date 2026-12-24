"""CT preprocessing as in training (no augmentation).

1. Reorient to RAI; resample to 1 x 1 x 1 mm (in-plane B-spline, then nearest along z; masks nearest).
2. Optionally crop to the bounding box of all organ masks, with a margin of 20 voxels in z and 30 in y / x
   (R-Super's CropForeground; 75% of the training CTs were cropped this way).
3. Clip to [-991, 500] HU, z-score over the (cropped) volume, zero-pad every axis to at least 128.
Arrays are (z, y, x).
"""
import math
import os

import numpy as np
import SimpleITK as sitk

HU_RANGE = (-991, 500)
CROP_MARGIN = (20, 30, 30)
MIN_SIZE = 128


def _resample(image, spacing, interp, reference=None):
    """sitk.Resample of `image` onto a grid of `spacing` with its origin and direction (or onto `reference`'s grid)."""
    if reference is None:
        size = [int(round(n * s / t)) for n, s, t in zip(image.GetSize(), image.GetSpacing(), spacing)]
        reference = sitk.Image(size, image.GetPixelIDValue())
        reference.SetSpacing(spacing)
        reference.SetOrigin(image.GetOrigin())
        reference.SetDirection(image.GetDirection())
    else:
        grid = reference
        reference = sitk.Image(grid.GetSize(), image.GetPixelIDValue())
        reference.SetSpacing(grid.GetSpacing())
        reference.SetOrigin(grid.GetOrigin())
        reference.SetDirection(grid.GetDirection())
    return sitk.Resample(image, reference, sitk.Transform(3, sitk.sitkIdentity), interp)


def _rai(image):
    """The image reoriented to RAI (DICOM orientation filter), unchanged if already RAI."""
    if sitk.DICOMOrientImageFilter().GetOrientationFromDirectionCosines(image.GetDirection()) == 'RAI':
        return image
    f = sitk.DICOMOrientImageFilter()
    f.SetDesiredCoordinateOrientation('RAI')
    return f.Execute(image)


def load_ct(ct_path, mask_paths=None):
    """Load a CT and optional binary organ masks and resample them to 1 mm RAI.

    Args:
        ct_path: CT NIfTI. mask_paths: {organ channel name: NIfTI path} on the CT's grid (or any grid: they are
            first resampled onto the CT, nearest neighbour), or None.
    Returns:
        hu: [Z, Y, X] float32 CT at 1 mm (HU, before clipping); masks: {name: [Z, Y, X] bool} (empty without masks);
        info: dict(source_spacing, source_size, shape_1mm).
    """
    ct = sitk.ReadImage(ct_path)
    masks = {}
    for name, path in (mask_paths or {}).items():
        m = sitk.ReadImage(path)
        if (m.GetSize(), m.GetSpacing(), m.GetOrigin(), m.GetDirection()) != \
                (ct.GetSize(), ct.GetSpacing(), ct.GetOrigin(), ct.GetDirection()):
            m = _resample(m, None, sitk.sitkNearestNeighbor, reference=ct)
        masks[name] = _rai(m)
    image = _rai(ct)
    xy = _resample(image, (1., 1., image.GetSpacing()[2]), sitk.sitkBSpline)
    xyz = _resample(xy, (1., 1., 1.), sitk.sitkNearestNeighbor)
    out = {}
    for name, m in masks.items():
        m = _resample(_resample(m, None, sitk.sitkNearestNeighbor, reference=xy), None, sitk.sitkNearestNeighbor,
                      reference=xyz)
        out[name] = sitk.GetArrayFromImage(m) > 0
    hu = sitk.GetArrayFromImage(xyz).astype(np.float32)
    return hu, out, dict(source_spacing=list(ct.GetSpacing()), source_size=list(ct.GetSize()), shape_1mm=list(hu.shape))


def foreground_box(masks, shape, margin=CROP_MARGIN):
    """Bounding box (z0, z1, y0, y1, x0, x1), end-exclusive, of the union of the masks plus `margin`, clipped to the
    volume; the whole volume when every mask is empty."""
    union = np.zeros(shape, dtype=bool)
    for m in masks.values():
        union |= m
    if not union.any():
        return (0, shape[0], 0, shape[1], 0, shape[2])
    box = []
    for axis, pad in enumerate(margin):
        idx = np.where(union.any(axis=tuple(a for a in range(3) if a != axis)))[0]
        box += [max(0, int(idx[0]) - pad), min(shape[axis], int(idx[-1]) + 1 + pad)]
    return tuple(box)


def _pad_widths(shape):
    """Symmetric zero padding that brings every axis to at least MIN_SIZE (R-Super's pad: ceil of half the gap)."""
    return [(0, 0) if n >= MIN_SIZE else (int(math.ceil((MIN_SIZE - n) / 2)),) * 2 for n in shape]


def normalize(hu, masks, box):
    """Crop to `box`, clip, z-score, pad.

    Args:
        hu: [Z, Y, X] float32 HU at 1 mm; masks: {name: [Z, Y, X] bool}; box: (z0, z1, y0, y1, x0, x1).
    Returns:
        image [Z', Y', X'] float32 (normalized, padded), masks {name: [Z', Y', X'] bool}, pad widths [(before, after)] * 3.
    """
    z0, z1, y0, y1, x0, x1 = box
    img = np.clip(hu[z0:z1, y0:y1, x0:x1], *HU_RANGE)
    mean, std = np.mean(img), np.std(img)
    img = (img - mean) / (std if std != 0 else 1.0)
    pad = _pad_widths(img.shape)
    img = np.pad(img, pad).astype(np.float32)
    masks = {k: np.pad(m[z0:z1, y0:y1, x0:x1], pad) for k, m in masks.items()}
    return img, masks, pad


def mask_paths_from_dir(directory, names):
    """{name: path} of the `<name>.nii.gz` files present in `directory` (AbdomenAtlas layout)."""
    return {n: os.path.join(directory, n + '.nii.gz') for n in names if os.path.exists(os.path.join(directory, n + '.nii.gz'))}
