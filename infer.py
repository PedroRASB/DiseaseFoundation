"""Disease Foundation disease presence from a CT: organ crops -> one backbone pass per crop -> every prompt of the organ.

    python infer.py --ckpt MODEL.pt --bank prompt_bank.npz --ct CT.nii.gz [--masks MASK_DIR] --out OUT
    python infer.py --ckpt MODEL.pt --bank prompt_bank.npz --list CASES.tsv --out OUT      (many CTs, one model load)

CASES.tsv: one CT per line, tab-separated: case_id, CT path[, mask directory[, normalisation box: 'crop' (organ box,
default), 'full' or 'z0,z1,y0,y1,x0,x1']]. MASK_DIR holds one binary NIfTI per
organ channel, named <channel>.nii.gz (model.ORGAN_CHANNELS, e.g. kidney_left.nii.gz). Without masks the organs are
segmented by the model (sliding window). Outputs per case in OUT/<case_id>/ (README.md, "Outputs").
"""
import argparse
import collections
import csv
import itertools
import json
import multiprocessing
import os
import shutil
import socket
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from disease_foundation.crops import leaves, organ_crops
from disease_foundation.model import ORGAN_CHANNELS, keep_region, load_model
from disease_foundation.preprocess import foreground_box, load_ct, mask_paths_from_dir, normalize
from disease_foundation.prompts import PromptBank, embed_missing, ensemble, load_diseases, load_fits, organ_prompts
from disease_foundation.segment import dice, segment

HERE = os.path.dirname(os.path.abspath(__file__))
SIDED = {'kidney_left': 'left kidney', 'kidney_right': 'right kidney', 'adrenal_gland_left': 'left adrenal gland',
         'adrenal_gland_right': 'right adrenal gland', 'lung_left': 'left lung', 'lung_right': 'right lung'}


def other_side(leaf):
    """'kidney_left' -> 'kidney_right' (and back); None for an unpaired organ."""
    for a, b in (('_left', '_right'), ('_right', '_left')):
        if leaf.endswith(a):
            return leaf[:-len(a)] + b
    return None


def region(leaf):
    """The scoring name of a leaf: 'left kidney', 'gallbladder', 'adrenal gland' style."""
    return SIDED.get(leaf, leaf.replace('gall_bladder', 'gallbladder').replace('_', ' '))


@torch.no_grad()
def score_crops(model, keep_mm, organs, crops, prompt_z, device, chunk, out_dir=None, save_features=False, save_masks=False):
    """Presence logits of every prompt of each crop's organ.

    Args:
        crops: organ_crops output; prompt_z: {organ: (prompt list, z [K, dim])}; keep_mm: the keep-region radius;
        organs: the backbone's segmentation channel names (the other side of a paired organ is read from them).
    Returns:
        list (one per crop) of dict(logit [K] float32, score [K] float32), aligned with prompt_z[organ][0].
    """
    results = []
    for i, c in enumerate(crops):
        for attempt in range(3):                    # a rare transient non-finite GPU result is recomputed (README)
            image = torch.from_numpy(c['image'])[None, None].to(device)
            organ = torch.from_numpy(c['organ_mask']).to(device).float()
            out = model.net(image)
            other = None
            if other_side(c['leaf']):              # paired organ: remove the other side (the backbone's segmentation)
                ch = organs.index(other_side(c['leaf']))
                other = (torch.sigmoid(out['segmentation'][0, ch].float()) > 0.5).float()
            keep = keep_region(organ, c['spacing'], keep_mm, other)
            r = model.score_prompts(out['out_features'], keep, prompt_z[c['organ']][1], chunk, return_masks=save_masks)
            if bool(torch.isfinite(r['logit']).all()):
                break
            print(f"[infer] crop {i} ({c['leaf']}): {int((~torch.isfinite(r['logit'])).sum())} non-finite logits, "
                  f"recomputing (attempt {attempt + 2} of 3)", flush=True)
            c['recomputed'] = attempt + 1
        else:
            raise RuntimeError(f"crop {i} ({c['leaf']}): non-finite logits after 3 attempts")
        results.append(dict(logit=r['logit'].float().cpu().numpy(), score=r['score'].float().cpu().numpy()))
        if save_features:
            os.makedirs(f'{out_dir}/features', exist_ok=True)
            np.save(f'{out_dir}/features/crop{i}.npy', out['out_features'][0].half().cpu().numpy())
        if save_masks:
            os.makedirs(f'{out_dir}/masks', exist_ok=True)
            np.savez_compressed(f'{out_dir}/masks/crop{i}.npz', keep_index=r['keep_index'].cpu().numpy().astype(np.int32),
                                masks=np.packbits((r['mask_logits'] > 0).cpu().numpy(), axis=1), n=r['keep_index'].numel())
    return results


def write_case(out_dir, case, crops, issues, results, prompt_z, diseases, fits, extra):
    """Write prompt_scores.csv, crop_logits.npz, crops.json and (with diseases) diseases.csv for one case."""
    os.makedirs(out_dir, exist_ok=True)
    leaf_rows, by_leaf = [], {}
    for c, r in zip(crops, results):
        by_leaf.setdefault((c['organ'], c['leaf']), []).append(r)
    pooled = {}
    for (organ, leaf), rs in by_leaf.items():
        logit = np.max([r['logit'] for r in rs], 0)                  # max over the leaf's crops (tiles)
        pooled[organ, leaf] = logit
        for p, x in zip(prompt_z[organ][0], logit):
            leaf_rows.append([organ, region(leaf), p, f'{x:.6g}', f'{1 / (1 + np.exp(-x)):.6g}'])
    with open(f'{out_dir}/prompt_scores.csv', 'w', newline='') as f:
        csv.writer(f).writerows([['organ', 'region', 'prompt', 'logit', 'prob']] + leaf_rows)
    np.savez_compressed(f'{out_dir}/crop_logits.npz', **{f'crop{i}': r['logit'] for i, r in enumerate(results)},
                        **{f'crop{i}_pool_score': r['score'] for i, r in enumerate(results)},
                        **{f'prompts:{o}': np.array(p) for o, (p, _) in prompt_z.items()})
    volume = {}
    for c in crops:                                                  # organ volume: max over crops of voxels * s^3
        key = region(c['leaf'])
        volume[key] = max(volume.get(key, 0.0), c['voxels'] * c['spacing'][0] ** 3)
    json.dump(dict(case=case, crops=[{k: v for k, v in c.items() if k not in ('image', 'organ_mask')} | dict(region=region(c['leaf']))
                                     for c in crops], issues=issues, volume_mm3=volume, **extra),
              open(f'{out_dir}/crops.json', 'w'), indent=1)
    if diseases is None:
        return
    rows = []
    for (organ, leaf), logit in pooled.items():
        index = {p: x for p, x in zip(prompt_z[organ][0], logit)}
        for d in diseases[organ]:
            if d['name'] not in index:
                continue
            s = ensemble(d, {p: np.array([x]) for p, x in index.items()}, fits(organ, d['code']) if fits else None)
            # score: the Disease Foundation score (logit) = the prompt ensemble V4-LR with --fits, else the name prompt V0
            rows.append(dict(organ=organ, region=region(leaf), code=d['code'], disease=d['disease'],
                             score=float(s.get('V4-LR', s['V0'])[0]), **{k: float(v[0]) for k, v in s.items()}))
    with open(f'{out_dir}/diseases.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ['organ'])
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', required=True, help='model checkpoint (training checkpoint with EMA, or exported weights)')
    ap.add_argument('--ema', type=float, default=0.999, help='EMA decay to load when the checkpoint stores averages')
    ap.add_argument('--bank', required=True, help='prompt vector bank (.npz)')
    ap.add_argument('--prompts', default=f'{HERE}/prompts/merlin_test.yaml', help='prompt YAML (organ -> diseases)')
    ap.add_argument('--organs', nargs='*', help='organs to score (default: every organ of the YAML)')
    ap.add_argument('--ct'), ap.add_argument('--masks'), ap.add_argument('--case_id')
    ap.add_argument('--list', help='TSV: case_id, CT path[, mask directory[, normalisation box]] per line (docstring)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--chunk', type=int, default=128, help='prompts per head call (memory only)')
    ap.add_argument('--tf32', action='store_true', help='allow TF32 convolutions / matmuls (faster on Ampere+, ~0.01 logit noise)')
    ap.add_argument('--no_foreground_crop', action='store_true',
                    help='normalise the whole CT instead of the organ bounding box (+ 20 / 30 / 30 voxels)')
    ap.add_argument('--ensemble', action='store_true', help='write diseases.csv (score; V0, V2-pavg; V4-LR / L-class with --fits)')
    ap.add_argument('--fits', help='fitted combiner parameters (JSON, README.md)')
    ap.add_argument('--save_features', action='store_true', help='backbone feature maps per crop (float16)')
    ap.add_argument('--save_masks', action='store_true', help='per-prompt binary masks per crop (logit > 0 inside M)')
    ap.add_argument('--embed_model', help='Qwen3-Embedding-8B path: encode name prompts missing from the bank')
    ap.add_argument('--gt_masks', action='store_true',
                    help='with --list: column 3 is a ground-truth mask dir used only for Dice; organs are segmented')
    ap.add_argument('--segment_missing', action='store_true',
                    help='with masks: segment the requested organs whose masks are empty or absent (model segmentation)')
    ap.add_argument('--workers', type=int, default=0, help='CPU processes loading / cropping the next CTs (0: inline)')
    ap.add_argument('--claims', help='shared folder for work sharing between lanes / nodes (each case is run once)')
    ap.add_argument('--stale_hours', type=float, default=3.0, help='retake a claim older than this without a result')
    a = ap.parse_args()

    device = torch.device(a.device)
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = a.tf32   # default: full fp32, as evaluated
    model, keep_mm, head_organs = load_model(a.ckpt, device, a.ema)
    diseases = load_diseases(a.prompts)
    organs = a.organs or list(diseases)
    bank = PromptBank(a.bank)
    prompt_z = {}
    for organ in organs:
        prompts = organ_prompts(diseases[organ])
        missing = embed_missing(bank, prompts, a.embed_model) if a.embed_model else [p for p in prompts if p not in bank]
        if missing:
            print(f'[infer] {organ}: {len(missing)} prompts without a vector are skipped, e.g. {missing[:3]}', flush=True)
        prompts = [p for p in prompts if p in bank]
        vectors, families = bank(prompts, device)
        with torch.no_grad():
            prompt_z[organ] = (prompts, model.encode_prompts(vectors, families))
    fits = load_fits(a.fits) if a.fits else None
    if a.list:
        cases = [l.rstrip('\n').split('\t') for l in open(a.list) if l.strip()]
    else:
        case = a.case_id or (os.path.basename(os.path.dirname(os.path.abspath(a.ct))) if os.path.basename(a.ct) == 'ct.nii.gz'
                             else os.path.basename(a.ct).split('.nii')[0])
        cases = [[case, a.ct] + ([a.masks] if a.masks else [])]
    cases = [r for r in cases if not os.path.exists(os.path.join(a.out, r[0], 'crops.json'))]
    job = lambda r: (r[0], r[1], r[2] if len(r) > 2 and r[2] and not a.gt_masks else None, r[2] if a.gt_masks else None,
                     organs, box_spec(r[3]) if len(r) > 3 else not a.no_foreground_crop)
    claims = Claims(a.claims, a.stale_hours) if a.claims else None
    jobs = (job(r) for r in cases if claims is None or claims.take(r[0]))
    pool = ProcessPoolExecutor(a.workers, mp_context=multiprocessing.get_context('spawn')) if a.workers else None
    pending = collections.deque((j[0], pool.submit(prepare, *j)) for j in itertools.islice(jobs, 2 * a.workers)) if pool else None
    while True:
        if pool:
            if not pending:
                break
            case, future = pending.popleft()
            nxt = next(jobs, None)
            if nxt is not None:
                pending.append((nxt[0], pool.submit(prepare, *nxt)))
        else:
            nxt = next(jobs, None)
            if nxt is None:
                break
            case = nxt[0]
        try:
            p = future.result() if pool else prepare(*nxt)
            run_case(a, model, keep_mm, head_organs, device, prompt_z, diseases, fits, organs, p)
        except Exception as e:                           # one bad CT must not stop the lane
            print(f'[infer] {case}: FAILED {type(e).__name__}: {e}', flush=True)
            if claims:
                claims.release(case)
            continue
        if claims:
            claims.done(case)


class Claims:
    """Work sharing between lanes and nodes through a shared folder: a lane processes a case only if it can create
    DIR/<case>.claim (atomic mkdir); DIR/<case>.done marks it finished. A claim older than `stale_hours` without .done
    (its lane died) is taken over."""

    def __init__(self, folder, stale_hours):
        os.makedirs(folder, exist_ok=True)
        self.folder, self.stale = folder, stale_hours * 3600

    def take(self, case):
        path = os.path.join(self.folder, case + '.claim')
        if os.path.exists(os.path.join(self.folder, case + '.done')):
            return False
        try:
            os.mkdir(path)
        except FileExistsError:
            if time.time() - os.path.getmtime(path) < self.stale:
                return False
            os.utime(path)                               # stale: take it over
        with open(os.path.join(path, 'owner'), 'w') as f:
            f.write(f'{socket.gethostname()} pid {os.getpid()} {time.strftime("%FT%T")}\n')
        return True

    def release(self, case):
        shutil.rmtree(os.path.join(self.folder, case + '.claim'), ignore_errors=True)

    def done(self, case):
        open(os.path.join(self.folder, case + '.done'), 'w').close()


def prepare(case, ct_path, mask_dir, gt_dir, organs, foreground_crop):
    """CPU part of a case: load and resample the CT (and masks); with masks, also normalise and build the crops.
    Returns a dict consumed by run_case."""
    t0 = time.time()
    hu, masks, info = load_ct(ct_path, mask_paths_from_dir(mask_dir or gt_dir, ORGAN_CHANNELS) if mask_dir or gt_dir else None)
    gt, masks = (masks, {}) if gt_dir else (None, masks)
    p = dict(case=case, hu=hu, masks=masks, gt=gt, info=info, foreground_crop=foreground_crop, load=time.time() - t0)
    if masks:
        t1 = time.time()
        p.update(crop_case(case, hu, masks, organs, foreground_crop))
        p['crop'] = time.time() - t1
    return p


def box_spec(text):
    """TSV column 4: 'crop' -> True (organ box), 'full' -> False (whole CT), 'z0,z1,y0,y1,x0,x1' -> that box."""
    return text != 'full' if text in ('crop', 'full') else tuple(int(v) for v in text.split(','))


def crop_case(case, hu, masks, organs, foreground_crop):
    """Normalise (organ box, whole CT, or a given box (z0, z1, y0, y1, x0, x1)) and build the organ crops
    -> dict(box, crops, issues)."""
    if isinstance(foreground_crop, tuple):
        box = foreground_crop
    else:
        box = foreground_box(masks, hu.shape) if foreground_crop else (0, hu.shape[0], 0, hu.shape[1], 0, hu.shape[2])
    image, masks, _ = normalize(hu, masks, box)
    crops, issues = organ_crops(case, image, masks, organs)
    return dict(box=list(box), crops=crops, issues=issues)


def run_case(a, model, keep_mm, head_organs, device, prompt_z, diseases, fits, organs, p):
    """GPU part of a case (segmentation when there were no masks, prompt scoring) and its outputs."""
    case, out_dir = p['case'], os.path.join(a.out, p['case'])
    extra = dict(info=p['info'], mask_source='given' if p['masks'] else 'segmented')
    sync = lambda: torch.cuda.synchronize() if device.type == 'cuda' else None
    sync()
    t1 = time.time()
    if not p['masks']:                                   # segment the organs on the whole (normalised) CT
        hu = p['hu']
        full, _, pad = normalize(hu, {}, (0, hu.shape[0], 0, hu.shape[1], 0, hu.shape[2]))
        seg = segment(model, head_organs, full, device)
        unpad = tuple(slice(b, n - e) for (b, e), n in zip(pad, full.shape))
        masks = {k: m[unpad] for k, m in seg.items()}
        sync()
        extra['segmentation_seconds'] = round(time.time() - t1, 2)
        if p['gt'] is not None:
            extra['dice'] = {k: dice(masks[k], p['gt'][k]) for k in p['gt'] if k in masks and (p['gt'][k].any() or masks[k].any())}
        t2 = time.time()
        p.update(crop_case(case, hu, masks, organs, p['foreground_crop']))
        p['crop'] = time.time() - t2
    missing = sorted({i['organ'] for i in p['issues'] if i.get('error') == 'no usable organ mask'})
    if a.segment_missing and missing and p['masks']:  # organs with empty / absent masks: the model's own segmentation
        t2 = time.time()
        image, _, _ = normalize(p['hu'], {}, p['box'])
        seg = segment(model, head_organs, image, device)
        crops, issues = organ_crops(case, image, {k: seg[k] for o in missing for k in leaves(o) if k in seg}, missing)
        p['crops'] += [dict(c, mask='segmented') for c in crops]
        p['issues'] = [i for i in p['issues'] if i['organ'] not in missing] + issues
        sync()
        extra.update(segmented_organs=missing, segmentation_seconds=round(time.time() - t2, 2))
    t3 = time.time()
    results = score_crops(model, keep_mm, head_organs, p['crops'], prompt_z, device, a.chunk, out_dir, a.save_features, a.save_masks)
    sync()
    t4 = time.time()
    extra.update(box=p['box'], seconds=dict(load=round(p['load'], 2), crops=round(p['crop'], 2),
                                            gpu=round(t4 - t3 + extra.get('segmentation_seconds', 0), 2)))
    write_case(out_dir, case, p['crops'], p['issues'], results, prompt_z, diseases if a.ensemble else None, fits, extra)
    print(f"[infer] {case}: {len(p['crops'])} crops; seconds load {p['load']:.1f}, crops {p['crop']:.1f}, "
          f"gpu {extra['seconds']['gpu']:.1f} (segmentation {extra.get('segmentation_seconds', 0):.1f})", flush=True)


if __name__ == '__main__':
    main()
