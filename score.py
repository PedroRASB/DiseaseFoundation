"""AUROC of disease scores (infer.py --ensemble outputs) against CT labels, with the Table 3 protocol.

    python score.py --pred OUT --labels LABELS.csv --prompts prompts/merlin_test.yaml [--variants V0 V2-pavg] [--out DIR]

LABELS.csv: case, organ, code, label (1 / 0). organ is a region: 'liver', 'gallbladder', 'left kidney', 'right adrenal
gland'... (or the unsided organ with --unsided); code is a disease code of the prompt YAML or one member of a merged
code 'A+B'. Rows not in the file are unknown (neither positive nor negative).

Protocol (defaults = Table 3):
  1. drop organ-removal diseases (names with 'ectomy' / 'resection', 'whipple procedure');
  2. same-name merge: codes of one organ whose YAML name is the same are one disease (positive if any member is
     positive, negative only if every labelled member is negative; score = mean of the members' scores);
  3. keep (case, region) pairs with a prediction and an organ volume >= --min_cm3;
  4. per (region, disease): AUROC (average ranks) if positives >= --min_pos and negatives >= --min_neg;
  5. disease = mean over its regions (left / right), organ = mean over its diseases, overall = mean over organs
     (--mean diseases: over every evaluated disease instead).
The evaluated pairs are fixed by the labels and the first variant's availability, so every variant is scored on them.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from disease_foundation.prompts import load_diseases

KEY = ['case', 'organ', 'code']
base = lambda region: region.replace('left ', '').replace('right ', '')
removal = lambda name: 'ectomy' in name or 'resection' in name or name == 'whipple procedure'


def auroc(y, s):
    """Mann-Whitney AUROC with average ranks for ties. y [n] 0/1, s [n] -> float."""
    y = np.asarray(y)
    r = rankdata(np.asarray(s, dtype=float))
    n1 = int(y.sum())
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def load_predictions(pred_dir, variants, unsided=False):
    """Disease scores of every case (OUT/<case>/diseases.csv) and organ volumes (crops.json).

    Returns:
        scores: DataFrame case, organ (region, or the unsided organ: max over its sides), code (each member of a merged
        code), one column per variant; volume: {(case, region or organ): mm^3}.
    """
    frames, volume, bad_cases = [], {}, []
    for case in sorted(os.listdir(pred_dir)):
        f = os.path.join(pred_dir, case, 'diseases.csv')
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, dtype={'code': str}, keep_default_na=False) if os.path.getsize(f) > 10 else pd.DataFrame()
        if 'region' not in d:                          # a case without any crop of the scored organs
            continue
        missing = [v for v in variants if v not in d]
        if missing:
            raise SystemExit(f'{f}: no column {missing} (run infer.py with --ensemble, and --fits for V4-LR)')
        values = d[variants].apply(pd.to_numeric, errors='coerce')
        if not np.isfinite(values.to_numpy(dtype=float)).all():
            bad_cases.append(case)
        d[variants] = values
        frames.append(d.assign(case=case, organ=d.region)[['case', 'organ', 'code'] + variants])
        for region, v in json.load(open(os.path.join(pred_dir, case, 'crops.json')))['volume_mm3'].items():
            volume[case, region] = v
            volume[case, base(region)] = max(volume.get((case, base(region)), 0.0), v)
    if bad_cases:
        raise SystemExit(f'{len(bad_cases)} case(s) have non-numeric or non-finite scores (rerun them): {" ".join(bad_cases)}')
    s = pd.concat(frames, ignore_index=True)
    if unsided:
        s = s.assign(organ=s.organ.map(base)).groupby(KEY, as_index=False)[variants].max()
    s = s.assign(code=s.code.str.split('+')).explode('code')
    return s, volume


def evaluate(labels, scores, volume, names, variants, min_pos=20, min_neg=1, min_cm3=1.0, mean='organs',
             keep_removal=False):
    """The protocol of the module docstring.

    Args:
        labels: DataFrame case, organ, code, label; scores: load_predictions output; volume: {(case, organ): mm^3};
        names: {(organ, code): disease name} (same-name merge); variants: score columns; keep_removal: skip step 1.
    Returns:
        per_region DataFrame (organ, region, code, n_pos, n_neg, AUROC per variant), per_disease, per_organ, overall
        {variant: mean}.
    """
    m = labels[KEY + ['label']].copy()
    if not keep_removal:
        m = m[[not removal(names.get((base(o), c), '')) for o, c in zip(m.organ, m.code)]]
    groups = {}
    for o, c in set(zip(m.organ.map(base), m.code)):
        groups.setdefault((o, names.get((o, c), c)), set()).add(c)
    merged = {(o, c): '+'.join(sorted(cs)) for (o, _), cs in groups.items() if len(cs) > 1 for c in cs}
    if merged:
        present = set(zip(m.organ, m.code))
        m = m.assign(group=[merged.get((base(o), c), c) for o, c in zip(m.organ, m.code)])
        members = {(o, g): sum((o, c) in present for c in g.split('+')) for o, g in set(zip(m.organ, m.group))}
        a = m.groupby(['case', 'organ', 'group']).label.agg(['max', 'count']).reset_index()
        keep = (a['max'] == 1) | (a['count'] == [members[o, g] for o, g in zip(a.organ, a.group)])
        m = a[keep].assign(label=lambda x: (x['max'] == 1).astype(int)).rename(columns={'group': 'code'})[KEY + ['label']]
        scores = scores.assign(code=[merged.get((base(o), c), c) for o, c in zip(scores.organ, scores.code)])
    scores = scores.groupby(KEY, as_index=False)[variants].mean()
    m = m.merge(scores, on=KEY, how='inner')
    m = m[[volume.get((s, o), 0.0) >= 1000.0 * min_cm3 for s, o in zip(m.case, m.organ)]]
    rows = []
    for (o, c), g in m.groupby(['organ', 'code']):
        n_pos = int(g.label.sum())
        if n_pos >= min_pos and len(g) - n_pos >= max(min_neg, 1):
            rows.append(dict(organ=base(o), region=o, code=c, n_pos=n_pos, n_neg=len(g) - n_pos,
                             **{v: auroc(g.label, g[v]) for v in variants}))
    per_region = pd.DataFrame(rows, columns=['organ', 'region', 'code', 'n_pos', 'n_neg'] + variants)
    per_disease = per_region.groupby(['organ', 'code'], as_index=False).agg(
        regions=('region', ', '.join), n_pos=('n_pos', 'sum'), n_neg=('n_neg', 'sum'), **{v: (v, 'mean') for v in variants})
    per_organ = per_disease.groupby('organ').agg(diseases=('code', 'size'), **{v: (v, 'mean') for v in variants})
    overall = {v: float((per_organ if mean == 'organs' else per_disease)[v].mean()) for v in variants}
    return per_region, per_disease, per_organ, overall


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--pred', required=True, help='infer.py output directory (run with --ensemble)')
    ap.add_argument('--labels', required=True)
    ap.add_argument('--prompts', required=True, help='the prompt YAML used by infer.py (disease names for the merge)')
    ap.add_argument('--variants', nargs='+', default=['V0', 'V2-pavg'])
    ap.add_argument('--organs', nargs='*', help='organs to evaluate (default: all labelled)')
    ap.add_argument('--min_pos', type=int, default=20)
    ap.add_argument('--min_neg', type=int, default=1)
    ap.add_argument('--min_cm3', type=float, default=1.0)
    ap.add_argument('--unsided', action='store_true', help='labels per organ (a paired organ scores max over its sides)')
    ap.add_argument('--mean', choices=['organs', 'diseases'], default='organs')
    ap.add_argument('--keep_removal', action='store_true', help='keep organ-removal diseases (step 1 off)')
    ap.add_argument('--out', help='write per_region.csv, per_disease.csv, per_organ.csv, summary.json here')
    a = ap.parse_args()
    labels = pd.read_csv(a.labels, dtype={'case': str, 'code': str})
    if a.organs:
        labels = labels[labels.organ.map(base).isin(a.organs)]
    names = {(organ.replace('_', ' ').replace('gall bladder', 'gallbladder'), c): d['name'].split(':', 1)[1]
             for organ, ds in load_diseases(a.prompts).items() for d in ds for c in d['code'].split('+')}
    scores, volume = load_predictions(a.pred, a.variants, a.unsided)
    per_region, per_disease, per_organ, overall = evaluate(labels, scores, volume, names, a.variants, a.min_pos,
                                                           a.min_neg, a.min_cm3, a.mean, a.keep_removal)
    print(per_organ.round(4).to_string())
    print(json.dumps(dict(overall=overall, diseases=len(per_disease), cases=int(scores.case.nunique())), indent=1))
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        per_region.to_csv(f'{a.out}/per_region.csv', index=False)
        per_disease.to_csv(f'{a.out}/per_disease.csv', index=False)
        per_organ.to_csv(f'{a.out}/per_organ.csv')
        json.dump(dict(overall=overall, diseases=len(per_disease), args=vars(a)), open(f'{a.out}/summary.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
