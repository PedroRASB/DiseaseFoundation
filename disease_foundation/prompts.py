"""Prompt lists (YAML), their text vectors (prompt bank) and prompt ensembling.

A prompt is "family:value" with family name / snomed / radlex; a bare string is a name prompt. Per disease the YAML gives
its single prompt `name` and, for ensembling, `synonyms` (name prompts), `snomed` and `radlex` concept ids and
`descendants` (SNOMED descendant concept -> its prompts). Groups used by the ensembles:
  S = name + synonyms + snomed      D = descendant prompts not in S      R = radlex prompts not in S or D
"""
import json
from collections import OrderedDict

import numpy as np
import torch
import yaml

EPS = 1e-6


def tag(prompt, family='name'):
    """'liver lesion' -> 'name:liver lesion'; 'snomed:123' unchanged; normalised to lowercase single spaces for names."""
    p = str(prompt)
    fam, _, value = p.partition(':') if p.split(':', 1)[0] in ('name', 'snomed', 'radlex') else (family, ':', p)
    if fam == 'name':
        value = ' '.join(value.strip().lower().split())
    return f'{fam}:{value}'


def load_diseases(path):
    """{organ: [disease dict(code, name, groups={S, D, R, desc}, prompts)]} from a prompt YAML (format: README.md)."""
    doc = yaml.safe_load(open(path))
    out = OrderedDict()
    for organ, entries in doc.items():
        for e in entries:
            name = tag(e['name'])
            S = list(OrderedDict.fromkeys([name] + [tag(s) for s in e.get('synonyms') or []]
                                          + [tag(s, 'snomed') for s in e.get('snomed') or []]))
            desc = OrderedDict()
            for code, prompts in (e.get('descendants') or {}).items():
                group = [t for t in OrderedDict.fromkeys(tag(p) for p in prompts) if t not in S]
                if group:
                    desc[str(code)] = group
            D = list(OrderedDict.fromkeys(t for g in desc.values() for t in g))
            R = [t for t in OrderedDict.fromkeys(tag(r, 'radlex') for r in e.get('radlex') or []) if t not in S and t not in D]
            out.setdefault(organ, []).append(dict(code=str(e.get('code', e['name'])), disease=e.get('disease', e['name']),
                                                  name=name, S=S, D=D, R=R, desc=desc,
                                                  prompts=list(OrderedDict.fromkeys(S + D + R))))
    return out


def organ_prompts(diseases):
    """The organ's prompt list: every disease's prompts, first-occurrence order."""
    return list(OrderedDict.fromkeys(p for d in diseases for p in d['prompts']))


class PromptBank:
    """Frozen Qwen3-Embedding-8B vectors of prompts: an npz with keys [N] ('family:value') and vectors [N, 4096]."""

    def __init__(self, path):
        z = np.load(path)
        self.index = {k: i for i, k in enumerate(z['keys'].tolist())}
        self.vectors = z['vectors']

    def __contains__(self, prompt):
        return prompt in self.index

    def __call__(self, prompts, device):
        """[K, 4096] float32 vectors and the K families of `prompts` (all must be in the bank)."""
        v = np.stack([np.asarray(self.vectors[self.index[p]], dtype=np.float32) for p in prompts])
        return torch.from_numpy(v).to(device), [p.split(':', 1)[0] for p in prompts]


def embed_missing(bank, prompts, model_path):
    """Add 'name' prompts missing from the bank, encoded as in training: SentenceTransformer Qwen3-Embedding-8B, fp16,
    max length 512, L2-normalised, on the plain text. Returns the prompts that remain without a vector."""
    todo = [p for p in prompts if p not in bank and p.startswith('name:')]
    if todo:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(model_path, model_kwargs={'torch_dtype': torch.float16})
        st.max_seq_length = 512
        vec = st.encode([p[5:] for p in todo], batch_size=32, normalize_embeddings=True, convert_to_numpy=True)
        base = len(bank.vectors)
        bank.vectors = np.concatenate([bank.vectors, vec.astype(np.float16)])
        bank.index.update({p: base + i for i, p in enumerate(todo)})
    return [p for p in prompts if p not in bank]


# ---------------------------------------------------------------- ensembles --------------------------------------------
sigmoid = lambda x: 1.0 / (1.0 + np.exp(-x))


def _power_mean(log_x, p, log_w=None):
    """Weighted power mean in log space: log M_p = logsumexp(p log x + log w) / p (geometric mean when |p| < 1e-3).
    log_x [n, k], p scalar tensor, log_w [k] (default uniform) -> [n]."""
    k = log_x.shape[-1]
    log_w = torch.full((k,), -np.log(k), dtype=log_x.dtype) if log_w is None else log_w
    if abs(float(p)) < 1e-3:
        return (log_x * log_w.exp()[None]).sum(-1)
    return torch.logsumexp(p * log_x + log_w[None], -1) / p


def l_class(groups, theta):
    """Learned soft logic: power mean within each group (exponents theta[0:5]), weighted power mean across groups
    (weights softmax(theta[5:10]) over the non-empty groups, exponent theta[10]).

    groups: list of 5 arrays [n, k_g] of probabilities (name, synonyms, snomed, radlex, descendants; k_g may be 0);
    theta: 11 parameters. Returns [n] probabilities."""
    th = torch.as_tensor(theta, dtype=torch.float64)
    p, w, q = th[:5].clamp(-20, 20), th[5:10], th[10].clamp(-20, 20)
    means, used = [], []
    for i, g in enumerate(groups):
        if g.shape[1]:
            means.append(_power_mean(torch.log(torch.as_tensor(g, dtype=torch.float64)), p[i]))
            used.append(i)
    out = _power_mean(torch.stack(means, 1), q, torch.log_softmax(w[used], 0)).clamp(max=np.log(1 - EPS))
    return out.exp().numpy()


def ensemble(disease, logits, fits=None):
    """Disease scores from the per-prompt presence logits of one or more rows (crops, sides or CTs).

    Args:
        disease: an entry of load_diseases; logits: {prompt: [n] logits}; fits: None, or this disease's fitted
            parameters {'V4-LR': dict(features, mu, sd, coef, intercept) or None, 'L-class': [11 floats] or None}
            (load_fits; a disease without a V4-LR fit gets the mean logit over S + D).
    Returns:
        {'V0': name logit [n], 'V2-pavg': mean probability over S + D [n], and 'V4-LR' (logit) / 'L-class'
        (probability) when fitted}. Prompts without a score (no vector) are left out of every mean.
    """
    have = lambda ts: [t for t in ts if t in logits]
    X = lambda ts: np.stack([np.asarray(logits[t], dtype=np.float64) for t in ts], 1)
    out = {'V0': np.asarray(logits[disease['name']], dtype=np.float64)}
    out['V2-pavg'] = sigmoid(X(have(disease['S'] + disease['D']))).mean(1)
    if fits is None:
        return out
    if fits.get('V4-LR'):
        f = fits['V4-LR']
        Z = (X(f['features']) - np.asarray(f['mu'])) / np.asarray(f['sd'])
        out['V4-LR'] = Z @ np.asarray(f['coef']) + float(f['intercept'])
    else:                                            # no fit (too few positives): mean logit over S + D
        out['V4-LR'] = X(have(disease['S'] + disease['D'])).mean(1)
    if fits.get('L-class') is not None:
        P = lambda ts: np.clip(sigmoid(X(ts)), EPS, 1 - EPS) if ts else np.zeros((len(out['V0']), 0))
        syn = [t for t in have(disease['S']) if t.startswith('name:') and t != disease['name']]
        snomed = [t for t in have(disease['S']) if t.startswith('snomed:')]
        desc = [P(have(g)).mean(1) for g in disease['desc'].values() if have(g)]
        groups = [P([disease['name']]), P(syn), P(snomed), P(have(disease['R'])),
                  np.stack(desc, 1) if desc else np.zeros((len(out['V0']), 0))]
        out['L-class'] = l_class(groups, fits['L-class'])
    return out


def load_fits(path):
    """Fitted combiner parameters: JSON list of dict(organ, code, V4-LR?, L-class?). An entry with organ '*' gives the
    shared L-class parameters used for diseases without their own. Returns a function (organ, code) -> fits."""
    rows = {(f['organ'], f['code']): f for f in json.load(open(path))}
    shared = rows.get(('*', '*'), {}).get('L-class')

    def fits(organ, code):
        f = rows.get((organ, code), {})
        return {'V4-LR': f.get('V4-LR'), 'L-class': f.get('L-class', shared)}
    return fits
