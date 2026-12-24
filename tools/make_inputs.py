"""Build infer.py's input layout from the downloaded Merlin CTs and MerlinPlus masks, with symlinks only (no copies).

    python tools/make_inputs.py --ct_dir MERLIN/merlin_data --mask_dir MERLINPLUS --out INPUTS [--cases data/official_test_cases.txt]
    curl -sL ARCHIVE_URL | python tools/make_inputs.py --extract_masks - --mask_dir MERLINPLUS   (as reproduce.sh does)

--extract_masks ARCHIVE ('-' = stdin): read one MerlinPlus .tar.gz as a stream and keep only the masks infer.py reads
(model.ORGAN_CHANNELS) of the requested cases, as MERLINPLUS/<merlin_id>/segmentations/<organ>.nii.gz.

MERLIN/merlin_data: <merlin_id>.nii.gz (or .nii), the Stanford AIMI Merlin download.
MERLINPLUS: <merlin_id>/segmentations/<organ>.nii.gz (the MerlinPlus archives after unzip.sh, or after a filtered tar).
Case ids are the Merlin ids (data/official_test_cases.txt, data/subset300.txt).
Writes INPUTS/<case>/ct.nii.gz -> CT file, INPUTS/<case>/segmentations -> mask folder, and INPUTS/cases.tsv
(the --list of infer.py). Exits 1, naming the cases, if any CT, mask folder or scored organ mask is missing.
"""
import argparse
import os
import shutil
import sys
import tarfile

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NEEDED = ['adrenal_gland_left', 'adrenal_gland_right', 'bladder', 'esophagus', 'gall_bladder', 'kidney_left', 'kidney_right', 'liver',
          'pancreas', 'prostate', 'spleen', 'stomach']          # masks of the 10 scored organs


def extract(archive, wanted, mask_dir):
    """Stream a MerlinPlus .tar.gz and write the masks infer.py reads for the merlin ids in `wanted`."""
    sys.path.insert(0, HERE)
    from disease_foundation.model import ORGAN_CHANNELS
    names = {n + '.nii.gz' for n in ORGAN_CHANNELS}
    stream = sys.stdin.buffer if archive == '-' else open(archive, 'rb')
    kept = 0
    with tarfile.open(fileobj=stream, mode='r|gz') as tar:
        for m in tar:
            parts = m.name.split('/')
            if m.isfile() and len(parts) == 3 and parts[0] in wanted and parts[1] == 'segmentations' and parts[2] in names:
                os.makedirs(os.path.join(mask_dir, parts[0], 'segmentations'), exist_ok=True)
                with open(os.path.join(mask_dir, *parts), 'wb') as f:
                    shutil.copyfileobj(tar.extractfile(m), f)
                kept += 1
    print(f'{kept} mask files written to {mask_dir}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ct_dir'), ap.add_argument('--mask_dir', required=True), ap.add_argument('--out')
    ap.add_argument('--cases', default=f'{HERE}/data/official_test_cases.txt', help='case ids to build (one per line)')
    ap.add_argument('--extract_masks', metavar='ARCHIVE', help="extract the requested cases' masks from a MerlinPlus "
                                                               "tar.gz ('-' = stdin) into --mask_dir, then exit")
    a = ap.parse_args()
    cases = open(a.cases).read().split()
    if a.extract_masks:
        extract(a.extract_masks, set(cases), a.mask_dir)
        return
    if not (a.ct_dir and a.out):
        ap.error('--ct_dir and --out are required (unless --extract_masks)')
    rows, missing = [], []
    for case in cases:
        mid = case
        ct = next((os.path.join(a.ct_dir, mid + e) for e in ('.nii.gz', '.nii') if mid and os.path.exists(os.path.join(a.ct_dir, mid + e))), None)
        seg = os.path.join(a.mask_dir, mid, 'segmentations') if mid else None
        problems = ([] if ct else ['CT']) + \
                   ([] if seg and os.path.isdir(seg) else ['segmentations/']) + \
                   ([f'{n}.nii.gz' for n in NEEDED if seg and os.path.isdir(seg) and not os.path.exists(os.path.join(seg, n + '.nii.gz'))])
        if problems:
            missing.append(f'{case}: missing {", ".join(problems)}')
            continue
        d = os.path.join(a.out, case)
        os.makedirs(d, exist_ok=True)
        ct_link = os.path.join(d, 'ct.nii.gz' if ct.endswith('.gz') else 'ct.nii')
        seg_link = os.path.join(d, 'segmentations')
        for link, target in ((ct_link, ct), (seg_link, seg)):
            if os.path.lexists(link):
                os.remove(link)
            os.symlink(os.path.abspath(target), link)
        rows.append(f'{case}\t{os.path.abspath(ct_link)}\t{os.path.abspath(seg_link)}')
    os.makedirs(a.out, exist_ok=True)
    open(os.path.join(a.out, 'cases.tsv'), 'w').write('\n'.join(rows) + ('\n' if rows else ''))
    built = {r.split('\t')[0] for r in rows}
    for name in ('official_test_cases.txt', 'subset300.txt'):
        want = open(f'{HERE}/data/{name}').read().split()
        print(f'data/{name}: {sum(c in built for c in want)} / {len(want)} cases built')
    print(f'{len(rows)} of {len(cases)} requested cases built -> {a.out}/cases.tsv')
    if missing:
        print(f'{len(missing)} case(s) incomplete:', *missing[:50], sep='\n  ', file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
