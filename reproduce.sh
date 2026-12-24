#!/usr/bin/env bash
# Reproduce the Disease Foundation result on the Merlin official test, end to end:
#   environment -> CT and mask download -> inputs -> inference on every idle GPU -> score.
#
#   ./reproduce.sh [--weights disease_foundation.pt --bank prompt_bank.npz] [--subset] [--work DIR]
#
# The Merlin download URL (Stanford AIMI) is asked for interactively and never stored.
# Advanced: --gpus 0,1 (instead of auto-detection), --shared DIR (several nodes; see README).
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
RELEASE_URL=https://huggingface.co/datasets/AbdomenAtlas/DiseaseFoundation/resolve/main   # weights and prompt vectors
WEIGHTS="" BANK="" SUBSET=0 WORK=./work GPUS="" SHARED=""
while [ $# -gt 0 ]; do
  case $1 in
    --weights) WEIGHTS=$2; shift 2;;
    --bank) BANK=$2; shift 2;;
    --subset) SUBSET=1; shift;;
    --work) WORK=$2; shift 2;;
    --gpus) GPUS=${2//,/ }; shift 2;;
    --shared) SHARED=$2; shift 2;;
    -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown option: $1 (see --help)" >&2; exit 2;;
  esac
done
mkdir -p "$WORK"; WORK=$(cd "$WORK" && pwd)
log() { echo "[$(date +%H:%M:%S)] $*"; }

if [ $SUBSET = 1 ]; then CASES=$REPO/data/subset300.txt; NAME=subset; EXPECTED="91.2 ± 1"
else CASES=$REPO/data/official_test_cases.txt; NAME=full; EXPECTED="89.9 ± 0.3"; fi
N=$(wc -l < "$CASES")
# Data and claims live under --shared DIR when several nodes take part, else under WORK.
ROOT=${SHARED:-$WORK}; DATA=$ROOT/data; CLAIMS=$ROOT/claims_$NAME; OUT=$ROOT/out_$NAME; ENV=$WORK/venv
mkdir -p "$DATA" "$WORK/logs"

# ---- weights and prompt vectors --------------------------------------------------------------------------------------
fetch() {   # fetch FILE: download FILE from the release page into WORK
  [ -s "$WORK/$1" ] || curl -sSfL "$RELEASE_URL/$1" -o "$WORK/$1" \
    || { echo "could not download $1 (download it from $RELEASE_URL and pass --weights / --bank)" >&2; exit 2; }
  echo "$WORK/$1"
}
WEIGHTS=${WEIGHTS:-$(fetch disease_foundation.pt)}; BANK=${BANK:-$(fetch prompt_bank.npz)}
[ -s "$WEIGHTS" ] && [ -s "$BANK" ] || { echo "weights or prompt bank not found" >&2; exit 2; }

# ---- 1. Python environment (Python 3.10, torch 2.1.0 + CUDA 12.1) ----------------------------------------------------
if [ ! -x "$ENV/bin/python" ]; then
  log "creating the Python environment in $ENV (about 3.6 GB, 2-3 min)"
  PY=$(command -v python3.10 || true)
  if [ -z "$PY" ]; then   # no python3.10: make one with conda, or with a downloaded micromamba
    CONDA=${CONDA_EXE:-$(command -v conda || command -v mamba || command -v micromamba || true)}
    if [ -z "$CONDA" ]; then
      curl -sSfL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$WORK" bin/micromamba
      CONDA=$WORK/bin/micromamba; export MAMBA_ROOT_PREFIX=$WORK/mamba
    fi
    "$CONDA" create -y -q -p "$WORK/py310" -c conda-forge python=3.10 > "$WORK/logs/env.log" 2>&1 \
      || { echo "could not create Python 3.10 (see $WORK/logs/env.log)" >&2; exit 1; }
    PY=$WORK/py310/bin/python
  fi
  "$PY" -m venv "$ENV"
  "$ENV/bin/pip" install -q --upgrade pip
  "$ENV/bin/pip" install -q torch==2.1.0+cu121 --index-url https://download.pytorch.org/whl/cu121
  "$ENV/bin/pip" install -q -r "$REPO/requirements.txt"
fi
"$ENV/bin/python" -c "import torch, sys; sys.exit(0 if torch.__version__ == '2.1.0+cu121' else 'wrong torch build ' + torch.__version__)"

# ---- 2. Data: CTs (Stanford AIMI), organ masks (MerlinPlus), input layout ---------------------------------------------
data_step() {
  if [ ! -e "$DATA/ct_$NAME.done" ]; then
    if [ ! -x "$DATA/bin/azcopy" ]; then
      mkdir -p "$DATA/bin"; curl -sSfL https://aka.ms/downloadazcopy-v10-linux -o "$DATA/bin/azcopy.tar.gz"
      tar -xzf "$DATA/bin/azcopy.tar.gz" -C "$DATA/bin" --strip-components=1
    fi
    [ -t 0 ] && echo "Paste your Merlin download URL from Stanford AIMI (input hidden; it is not stored):"
    IFS= read -r -s BLOB_URL; [ -n "$BLOB_URL" ] || { echo "no URL given" >&2; exit 2; }
    sed 's|^|merlin_data/|; s|$|.nii.gz|' "$CASES" > "$DATA/ct_files.txt"
    log "downloading $N CTs (about $((N * 120 / 1000)) GB)"
    AZCOPY_LOG_LOCATION=$DATA/azlogs AZCOPY_JOB_PLAN_LOCATION=$DATA/azplans "$DATA/bin/azcopy" cp "$BLOB_URL" "$DATA/merlin" \
      --list-of-files "$DATA/ct_files.txt" --recursive --as-subdir=false --overwrite=false > "$WORK/logs/ct_download.log" 2>&1 \
      || { echo "CT download failed (see $WORK/logs/ct_download.log)" >&2; exit 1; }
    unset BLOB_URL; rm -rf "$DATA/azlogs" "$DATA/azplans"; touch "$DATA/ct_$NAME.done"
  fi
  if [ ! -e "$DATA/masks_$NAME.done" ]; then
    log "streaming the 25 MerlinPlus mask archives (53 GB read, about 2.5 MB kept per CT; 10-60 min)"
    export U=https://huggingface.co/datasets/AbdomenAtlas/MerlinPlus/resolve/main CASES ENV DATA REPO
    for i in $(seq -w 1 24); do echo MerlinPlus_part0${i}of025_1000cases.tar.gz; done > "$DATA/archives.txt"
    echo MerlinPlus_part025of025_1470cases.tar.gz >> "$DATA/archives.txt"
    xargs -P 4 -I{} bash -c 'set -o pipefail; curl -sfL "$U/{}" | "$ENV/bin/python" "$REPO/tools/make_inputs.py" --extract_masks - --mask_dir "$DATA/merlinplus" --cases "$CASES"' \
      < "$DATA/archives.txt" > "$WORK/logs/masks.log" 2>&1 || { echo "mask download failed (see $WORK/logs/masks.log)" >&2; exit 1; }
    touch "$DATA/masks_$NAME.done"
  fi
  CT_DIR=$(dirname "$(find "$DATA/merlin" -maxdepth 4 -name "$(head -1 "$CASES").nii.gz" -print -quit)")
  "$ENV/bin/python" "$REPO/tools/make_inputs.py" --ct_dir "$CT_DIR" --mask_dir "$DATA/merlinplus" --out "$DATA/inputs_$NAME" \
    --cases "$CASES" > "$WORK/logs/inputs.log" 2>&1 || { tail -5 "$WORK/logs/inputs.log" >&2; exit 1; }
  touch "$DATA/inputs_$NAME.done"
}
if [ -n "$SHARED" ] && ! mkdir "$DATA/.lock_$NAME" 2>/dev/null; then
  log "another node prepares the data; waiting"; until [ -e "$DATA/inputs_$NAME.done" ]; do sleep 30; done
elif [ ! -e "$DATA/inputs_$NAME.done" ]; then
  data_step
fi
LIST=$DATA/inputs_$NAME/cases.tsv

# ---- 3. Inference: one lane per idle GPU, CPU workers sized from free RAM ----------------------------------------------
if [ -z "$GPUS" ]; then
  busy=$(nvidia-smi --query-compute-apps=gpu_bus_id --format=csv,noheader | sort -u)
  GPUS=$(nvidia-smi --query-gpu=index,pci.bus_id,memory.used --format=csv,noheader,nounits | \
         while IFS=', ' read -r i bus mem; do echo "$busy" | grep -qi "$bus" || [ "$mem" -ge 1000 ] || echo -n "$i "; done)
fi
LANES=$(echo $GPUS | wc -w); [ "$LANES" -gt 0 ] || { echo "no idle GPU found (pass --gpus to choose)" >&2; exit 1; }
FREE=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
WORKERS=$(( (FREE / LANES - 20) / 7 )); [ "$WORKERS" -gt 6 ] && WORKERS=6
[ "$WORKERS" -ge 1 ] || { echo "not enough RAM for $LANES lanes ($FREE GB free; ~27 GB per lane minimum)" >&2; exit 1; }
log "inference on GPUs $GPUS with $WORKERS CPU workers each ($N CTs; logs in $WORK/logs)"
pids=()
for g in $GPUS; do
  (cd "$REPO" && CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g OMP_NUM_THREADS=2 NUMPY_MADVISE_HUGEPAGE=0 \
     "$ENV/bin/python" infer.py --ckpt "$WEIGHTS" --bank "$BANK" --prompts prompts/merlin_test.yaml \
       --fits fits/disease_foundation_ensemble.json --list "$LIST" --out "$OUT" --ensemble --workers "$WORKERS" \
       --device cuda:0 --claims "$CLAIMS") > "$WORK/logs/lane_$(hostname -s)_gpu$g.log" 2>&1 &
  pids+=($!)
done
alive() { for p in "${pids[@]}"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
while alive; do sleep 60; log "$(ls "$CLAIMS" 2>/dev/null | grep -c done || true) / $N CTs done"; done
wait "${pids[@]}" || true
until [ "$(ls "$CLAIMS" | grep -c done || true)" -ge "$N" ]; do
  [ -n "$SHARED" ] || { echo "only $(ls "$CLAIMS" | grep -c done) / $N CTs done; rerun this command to resume" >&2; exit 1; }
  log "waiting for the other nodes: $(ls "$CLAIMS" | grep -c done) / $N CTs done"; sleep 60
done

# ---- 4. Score ------------------------------------------------------------------------------------------------------------
cd "$REPO"
"$ENV/bin/python" score.py --pred "$OUT" --labels data/merlin_official_test_labels_prop.csv.gz --prompts prompts/merlin_test.yaml \
  --variants V4-LR --out "$WORK/score_$NAME" > "$WORK/logs/score.log" 2>&1 || { tail -5 "$WORK/logs/score.log" >&2; exit 1; }
AUC=$("$ENV/bin/python" -c "import json; print('%.2f' % (100 * json.load(open('$WORK/score_$NAME/summary.json'))['overall']['V4-LR']))")
echo; echo "Disease Foundation: $AUC (expected $EXPECTED)"; echo "Per organ: $WORK/score_$NAME/per_organ.csv"
