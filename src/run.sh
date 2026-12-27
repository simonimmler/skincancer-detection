#!/usr/bin/env bash
# All three experiments on the Linux computer with the graphics cards. In the repo folder:
#   bash src/run.sh 1        1 = number of the card, as listed by:  nvidia-smi -L
# First copy data.zip and HAM10000_segmentations_lesion_tschandl.zip from the Mac next to README.md (25 GB free disk space).
# Stopped or crashed? Same command again: finished parts are skipped. Output is also kept in results/run.log
set -eo pipefail
cd "$(dirname "$0")/.."
nvidia-smi -L | grep "^GPU $1:" || { echo "Which card? Put its number after the command, for example:  bash src/run.sh 0"; nvidia-smi -L; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1  # same numbers as in nvidia-smi
exec 9> results/run.lock; flock -n 9 || { echo "already running"; exit 1; }
exec > >(tee -a results/run.log) 2>&1

# Python environment, once
[ -d .venv ] || python3 -m venv .venv
PY=.venv/bin/python
"$PY" -c "import torch, torchvision, pandas, matplotlib, sklearn, timm, gdown" 2>/dev/null || "$PY" -m pip install -r requirements.txt
if ! "$PY" -c "import torch; (torch.ones(1, device='cuda') + 1).item()"; then
  echo "torch cannot use the card (NVIDIA driver older than CUDA 13?), installing the CUDA 12.6 build instead"
  "$PY" -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
fi

# Same images and same split as on the Mac
[ -f data/HAM10000_metadata ] || { echo "unpacking data.zip"; "$PY" -c "import zipfile; z = zipfile.ZipFile('data.zip'); z.extractall('.', [n for n in z.namelist() if not n.startswith('__MACOSX')])"; }
[ ! -f HAM10000_segmentations_lesion_tschandl.zip ] || mv HAM10000_segmentations_lesion_tschandl.zip data/
PYTHONPATH=src "$PY" - <<'EOF'
import hashlib
from pathlib import Path
import torch
from ham10000_fewshot.splits import load_splits
assert hashlib.md5(Path("data/splits.csv").read_bytes()).hexdigest() == "4cbac46194689630b38d39d04113f7a3", "data/splits.csv is not the one from the Mac"
assert len(load_splits("data")) == 10015
card = torch.cuda.get_device_properties(0)
print(f"checks ok: {card.name}, {card.total_memory / 1e9:.0f} GB, torch {torch.__version__}")
EOF

# 1. Frozen features + logistic regression. If a download fails, the other two experiments still run.
W=weights/panderm_ll_data6_checkpoint-499.pth
mkdir -p weights
[ -f $W ] || "$PY" -m gdown 1SwEzaOlFV_gBKf2UzeowMC8z9UH7AQbE -O $W || echo "PanDerm download failed, start again later"
[ -f results/methods/features_runs.csv ] || "$PY" src/features.py || echo "EXPERIMENT 1 FAILED, see above; it is tried again at the next start"
# 2. + 3. BYOL without labels and lesion crop, then the few-shot runs with the baseline
[ -f results/methods/byol.pt ] || "$PY" src/byol.py
[ -f data_crop/splits.csv ] || "$PY" src/crop.py
"$PY" src/methods.py | grep --line-buffered -v epoch
"$PY" src/compare.py
echo "all done: results/methods/table.csv, macro_f1.png, runs.csv, features_runs.csv"
