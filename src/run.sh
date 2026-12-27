#!/usr/bin/env bash
# All three experiments on the Linux computer with the graphics cards, step by step:
#   git clone -b models https://github.com/simonimmler/skincancer-detection.git
#   cd skincancer-detection
#   now copy these three files from the Mac into this folder:
#     data.zip, HAM10000_segmentations_lesion_tschandl.zip, panderm_ll_data6_checkpoint-499.pth
#   nvidia-smi -L            lists the cards: GPU 0, GPU 1, ...
#   bash src/run.sh 0 1      numbers of the cards to use, one or several, the fastest first
# Needs 25 GB of disk space. Stopped or crashed? The last command again: finished parts are skipped.
# Everything it prints is also in results/run.log. After "all done" copy the folder results/methods to the Mac.
set -eo pipefail
cd "$(dirname "$0")/.."
[ $# -gt 0 ] || set -- none
for CARD in "$@"; do
  nvidia-smi -L | grep "^GPU $CARD:" || { echo "Which cards? Put their numbers after the command, for example:  bash src/run.sh 0 1"; nvidia-smi -L; exit 1; }
done
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # same numbers as in nvidia-smi
exec 9> results/run.lock; flock -n 9 || { echo "already running"; exit 1; }
exec > >(tee -a results/run.log) 2>&1
trap 'echo "stopped, the same command continues"; exit 130' INT
trap 'kill $OTHERS 2>/dev/null || true' EXIT  # stops the other cards, too

# Files from the Mac
MASKS=HAM10000_segmentations_lesion_tschandl.zip
PANDERM=panderm_ll_data6_checkpoint-499.pth
mkdir -p weights
[ ! -f $MASKS ] || mv $MASKS data/
[ ! -f $PANDERM ] || mv $PANDERM weights/
[ -f data/HAM10000_metadata ] || [ -f data.zip ] || { echo "data.zip is missing in $PWD"; exit 1; }
[ -f data/$MASKS ] || { echo "$MASKS is missing in $PWD"; exit 1; }

# Python environment, once
[ -d .venv ] || python3 -m venv .venv
PY=.venv/bin/python
"$PY" -c "import torch, torchvision, pandas, matplotlib, sklearn, timm, gdown" 2>/dev/null || "$PY" -m pip install -r requirements.txt
check() {
  for CARD in "$@"; do
    CUDA_VISIBLE_DEVICES=$CARD "$PY" -c "import torch; (torch.ones(1, device='cuda') + 1).item(); print('card ok:', torch.cuda.get_device_name())" || return 1
  done
}
if ! check "$@"; then
  echo "torch cannot use every card (NVIDIA driver older than CUDA 13?), installing the CUDA 12.6 build instead"
  "$PY" -m pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
  check "$@"
fi

# Same images and same split as on the Mac
[ -f data/HAM10000_metadata ] || { echo "unpacking data.zip"; "$PY" -c "import zipfile; z = zipfile.ZipFile('data.zip'); z.extractall('.', [n for n in z.namelist() if not n.startswith('__MACOSX')])"; }
PYTHONPATH=src "$PY" - <<'EOF'
import hashlib
from pathlib import Path
from ham10000_fewshot.splits import load_splits
assert hashlib.md5(Path("data/splits.csv").read_bytes()).hexdigest() == "4cbac46194689630b38d39d04113f7a3", "data/splits.csv is not the one from the Mac"
assert len(load_splits("data")) == 10015
print("data ok")
EOF

# The first card does everything, the others only the few-shot runs, which they start at once
for CARD in "${@:2}"; do
  CUDA_VISIBLE_DEVICES=$CARD "$PY" src/methods.py &
  OTHERS="$OTHERS $!"
done
export CUDA_VISIBLE_DEVICES=$1

# If one part fails (a download, not enough memory on the card), the others still run
try() { "$PY" "$@" || { FAILED=1; echo "FAILED: $*, see above. The rest goes on."; }; }
[ -f weights/$PANDERM ] || try -m gdown 1SwEzaOlFV_gBKf2UzeowMC8z9UH7AQbE -O weights/$PANDERM
[ -f results/methods/features_runs.csv ] || try src/features.py
[ -f data_crop/splits.csv ] || try src/crop.py
[ -f results/methods/byol.pt ] || try src/byol.py
try src/methods.py
[ -z "$OTHERS" ] || wait $OTHERS || true
"$PY" src/compare.py
[ -z "$FAILED" ] || { echo "finished, but a part FAILED (see above). The same command tries only that part again"; exit 1; }
echo "all done, results are in results/methods"
