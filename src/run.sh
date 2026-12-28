#!/usr/bin/env bash
# Clinic test (src/clinic.py) on the Linux computer, in the folder from last time:
#   git pull
#   nvidia-smi -L          lists the cards with their numbers
#   bash src/run.sh 0 1    first the number of the RTX 3080 (PanDerm), then the one of the RTX 3060 (ResNet-18)
# Takes about 2 to 3 hours. Afterwards copy the folder results/clinic to the Mac.
set -e
cd "$(dirname "$0")/.."
[ $# -eq 2 ] || { echo "two card numbers, for example:  bash src/run.sh 0 1"; nvidia-smi -L; exit 1; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID  # the same numbers as in nvidia-smi
CUDA_VISIBLE_DEVICES=$2 .venv/bin/python src/clinic.py resnet18 &
CUDA_VISIBLE_DEVICES=$1 .venv/bin/python src/clinic.py panderm
wait
echo "all done, results are in results/clinic"
