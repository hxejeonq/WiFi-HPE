#!/bin/bash
# Reproduce every Person-in-WiFi 3D number in our tables, then run scripts.make_tables.
#
#   bash scripts/reproduce_piw3d.sh            # everything
#   DRY=1 bash scripts/reproduce_piw3d.sh      # print the commands only
#   SEEDS="0" bash scripts/reproduce_piw3d.sh  # one seed
#
# Run names (POSE_RUN_TAG) and evaluation names (--name) are the ones scripts/make_tables.py reads.
set -e
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"0 1 2"}
run() { echo "+ $*"; [ -n "$DRY" ] || "$@"; }
py() { run env POSE_TOPK=$K POSE_RUN_TAG=$TAG python -m "$@"; }
CAL="--label-smoothing 0.1 --calib-frac 0.1 --val-on-calib"
MAIN="--split official --persons 1 --frames 9"     # single person, 9 consecutive frames

# ---- 1. training-free baselines
K=1 TAG=
for SP in official xenv1 xenv2 xenv5; do py scripts.knn_baseline piw3d $SP; done

for S in $SEEDS; do
  # ---- 2. our codebook model (K=5), 600 epochs, no pre-training
  K=5 TAG=e600cal_s$S
  py scripts.train piw3d $MAIN --epochs 600 --seed $S $CAL
  py scripts.evaluate --public piw3d --split-piw3d official --persons 1 --frames 9 --name test

  # ---- 3. direct-regression baseline (K=1) at the default lr 1e-4 and at lr 3e-4
  K=1 TAG=regcal_s$S
  py scripts.train piw3d $MAIN --epochs 600 --seed $S --num-candidates 1 $CAL
  py scripts.evaluate --public piw3d --split-piw3d official --persons 1 --frames 9 --num-candidates 1 --name test
  K=1 TAG=regcal_lr3e-4_s$S
  py scripts.train piw3d $MAIN --epochs 600 --seed $S --lr 3e-4 --num-candidates 1 $CAL
  py scripts.evaluate --public piw3d --split-piw3d official --persons 1 --frames 9 --num-candidates 1 --name test
done

# ---- 4. cross-environment splits (seed 0, single frame, 100 epochs)
for X in xenv1 xenv2 xenv5; do
  K=5 TAG=ampcal_s0
  py scripts.train piw3d --split $X --persons 1 --frames 1 --epochs 100 --seed 0 $CAL
  py scripts.evaluate --public piw3d --split-piw3d $X --persons 1 --frames 1 --name test
done

# ---- 5. learning curve: fraction of the training set (seed 0, single frame, 100 epochs)
for F in 0.1 0.25 0.5 1.0; do
  K=5 TAG=lc${F}_s0
  py scripts.train piw3d --split official --persons 1 --epochs 100 --seed 0 --train-frac $F $CAL
  py scripts.evaluate --public piw3d --split-piw3d official --persons 1 --name test
done

# ---- 6. uncertainty and full-test seed ensembles
tags() { for S in $SEEDS; do printf "%s_s%s " $1 $S; done; }
K=5 TAG=
py scripts.uncertainty piw3d --split official --frames 9 --tags $(tags e600cal)
py scripts.uncertainty piw3d --split official --frames 9 --mc 0 --max-test 1000000 --name piw3d_official_f9_full --tags $(tags e600cal)
for X in xenv1 xenv2 xenv5; do py scripts.uncertainty piw3d --split $X --tags ampcal_s0; done
K=1
py scripts.uncertainty piw3d --split official --frames 9 --num-candidates 1 --name piw3d_official_f9_reg --tags $(tags regcal)
py scripts.uncertainty piw3d --split official --frames 9 --num-candidates 1 --mc 0 --max-test 1000000 --name piw3d_official_f9_reg_full --tags $(tags regcal)

run python -m scripts.make_tables
