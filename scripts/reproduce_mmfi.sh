#!/bin/bash
# Reproduce every MM-Fi number in our tables (P1-P3 x S1-S3, seeds 0-2), then run scripts.make_tables.
#
#   bash scripts/reproduce_mmfi.sh            # everything (several GPU-days)
#   DRY=1 bash scripts/reproduce_mmfi.sh      # print the commands only
#   SEEDS="0" bash scripts/reproduce_mmfi.sh  # one seed
#
# Run names (POSE_RUN_TAG) and evaluation names (--name) are the ones scripts/make_tables.py reads.
set -e
cd "$(dirname "$0")/.."
SEEDS=${SEEDS:-"0 1 2"}
R=${RUNS_ROOT:-runs}
run() { echo "+ $*"; [ -n "$DRY" ] || "$@"; }
py() { run env POSE_TOPK=$K POSE_RUN_TAG=$TAG python -m "$@"; }
TRAIN="--epochs 100 --label-smoothing 0.1 --calib-frac 0.1 --val-on-calib"
SSL="--epochs 30 --mask-ratio 0.8 --contrast 1.0"

# ---- 1. training-free baselines (kNN, mean pose)
K=1 TAG=
for P in P1 P2 P3; do py scripts.knn_baseline mmfi $P; done

for S in $SEEDS; do
  # ---- 2. self-supervised encoders. S1 drops the test (subject, action) pairs of the given protocol;
  #         S2/S3 use the training subjects x all 27 actions and are shared by P1-P3.
  K=1 TAG=
  for P in P1 P2 P3; do py scripts.pretrain_ssl mmfi --split S1 --protocol $P $SSL --seed $S --out $R/ssl/mmfi_S1_${P}_s$S.pt; done
  for SP in S2 S3; do py scripts.pretrain_ssl mmfi --split $SP $SSL --seed $S --out $R/ssl/mmfi_${SP}_s$S.pt; done
  enc() { [ "$2" = S1 ] && echo $R/ssl/mmfi_S1_$1_s$S.pt || echo $R/ssl/mmfi_$2_s$S.pt; }

  for P in P1 P2 P3; do
    for SP in S1 S2 S3; do
      # ---- 3. our codebook model (K=5 hypotheses)
      K=5
      case $P-$SP in
        P1-S1) TAG=sslhardcalx_s$S; EV=test ;;
        P1-S2|P1-S3) TAG=sslhardcal_s$S; EV=test ;;
        P3-S3) TAG=sslhardcal_s$S; EV=test ;;
        *) TAG=sslhardcal_s$S; EV=test ;;
      esac
      py scripts.train mmfi --protocol $P --split $SP $TRAIN --seed $S --init-encoder $(enc $P $SP)
      py scripts.evaluate --public mmfi --protocol $P --split-mmfi $SP --name $EV

      # ---- 4. direct-regression baseline (codebook of one pose, K=1), same encoder
      K=1
      [ $P-$SP = P1-S1 ] && TAG=regcalx_s$S || TAG=regcal_s$S
      py scripts.train mmfi --protocol $P --split $SP $TRAIN --num-candidates 1 --seed $S --init-encoder $(enc $P $SP)
      py scripts.evaluate --public mmfi --protocol $P --split-mmfi $SP --num-candidates 1 --name test
    done
  done
done

# ---- 5. uncertainty (our distribution vs MC dropout vs seed ensemble) and full-test seed ensembles
K=5 TAG=
tags() { for S in $SEEDS; do printf "%s_s%s " $1 $S; done; }
for SP in S1 S2 S3; do
  T=$([ $SP = S1 ] && echo sslhardcalx || echo sslhardcal)
  py scripts.uncertainty mmfi --split $SP --tags $(tags $T)
done
for P in P1 P2 P3; do for SP in S1 S2 S3; do
  T=$([ $P-$SP = P1-S1 ] && echo sslhardcalx || echo sslhardcal)
  py scripts.uncertainty mmfi --protocol $P --split $SP --mc 0 --max-test 1000000 --name mmfi_${P}_${SP}_full --tags $(tags $T)
done; done
K=1
for SP in S1 S2 S3; do
  T=$([ $SP = S1 ] && echo regcalx || echo regcal)
  py scripts.uncertainty mmfi --split $SP --num-candidates 1 --name mmfi_P1_${SP}_reg --tags $(tags $T)
  py scripts.uncertainty mmfi --split $SP --num-candidates 1 --mc 0 --max-test 1000000 --name mmfi_P1_${SP}_reg_full --tags $(tags $T)
done

run python -m scripts.make_tables
