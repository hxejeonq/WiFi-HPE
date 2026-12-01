#!/bin/bash
# Reproduce every DT-Pose row in our tables. Run from the patched DT-Pose code directory:
#   bash <this repo>/baselines/dtpose/run_all.sh <this repo>/baselines/dtpose <RUNS_ROOT>/dtpose_export
# Pre-training is 400 epochs (about 17-20 h each on one RTX A5000); pose training is 50 epochs (MM-Fi) / 200 (PiW3D).
set -e
KIT=${1:?kit dir}; OUT=${2:?export dir}
pre()  { python pretrain.py   --config_file "$KIT/configs/$1.yaml"; }
pose() { python train_pose.py --config_file "$KIT/configs/$1.yaml"; }
exp()  { python "$KIT/export.py" "$@" --out "$OUT"; }

# MM-Fi P1: pre-training uses only the training subjects of each split
pre pre_s1; pose pose_s1;     exp mmfi-csi protocol1-s1 DT-Pose-pres1 dtpose_s1
pre pre_s2; pose pose_s2_own; exp mmfi-csi protocol1-s2 DT-Pose-pres2 dtpose_s2_own
pre pre_s3; pose pose_s3_own; exp mmfi-csi protocol1-s3 DT-Pose-pres3 dtpose_s3_own

# MM-Fi P2/P3: S2 and S3 share one pre-training on the P3 training subjects; S1 pre-trains per protocol
pre pre_p3_s2; pose pose_p3_s2; pose pose_p2_s2
exp mmfi-csi protocol3-s2 DT-Pose-p3s2 dtpose_p3_s2; exp mmfi-csi protocol2-s2 DT-Pose-p2s2 dtpose_p2_s2
pre pre_p3_s3; pose pose_p3_s3; pose pose_p2_s3
exp mmfi-csi protocol3-s3 DT-Pose-p3s3 dtpose_p3_s3; exp mmfi-csi protocol2-s3 DT-Pose-p2s3 dtpose_p2_s3
pre pre_p2_s1; pose pose_p2_s1; exp mmfi-csi protocol2-s1 DT-Pose-p2s1 dtpose_p2_s1
pre pre_p3_s1; pose pose_p3_s1; exp mmfi-csi protocol3-s1 DT-Pose-p3s1 dtpose_p3_s1

# Supplementary: the authors' pre-training setting for P2 (P2 training subjects x 13 actions)
pre pre_p2_s2; pose pose_p2_s2a; exp mmfi-csi protocol2-s2 DT-Pose-p2s2a dtpose_p2_s2a
pre pre_p2_s3; pose pose_p2_s3a; exp mmfi-csi protocol2-s3 DT-Pose-p2s3a dtpose_p2_s3a

# Person-in-WiFi 3D: pre-train on all persons, train and test on single-person scenes (official setting)
(cd data/person_in_wifi_3d && python process.py)   # writes csi_ap/, which the feeder reads
pre piw3d_pre; pose piw3d_pose; exp person-in-wifi-3d one-person DT-Pose dtpose_piw3d_p1
