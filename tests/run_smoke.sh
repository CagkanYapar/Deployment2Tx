#!/bin/bash
# Smoke test of every training, evaluation, baseline, analysis and timing script on a small synthetic release
# (CPU, about 50 min).
# It checks that the code paths run end to end; the numbers mean nothing (random data, random SAIPP-Net weights).
#
#   bash tests/run_smoke.sh [WORK_DIR]        (default: /tmp/deployment2tx_smoke; run from the repository root)
set -euo pipefail
W=${1:-/tmp/deployment2tx_smoke}
rm -rf "$W" && mkdir -p "$W"
export CUDA_VISIBLE_DEVICES=""
python tests/make_mock_release.py "$W/mock" --maps 12
R="$W/mock/RadioMapSeerDeployment2Tx"; B="$W/mock/buildings"; S="$W/mock/saipp_net.pt"
D="--data_root $R --buildings_dir $B"
run() { echo "== $*"; "$@" > "$W/last.log" 2>&1 || { tail -30 "$W/last.log"; echo "FAILED: $*"; exit 1; }; }

# training (one or two epochs each)
run python -m training.train_fixed $D --radionet_path $S --metric_name SINR-Sum --target_type scoremap \
    --num_epochs 2 --batch_size 4 --num_workers 0 --max_val_buildings 4 --val_interval_full 1 --save_dir "$W/fixed_sm"
run python -m training.train_fixed $D --radionet_path $S --metric_name SNR-Cov --target_type tx2_PL \
    --num_epochs 1 --batch_size 4 --num_workers 0 --max_val_buildings 4 --val_interval_full 1 --save_dir "$W/fixed_hm"
run python -m training.train_fixed $D --radionet_path $S --metric_name SNR-Cov-88 --target_type scoremap \
    --num_epochs 1 --batch_size 4 --num_workers 0 --max_val_buildings 4 --val_interval_full 1 --save_dir "$W/partner88"
run python -m training.train_twinfield $D --radionet_path $S --metric_name SNR-Cov --num_epochs 2 \
    --num_workers 0 --max_val_buildings 4 --val_interval_full 1 --save_dir "$W/twinfield"
R4_EVAL_EVERY=1 run python -m training.train_field $D --radionet_path $S --metric_name SINR-Sum \
    --field_target sinr --num_epochs 1 --batch_size 4 --num_workers 0 --save_dir "$W/objfield"
run python -m training.train_fixed_diffusion $D --radionet_path $S --metric_name SINR-Cap --num_epochs 1 \
    --batch_size 4 --num_workers 0 --max_val_samples 4 --val_interval 1 --num_inference_steps 2 --save_dir "$W/fixed_diff"
run python -m training.train_twindiff --data-root $R --buildings-dir $B --radionet-path $S --metric-name SINR-Sum \
    --prediction-type x0 --num-epochs 1 --batch-size 4 --num-workers 0 --val-limit 2 --val-interval 1 --inference-steps 2 \
    --device cpu --save-dir "$W/twindiff"
run python -m training.train_value --prepare $D --run "$W/value"
for n in all SNR-Cov SINR-Cov SINR-Sum SINR-Cap; do
    run python -m training.train_value --worker $n --run "$W/value" --epochs 1 --device cpu --workers 0
done

# evaluation
E="$W/results"
run python -m evaluation.eval_fixed_discriminative $D --checkpoint "$W/fixed_sm/best_metric_model.pth" \
    --metric_name SINR-Sum --target_type scoremap --num_workers 0 --out "$E/fixed_sm"
run python -m evaluation.eval_fixed_discriminative $D --checkpoint "$W/fixed_hm/best_coord_model.pth" \
    --metric_name SNR-Cov --target_type tx2_PL --num_workers 0 --out "$E/fixed_hm"
run python -m evaluation.eval_fixed_diffusion --mode select $D --metric_name SINR-Cap --num_workers 0 \
    --candidates "$W/fixed_diff/best_metric_model.pth" "$W/fixed_diff/checkpoint_epoch1.pth" --steps 2 --batch 4 \
    --out "$E/fixed_diff"
run python -m evaluation.eval_fixed_diffusion --mode test $D --metric_name SINR-Cap --num_workers 0 \
    --checkpoint "$W/fixed_diff/best_metric_model.pth" --samples 10 --steps 2 --batch 5 --out "$E/fixed_diff"
run python -m evaluation.eval_fixed_diffusion --mode report --metric_name SINR-Cap --out "$E/fixed_diff"
run python -m evaluation.eval_twinfield $D --radionet_path $S --checkpoint "$W/twinfield/best_coord_model.pth" \
    --metric_name SNR-Cov --out "$E/twinfield"
run python -m evaluation.eval_sumobj $D --radionet_path $S --checkpoint "$W/objfield/best_select_model.pth" \
    --metric_name SINR-Sum --field_target sinr --out "$E/objfield"
run python -m evaluation.eval_sumobj $D --radionet_path $S --exact_target --metric_name SINR-Sum \
    --field_target combined_PL --out "$E/exact_sumfield"
run python -m evaluation.select_hdbscan $D --radionet_path $S --checkpoint "$W/objfield/best_select_model.pth" \
    --metric_name SINR-Sum --field_target sinr --out "$E/hdbscan_objfield"
run python -m evaluation.eval_twindiff $D --radionet_path $S --checkpoint "$W/twindiff/best_metric.pt" \
    --metric_name SINR-Sum --prediction_type x0 --ks 1 5 --inference_steps 2 --device cpu --out "$E/twindiff"
run python -m evaluation.eval_twindiff --report --metric_name SINR-Sum --out "$E/twindiff"
run python -m evaluation.eval_valuefield $D --radionet_path $S --value_run "$W/value" --partners \
    "$W/partner88/checkpoint_epoch1.pth" "$W/fixed_sm/best_metric_model.pth" "$W/fixed_sm/best_metric_model.pth" \
    "$W/fixed_sm/best_metric_model.pth" --kinds single --out "$E/valuefield"
run python -m evaluation.eval_valuefield --report --out "$E/valuefield"

# baselines
run python -m baselines.grid_fixed $D --strides 1,5,31 --budgets 1,100 --out "$E/grid_fixed"
run python -m baselines.grid_fixed --report --out "$E/grid_fixed"
run python -m baselines.grid_joint $D --radionet_path $S --strides 15,31 --budgets 1,50 --batch 8 --block 16 \
    --out "$E/grid_joint"
run python -m baselines.grid_joint --report --out "$E/grid_joint"
run python -m baselines.greedy $D --out "$E/greedy"

# analyses
run python -m analysis.gt_cross --setting fixed $D --out "$E/gt_cross_fixed"
run python -m analysis.gt_cross --setting joint $D --radionet_path $S --out "$E/gt_cross_joint"
run python -m analysis.sensitivity --setting fixed $D --out "$E/sens_fixed"
run python -m analysis.sensitivity --setting fixed --report --out "$E/sens_fixed"
run python -m analysis.sensitivity --setting joint $D --radionet_path $S --device cpu --batch_size 8 --max_maps 1 \
    --out "$E/sens_joint"
run python -m analysis.sensitivity --setting joint --report --out "$E/sens_joint"
# timing (one map, one repetition, small budgets)
cat > "$W/timing_models.json" <<EOF
{"heatmap": {"SNR-Cov": "$W/fixed_hm/best_coord_model.pth"},
 "scoremap": {"SINR-Sum": "$W/fixed_sm/best_metric_model.pth"},
 "fixed_diffusion": {"SINR-Cap": "$W/fixed_diff/best_metric_model.pth"},
 "twinfield_l2": {"SNR-Cov": "$W/twinfield/best_coord_model.pth"},
 "objfield": {"SINR-Sum": "$W/objfield/best_select_model.pth"},
 "twindiff_x0": {"SINR-Sum": "$W/twindiff/best_metric.pt"},
 "valuefield": {"value_run": "$W/value",
                "partners": ["$W/partner88/checkpoint_epoch1.pth", "$W/fixed_sm/best_metric_model.pth",
                             "$W/fixed_sm/best_metric_model.pth", "$W/fixed_sm/best_metric_model.pth"]}}
EOF
run python -m timing.run_timing $D --radionet_path $S --models "$W/timing_models.json" \
    --objectives SNR-Cov SINR-Sum SINR-Cap --maps 3 --reps 1 --diffusion_steps 2 --inference_steps 2 \
    --budgets scoremap=1,5 fixed_diffusion=1,3 grid_fixed=31 random_fixed=1,5 twindiff_x0=1,3 \
    valuefield=single:1:1,four-head:3:5 grid_joint=31 random_joint=pairs1,pairs3,sites3 --out "$E/timing"
run python -m timing.run_timing --report --out "$E/timing"
echo "all smoke tests passed ($W)"
