# Deployment2Tx

Code for the paper:

> **Learning Conditional and Joint Transmitter Placement from City Maps**  
> Çağkan Yapar

## Overview

This repository provides the training and evaluation code for placing a second transmitter given a first one
(**Fixed-1Tx**) and for placing two transmitters jointly (**Joint-2Tx**) from a city map, under the objectives of
the paper (SNR coverage, SINR coverage, SINR sum, SINR and SNR capacity).

- **Fixed-1Tx** (Section 6.1): a heatmap model (radio map of the optimal Tx2 site, argmax decoding), a score map
  model (the objective of every Tx2 site; top-K shortlist) and a diffusion model (radio map of the optimal Tx2 site,
  best of N samples). The models take the city map and the radio map of Tx1.
- **Joint-2Tx**:
  - **TwinField** (Section 6.2): the two radio maps of the optimal pair, one per output channel, decoded by argmax;
  - **SumField** and **ObjField** (Section 6.3): the combined pathloss map, or the SINR or capacity map, of the
    optimal pair, from which two sites are extracted with HDBSCAN;
  - **TwinDiff** (Section 6.4): a diffusion model that generates both radio maps; best of N candidates;
  - **ValueField** (Section 6.5): value networks predict the best objective attainable with a transmitter at each
    site; the best-valued sites are paired with partners proposed by the Fixed-1Tx score map models.
- **Baselines** (Section 6.6): grid search, random search and greedy placement.

## Dataset

**RadioMapSeer-Deployment, two-transmitter part** (`RadioMapSeerDeployment2Tx`): 60,000 city maps with the
optimal pairs of the four joint objectives, the Fixed-1Tx score maps of seven objectives, and the value maps.
It is available on the IEEE DataPort page of RadioMapSeer-Deployment: https://doi.org/10.21227/wjwa-th03

The scripts read the dataset in its published layout:

- `--data_root`: the folder `RadioMapSeerDeployment2Tx` (with `maps.csv`, `objectives.csv`, `Joint2Tx/`,
  `Fixed1Tx/` and `ValueMaps/`);
- `--buildings_dir`: the folder of the city maps (`<id>.png`, from `buildings.zip` of the same page).

The training, validation and test splits are those of `maps.csv` (48,000 / 6,000 / 6,000 maps). Every script
accepts the objectives by their paper names or by their generator names:

| Setting | Paper name | Generator name |
|---|---|---|
| Joint-2Tx | SNR-Cov | `constr_cov_gc0.2` |
| Joint-2Tx | SINR-Cov | `sinr_cov_N-84.0_G0.0` |
| Joint-2Tx | SINR-Sum | `sinr_sum_N-84.0` |
| Joint-2Tx | SINR-Cap | `cap_sinr_N-84.0` |
| Fixed-1Tx | SNR-Cov | `constr_cov_gc-84.0` |
| Fixed-1Tx | SINR-Cov0, SINR-Cov5, SINR-Cov10 | `sinr_cov_N-84.0_G0.0`, `..._G5.0`, `..._G10.0` |
| Fixed-1Tx | SINR-Sum | `sinr_sum_N-84.0` |
| Fixed-1Tx | SNR-Cap | `cap_constr_N-84.0` |
| Fixed-1Tx | SINR-Cap | `cap_sinr_N-84.0` |
| ValueField partner | SNR-Cov-88 | `constr_cov_gc-88.0` |

SNR-Cov-88 is the Fixed-1Tx form of the joint SNR-Cov objective (coverage threshold −88 dBm): its data are the
stored SNR-Cov rows of the value maps, with the radio map of the row's anchor as Tx1.

## Repository Structure

```
Deployment2Tx/
├── data/
│   ├── release.py                 # reader of the published dataset (tables, images, value maps, splits)
│   ├── dataset_fixed.py           # Fixed-1Tx data (also the SNR-Cov-88 partner data)
│   ├── dataset_joint.py           # TwinField, SumField and ObjField data
│   └── dataset_value.py           # value-network data (cached crops and targets)
├── models/
│   ├── saipp_net.py               # SAIPP-Net (RadioNet) propagation model
│   ├── discriminative.py          # DeepXL and DC-Net (150x150), value network
│   ├── fixed_tx1_model_utils.py   # input-channel patches of the Fixed-1Tx models
│   ├── diffusion.py               # diffusion U-Net (Fixed-1Tx)
│   └── diffusion_2tx.py           # diffusion U-Net with two output channels (TwinDiff)
├── training/
│   ├── train_fixed.py             # Fixed-1Tx heatmap and score map models, SNR-Cov-88 partner
│   ├── train_fixed_diffusion.py   # Fixed-1Tx diffusion models
│   ├── train_twinfield.py         # TwinField
│   ├── train_field.py             # SumField and ObjField (with select_sumobj.py)
│   ├── train_twindiff.py          # TwinDiff (with twindiff_common.py)
│   ├── train_value.py             # value networks (with value_learning.py)
│   ├── objectives.py              # objectives of a pair of radio maps
│   ├── losses.py                  # loss functions
│   └── hooks.py                   # resume state, checkpoint selection, final weights
├── evaluation/
│   ├── eval_fixed_discriminative.py   # Table 7
│   ├── eval_fixed_diffusion.py        # Table 8 (checkpoint selection, test, report)
│   ├── eval_twinfield.py              # Table 10
│   ├── eval_sumobj.py                 # Table 10 (SumField, ObjField and the exact-target checks)
│   ├── select_hdbscan.py              # HDBSCAN settings (Section 6.3)
│   ├── eval_twindiff.py               # Tables 10 and 11
│   ├── eval_valuefield.py             # Tables 10 and 12
│   ├── value_pipeline.py              # the ValueField deployment request
│   ├── eval_utils.py, joint_eval_utils.py, sumobj_lib.py, hdbscan_extract.py, twindiff_reporting.py
├── baselines/
│   ├── grid_fixed.py              # Fixed-1Tx grid and random search (Tables 7 and 9)
│   ├── grid_joint.py              # Joint-2Tx grid and random search (Tables 10 and 13)
│   └── greedy.py                  # greedy two-transmitter placement
├── analysis/
│   ├── gt_cross.py                # reference cross tables (Tables 2 and 3)
│   ├── sensitivity.py             # sensitivity to location errors (Table 4, Fig. 3)
│   ├── objective_difficulty.py    # Table 14
│   └── sensitivity_fixed_core.py, sensitivity_joint_core.py, radionet_batched.py
├── timing/
│   ├── run_timing.py              # time per map of every method (Table 15)
│   ├── requests.py                # the timed placement requests
│   └── protocol.py                # maps, repetitions, order, synchronization, precision
├── tests/
│   ├── make_mock_release.py       # small synthetic dataset
│   └── run_smoke.sh               # runs every script on it (CPU)
├── LICENSE
├── README.md
└── requirements.txt
```

## Requirements

```
torch >= 1.13
torchvision
numpy
Pillow
scikit-learn >= 1.3
```

Install: `pip install -r requirements.txt`. The paper's models were trained and evaluated with PyTorch on single
NVIDIA GPUs (Quadro RTX 6000). All commands are run from the repository root.

### SAIPP-Net Checkpoint

A pre-trained SAIPP-Net checkpoint is required for the validation of most models during training, for ranking
candidate placements, for the radio maps of the ValueField anchors and for scoring Joint-2Tx placements. Place it at
`checkpoints/saipp_net.pt` or specify via `--radionet_path`. Fixed-1Tx placements are scored with the score maps of
the dataset.

## Training

The commands give the settings of the paper (Table 6). `R` and `B` stand for the two data folders:

```bash
R=RadioMapSeerDeployment2Tx
B=buildings
```

### Fixed-1Tx

```bash
# heatmap model (target: radio map of the optimal Tx2 site); one run per objective
python -m training.train_fixed --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --target_type tx2_PL --save_dir runs/fixed_heatmap_SINR-Sum

# score map model; one run per objective
python -m training.train_fixed --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --target_type scoremap --save_dir runs/fixed_scoremap_SINR-Sum

# SNR-Cov partner of ValueField at -88 dBm
python -m training.train_fixed --data_root $R --buildings_dir $B --metric_name SNR-Cov-88 \
    --target_type scoremap --save_dir runs/partner88

# diffusion model; the paper trained one 400-epoch and one 800-epoch run per objective
python -m training.train_fixed_diffusion --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --num_epochs 800 --save_dir runs/fixed_diffusion_e800_SINR-Sum
```

Defaults: DC-Net, 200 epochs, batch 16, learning rate 0.01 with cosine decay, validation on 1,000 maps every 5
epochs (heatmap and score map); 400 epochs, batch 16, AdamW with learning rate 1e-4 and weight decay 1e-5 (diffusion).

### Joint-2Tx

```bash
# TwinField, L2 loss (the paper used --num_epochs 800 for SINR-Cap)
python -m training.train_twinfield --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --loss_l2_weight 1e7 --save_dir runs/twinfield_L2_SINR-Sum

# TwinField, Stage-2 loss
python -m training.train_twinfield --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --loss_l2_weight 0 --loss_ms_ssim_weight 8.4e6 --loss_tv_weight 1e3 --loss_focal_weight 1e7 \
    --save_dir runs/twinfield_S2_SINR-Sum

# SumField (combined pathloss map) and ObjField (SINR map; capacity map for SINR-Cap)
python -m training.train_field --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --field_target combined_PL --save_dir runs/sumfield_SINR-Sum
python -m training.train_field --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --field_target sinr --save_dir runs/objfield_SINR-Sum

# TwinDiff, x0- or epsilon-prediction
python -m training.train_twindiff --data-root $R --buildings-dir $B --metric-name SINR-Sum \
    --prediction-type x0 --save-dir runs/twindiff_x0_SINR-Sum

# value networks: data cache once, then the five networks (four objectives and the four-output network "all")
python -m training.train_value --prepare --data_root $R --buildings_dir $B --run runs/value
python -m training.train_value --worker SINR-Sum --run runs/value
```

Defaults: DeepXL, 400 epochs, batch 16, learning rate 0.01 (TwinField) or 1e-3 (SumField, ObjField) with cosine
decay; TwinDiff: 400 epochs, batch 8, AdamW with learning rate 1e-4 and weight decay 1e-5; value networks: 400
epochs, batch 16, AdamW with learning rate 1e-3 and weight decay 1e-4.

### Checkpoints

Every model is selected by its placement quality on validation maps during training (Section 7). The files used
in the paper:

| Model | File |
|---|---|
| Fixed-1Tx heatmap and score map | `best_metric_model.pth` |
| SNR-Cov-88 partner | `checkpoint_epoch200.pth` (no `best_metric_model.pth` is written for this objective) |
| Fixed-1Tx diffusion | the best of four candidates, chosen with `evaluation/eval_fixed_diffusion.py --mode select` |
| TwinField | `best_metric_model.pth` |
| SumField, ObjField | `best_select_model.pth` (validation every `R4_EVAL_EVERY` = 10 epochs, HDBSCAN 90/5) |
| TwinDiff | `best_metric.pt` |
| Value networks | `networks/<name>/best_select.pt` |

A run that stops (for example at a time limit) continues from `full_state.pth` when started again with the same
command; the file can be deleted after the run.

## Evaluation

```bash
# Fixed-1Tx heatmap and score map models (Table 7)
python -m evaluation.eval_fixed_discriminative --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --target_type scoremap --checkpoint runs/fixed_scoremap_SINR-Sum/best_metric_model.pth \
    --out results/fixed_scoremap_SINR-Sum

# Fixed-1Tx diffusion (Table 8): selection on the validation maps, test in chunks, report
python -m evaluation.eval_fixed_diffusion --mode select --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --candidates runs/fixed_diffusion_e400_SINR-Sum/best_metric_model.pth \
        runs/fixed_diffusion_e400_SINR-Sum/checkpoint_epoch400.pth \
        runs/fixed_diffusion_e800_SINR-Sum/best_metric_model.pth \
        runs/fixed_diffusion_e800_SINR-Sum/checkpoint_epoch800.pth \
    --out results/fixed_diffusion_SINR-Sum
python -m evaluation.eval_fixed_diffusion --mode test --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --checkpoint runs/fixed_diffusion_e800_SINR-Sum/best_metric_model.pth --chunk 0 --num_chunks 6 \
    --out results/fixed_diffusion_SINR-Sum
python -m evaluation.eval_fixed_diffusion --mode report --metric_name SINR-Sum --out results/fixed_diffusion_SINR-Sum

# TwinField (Table 10)
python -m evaluation.eval_twinfield --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --checkpoint runs/twinfield_L2_SINR-Sum/best_metric_model.pth --out results/twinfield_L2_SINR-Sum

# SumField and ObjField with the paper's HDBSCAN settings (Table 10); --exact_target gives the check rows
python -m evaluation.eval_sumobj --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --field_target combined_PL --checkpoint runs/sumfield_SINR-Sum/best_select_model.pth \
    --out results/sumfield_SINR-Sum
python -m evaluation.eval_sumobj --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --field_target combined_PL --exact_target --out results/exact_sumfield_SINR-Sum

# HDBSCAN setting of a model, chosen on the validation maps (Section 6.3)
python -m evaluation.select_hdbscan --data_root $R --buildings_dir $B --metric_name SINR-Sum \
    --field_target combined_PL --checkpoint runs/sumfield_SINR-Sum/best_select_model.pth \
    --out results/hdbscan_sumfield_SINR-Sum

# TwinDiff, N = 1 ... 100 (Tables 10 and 11)
python -m evaluation.eval_twindiff --data_root $R --buildings_dir $B --metric_name SINR-Sum --prediction_type x0 \
    --checkpoint runs/twindiff_x0_SINR-Sum/best_metric.pt --chunk 0 --num_chunks 4 \
    --out results/twindiff_x0_SINR-Sum
python -m evaluation.eval_twindiff --report --metric_name SINR-Sum --out results/twindiff_x0_SINR-Sum

# ValueField, all objectives, both network kinds and the five budgets (Tables 10 and 12)
python -m evaluation.eval_valuefield --data_root $R --buildings_dir $B --value_run runs/value \
    --partners runs/partner88/checkpoint_epoch200.pth runs/fixed_scoremap_SINR-Cov0/best_metric_model.pth \
        runs/fixed_scoremap_SINR-Sum/best_metric_model.pth runs/fixed_scoremap_SINR-Cap/best_metric_model.pth \
    --shard 0 --num_shards 12 --out results/valuefield
python -m evaluation.eval_valuefield --report --out results/valuefield

# search baselines and greedy placement
python -m baselines.grid_fixed --data_root $R --buildings_dir $B --out results/grid_fixed
python -m baselines.grid_fixed --report --out results/grid_fixed
python -m baselines.grid_joint --data_root $R --buildings_dir $B --city_start 0 --city_end 500 \
    --out results/grid_joint
python -m baselines.grid_joint --report --out results/grid_joint
python -m baselines.greedy --data_root $R --buildings_dir $B --out results/greedy
```

### Analyses

```bash
# reference cross tables (Tables 2 and 3)
python -m analysis.gt_cross --setting joint --data_root $R --buildings_dir $B --out results/gt_cross_joint
python -m analysis.gt_cross --setting fixed --data_root $R --buildings_dir $B --out results/gt_cross_fixed

# sensitivity to transmitter-location errors (Table 4, Fig. 3); fixed: CPU, joint: GPU, in shards
python -m analysis.sensitivity --setting joint --data_root $R --buildings_dir $B --shard 0 --num_shards 8 \
    --out results/sens_joint
python -m analysis.sensitivity --setting joint --report --out results/sens_joint

# share of the gap to the optimum that each method closes (Table 14), from a CSV of the methods' means
python -m analysis.objective_difficulty --means means.csv \
    --sensitivity results/sens_fixed/fixed_summary.json results/sens_joint/joint_summary.json
```

### Timing

```bash
# time per map of every method under the paper's protocol (Table 15), on one GPU
python -m timing.run_timing --data_root $R --buildings_dir $B --models timing_models.json --out results/timing
python -m timing.run_timing --report --out results/timing
```

`timing_models.json` lists the checkpoints by method and objective. A method without an entry is skipped; the grid
and random searches need none. For example (one objective per method; the paper timed all of them):

```json
{"heatmap":         {"SINR-Sum": "runs/fixed_heatmap_SINR-Sum/best_metric_model.pth"},
 "scoremap":        {"SINR-Sum": "runs/fixed_scoremap_SINR-Sum/best_metric_model.pth"},
 "fixed_diffusion": {"SINR-Sum": "runs/fixed_diffusion_e800_SINR-Sum/best_metric_model.pth"},
 "twinfield_l2":    {"SINR-Sum": "runs/twinfield_L2_SINR-Sum/best_metric_model.pth"},
 "twinfield_s2":    {"SINR-Sum": "runs/twinfield_S2_SINR-Sum/best_metric_model.pth"},
 "sumfield":        {"SINR-Sum": "runs/sumfield_SINR-Sum/best_select_model.pth"},
 "objfield":        {"SINR-Sum": "runs/objfield_SINR-Sum/best_select_model.pth"},
 "twindiff_x0":     {"SINR-Sum": "runs/twindiff_x0_SINR-Sum/best_metric.pt"},
 "valuefield":      {"value_run": "runs/value",
                     "partners": ["runs/partner88/checkpoint_epoch200.pth",
                                  "runs/fixed_scoremap_SINR-Cov0/best_metric_model.pth",
                                  "runs/fixed_scoremap_SINR-Sum/best_metric_model.pth",
                                  "runs/fixed_scoremap_SINR-Cap/best_metric_model.pth"]}}
```

The protocol is that of the paper (`timing/protocol.py`): maps 34584, 5808 and 9569; for every configuration
(method, objective, budget) and map one untimed warm-up and three timed requests, in a seeded random order;
garbage collection and an empty CUDA cache before each request; a GPU-synchronized timer; the median per map and
the mean of the three medians; FP32 without TF32 and four CPU threads. A request starts from the decoded city map in
CPU memory (Fixed-1Tx: also the Tx1 site and its FP32 radio map, computed once per map before timing) and ends with
the coordinates on the CPU. It contains every SAIPP-Net call the method needs to choose its placement: the
shortlist of the score map, the best of N samples, the ValueField pipeline and the searches (`timing/requests.py`
describes each request). The budgets are those of Table 15; `--budgets METHOD=LIST` changes them, for example
`--budgets scoremap=1,10 twindiff_x0=1,10`. Each method writes `timing_<method>.json` with the time, placement and
SAIPP-Net batch sizes of every request.

The requests return the placements of the evaluation scripts; where candidates are ranked with fresh SAIPP-Net radio
maps, a near-tie can rarely resolve differently. The paper's times were measured with request code that called the
dataset generator's modules (the SAIPP-Net calls, and the Fixed-1Tx scoring on the CPU) and compiled scoring kernels
for the Joint-2Tx grid search; the requests here use the modules of this repository, so their times can differ from
the paper's. The exhaustive search, the baseline of the speedups, is part of the dataset generator and is not
included.

Scripts that take `--chunk`/`--num_chunks`, `--shard`/`--num_shards` or `--city_start`/`--city_end` split the
6,000 test maps into independent jobs; their report mode merges the parts. Each script prints its table rows and
writes the per-map results (`.npz`, `.csv`) and a summary (`.json`).

## Paper → Code Mapping

| Paper | Script | Notes |
|---|---|---|
| Tables 2 and 3 (reference cross tables) | `analysis/gt_cross.py` | Joint-2Tx: SAIPP-Net fields clipped to [0, 1]; Fixed-1Tx: stored score maps |
| Table 4, Fig. 3 (sensitivity) | `analysis/sensitivity.py` | r = 1, 2, 3, 5, 10, 15, 20; common cohort |
| Table 6 (training settings) | `training/*.py` | defaults of the scripts; see Training |
| Table 7 (Fixed-1Tx heatmap and score map) | `evaluation/eval_fixed_discriminative.py` | `--target_type tx2_PL` (heatmap), `scoremap` (K = 1, 5, 10, 50, 200); search rows: `baselines/grid_fixed.py` |
| Table 8 (Fixed-1Tx diffusion) | `evaluation/eval_fixed_diffusion.py` | N = 1, 5, 10, 20, 50, 100 |
| Table 9 (Fixed-1Tx grid search) | `baselines/grid_fixed.py` | strides 5 to 31 |
| Table 10 (Joint-2Tx overview) | `evaluation/eval_twinfield.py`, `eval_sumobj.py`, `eval_twindiff.py`, `eval_valuefield.py` | search rows: `baselines/grid_joint.py` (`sites1`: random pair, `sites50`: about 100 random sites) |
| Table 11 (TwinDiff budgets) | `evaluation/eval_twindiff.py` | N = 1, 5, 10, 25, 50, 100 |
| Table 12 (ValueField) | `evaluation/eval_valuefield.py` | (k, K) = (1, 1), (2, 2), (3, 5), (5, 10), (10, 20); Sites, Anchors and Random site |
| Table 13 (Joint-2Tx grid search) | `baselines/grid_joint.py` | strides 5 to 31 |
| Section 6.3 (HDBSCAN settings) | `evaluation/select_hdbscan.py` | rule fixed before the search |
| Greedy placement (Sections 1, 4.4, 6.6, 9) | `baselines/greedy.py` | from the value maps |
| Table 14 (objective difficulty) | `analysis/objective_difficulty.py` | from the means of the other tables and the 1-px loss of `analysis/sensitivity.py` |
| Table 15 (time per map) | `timing/run_timing.py` | maps 34584, 5808, 9569; the exhaustive-search rows (and Table 16) come from the dataset generator, which is not included |

## Architectures

| Model | Network | Parameters |
|---|---|---|
| Fixed-1Tx heatmap and score map, SNR-Cov-88 partner | DC-Net, two input channels | 14.07 M |
| Value networks | DC-Net, one input channel, sigmoid output | 14.06 M |
| TwinField, SumField, ObjField | DeepXL | 52.94 M |
| Fixed-1Tx diffusion, TwinDiff | diffusion U-Net of the single-transmitter study | 63.08 M |
| SAIPP-Net (propagation model) | RadioNet | 25.87 M |

## Citation

```bibtex
@misc{yapar2026deployment2tx,
  title  = {Learning Conditional and Joint Transmitter Placement from City Maps},
  author = {Yapar, {\c{C}}a{\u{g}}kan},
  year   = {2026}
}
```

The single-transmitter study and its code: [Deployment1Tx](https://github.com/CagkanYapar/Deployment1Tx).

## License

MIT License. See [LICENSE](LICENSE) for details.
