# FUSION_Filter_IMM

**PAI-SG Phase 11 `IMM Filter` - first-pass (S) check passed: it runs and does better than a simple reference on simple data**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| IMM Filter | `state_spatial.state_estimation` | non_learning | not_applicable | pass | 0.613 | 1 / 1 |

## Method

Constant-velocity + two coordinated-turn models on a manoeuvring target. Reference: single constant-velocity Kalman filter.

Paper: Blom & Bar-Shalom, The interacting multiple model algorithm for systems with Markovian switching coefficients, IEEE TAC 1988

## Results

Data: simulated trajectories / IMU signals with known ground truth (seeded).

Value: skill = 1 - error / error of the simple reference (higher is better, 0 = no gain).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `cpu_fu_imm` | 0.613 | 0.000 | 0.050 | - | pass |

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| pos_rmse_m | 4.3829 |
| ref_pos_rmse_m | 11.312 |
| repeat_identical | True |
| peak_vram_gb | 0.0 |

</details>

S rule: completed, finite output, the repeated run gives the same result, value >= minimum (fixed before the run). Nothing is trained.

## Weights

No weights are released: the algorithm has none.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_filters.py --model imm --name cpu_fu_imm
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
