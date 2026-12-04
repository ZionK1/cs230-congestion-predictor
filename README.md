### Stanford CS230 Final Project

# ResCBAM-GPDL: Multi-Scale Attention for Congestion Prediction

**Author:** Zion Kang (`zkang@stanford.edu`)

`ResCBAM-GPDL` is a 1.36M-parameter attention-augmented U-Net for fast post-placement routing congestion prediction on **CircuitNet-N14** (14nm FinFET). By pairing Residual-CBAM attention blocks, an ASPP dilated bottleneck, full U-Net skip connections, and a metric-aligned composite loss (MSE + $L_1$ + SSIM + spatial gradient), it catches narrow routing hotspots around large macros without waiting hours for full Place-and-Route (PnR) runs.

## Key Results (3,544 Held-Out N14 Test Layouts)

| Model | NRMS ↓ | SSIM ↑ | Peak RMSE ↓ | Top-5% Recall ↑ | Hotspot F1 ↑ | PR-AUC ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **GPDL + MSE (Baseline)** | 0.0395 | 0.7997 | 0.0945 | 31.3% | 0.1490 | 0.1044 |
| **ResCBAM-GPDL (Ours)** | **0.0315** | **0.8404** | **0.0839** | **41.5%** | **0.3036** | **0.2161** |

## Repository Structure

- `models/res_cbam_gpdl.py` — `ResCBAM-GPDL` architecture (Residual-CBAM stages, ASPP bottleneck, full skips, bilinear decoding).
- `stream_pack_n14.py` & `make_dev_split.py` — Streaming CircuitNet-N14 dataset packer and floorplan-grouped 90/10 train/dev split.
- `train.py` & `train_custom.py` — Training scripts for the `GPDL` baseline and `ResCBAM-GPDL`.
- `train_idea3_idea4.py` — Controlled $2\times 2$ architecture $\times$ loss ablation and `ResCBAM v2` experiments.
- `eval_idea1.py`, `eval_idea2.py`, `eval_idea3_idea4.py` — Evaluation scripts for hotspot detection, CBAM attention maps, per-design breakdown (`zero-riscy`, `openc910-1`, `Vortex-large`), and ablation plots.

## Quick Start

```bash
# 1. Stream-pack CircuitNet-N14 features and labels
python stream_pack_n14.py

# 2. Train baseline GPDL and ResCBAM-GPDL (50k iterations)
python train.py --task congestion_gpdl
python train_custom.py

# 3. Evaluate hotspot metrics, attention maps, and per-design breakdown
python eval_idea1.py
python eval_idea2.py
```

## Acknowledgments

Built on the [CircuitNet 2.0](https://github.com/circuitnet/CircuitNet) routability benchmark (CC BY-NC 4.0).
