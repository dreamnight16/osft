# OSFT: Orthogonal Subspace Fine-Tuning for TopologyGAN

[English](#english) | [中文](#中文)

<a name="english"></a>
## English

### Overview

OSFT is a research prototype for parameter-efficient fine-tuning of a pretrained TopologyGAN generator (`main/model/topologygan.py`, `TopologyGANGenerator`). For selected conv/deconv/linear layers it applies an SVD to the pretrained weight matrix $W$ and splits it into a fixed principal subspace and an adaptable residual subspace:

```
W = U Σ Vᵀ
W_r = U_r Σ_r V_rᵀ                      (frozen)
dW  = U_nr Σ_nr V_nrᵀ                   (residual basis)
W_OSFT = W_r + (U_nr + A·B)(V_nr + C·D)ᵀ
```

The rank $r$ is the smallest rank whose retained squared singular-value energy is at least $\tau$ (default 0.80). `A`, `B`, `C`, `D` are low-rank trainable adapters (rank ≤ 8 by default) applied to the left and right residual singular-vector factors. All non-OSFT generator parameters (BatchNorm, SE-ResNet convolutions, biases outside the replaced layers) are frozen by `apply_osft_to_generator`. Training combines reconstruction, GAN and physics losses (`main/model/physics_loss.py`) with two regularizers over the OSFT layers: an orthogonality penalty on $U_r^T U_{nr}$ and $V_r^T V_{nr}$, and a squared Frobenius penalty on the residual weight.

| Component | Location |
| --- | --- |
| Configuration (`OSFTConfig`) | `main/osft/config.py` |
| SVD decomposition (`SVDWeightDecomposer`, `decompose_model`) | `main/osft/decomposer.py` |
| OSFT layers and replacement (`apply_osft_to_generator`, `OrthogonalSubspaceConv2d`, `OrthogonalSubspaceConvTranspose2d`, `OrthogonalSubspaceLinear`) | `main/osft/subspace_layers.py` |
| Training (`OSFTTrainer`, `apply_svd_decomposition`, `train_step`, `train`) | `main/osft/trainer.py` |
| Physics losses (`VolumeFractionLoss`, `SurrogateComplianceLoss`, `StressFieldLoss`, `PhysicsConstraintLoss`) | `main/model/physics_loss.py` |
| Data loading (`TopologyDataset`, `create_dataloaders`) | `main/utils/data_loader.py` |

Default `OSFTConfig.target_layers`: `["deconv", "d1", "d2", "d3", "d4", "e1", "e2", "e3"]`; layer names are matched by segment.

![E2 singular-value threshold scan](results/final/E2_tau_scan.png)

*Stored result figure `results/final/E2_tau_scan.png` (E2, threshold scan). MSE is flat over approximately $\tau = 0.65$–$0.95$; connectivity (β0) and hole (β1) preservation fall to zero at $\tau \ge 0.65$ and $\tau \ge 0.30$ respectively in this scan. The stored figure has an empty compliance-error panel; see `results/final/E2_tau_scan_results.json` for the numeric data.*

### Status

- Research prototype; no API stability or release guarantee. The repository has no CLI for `main/osft/trainer.py`; it defines a Python API used by scripts and tests.
- Unit tests: 134 passed on CPU (see [Verification](#verification)).
- The experiment results below were produced before this documentation pass and were not re-run. Values are copied from the JSON artifacts in `results/`; items that exist only in `docs/notes/` are labelled as notes-only.
- Full experiments require CUDA, the pretrained checkpoint and datasets that are not included in the repository.

### Results

Documented protocol for the main comparison: synthetic Cantilever data (7-channel, 64×128), 3 seeds × 5 methods × 50 epochs (`docs/notes/FULL_EXPERIMENT_REPORT.md`). Means are from `results/final_eval.json`; CKA from `results/final/E5_cka_results.json`; parameter counts from `results/final/E10_efficiency_results.json`.

| Metric | Pre-trained | Full FT | LoRA-r8 | Adapter | OSFT |
| --- | --- | --- | --- | --- | --- |
| MSE ↓ | 0.2481 | 0.2027 ± 0.0072 | 0.2498 | 0.1981 | 0.1822 ± 0.0081 |
| SSIM ↑ | 0.0543 | 0.0573 ± 0.0027 | 0.0525 | 0.0646 | 0.0723 ± 0.0129 |
| IOU ↑ | 0.3565 | 0.3008 ± 0.0201 | 0.3423 | 0.3289 | 0.3561 ± 0.0885 |
| CKA vs pretrained | 1.000 | 0.532 | 0.797 | — | 0.895 |
| Trainable parameters | — | 79,281,665 | 2,057,952 | 1,093,537 | 523,153 |

- Relative to the pretrained model, OSFT MSE is 26.6% lower and IOU is approximately unchanged (0.3561 vs 0.3565). Full FT IOU is 15.6% below the pretrained value (0.3008 vs 0.3565).
- OSFT trainable parameters are 523,153, i.e. 0.66% of the 79,281,665-parameter full generator (99.34% fewer trainable parameters than Full FT). E10 reports `trainable_pct` = 2.95% because it divides by the 17,742,353 parameters tracked in the decomposed OSFT configuration (frozen principal/residual factors plus adapters), not by the full generator size.
- In E10, GPU memory and per-epoch time were higher for OSFT (3.52 GB, 8.97 s) than for Full FT (1.66 GB, 8.48 s). OSFT reduces trainable parameters, not measured memory or step time in this setup.
- Cross-domain synthetic-to-real results (`results/real/e1_real_results.json`): pretrained IOU 0.2145; Full FT IOU 0.4315 ± 0.0089, MSE 0.3027; OSFT IOU 0.2289 ± 0.0992, MSE 0.3424 ± 0.0312; Adapter IOU 0.1944. OSFT does not match Full FT under this domain shift.

### Mechanism and design decisions

The working hypothesis is that the leading singular subspace of the pretrained weights carries structural priors, and that fine-tuning updates concentrated there can degrade them. OSFT keeps $W_r$ fixed and restricts adaptation to the residual factors through low-rank adapters.

- **Why SVD splitting rather than adding adapters only?** The pretrained principal component is preserved exactly (not approximated) while the residual is adapted. The cost is a one-time SVD per target layer and storage of both $W_r$ and the residual factors; E10 measures higher GPU memory for OSFT than Full FT.
- **Why low-rank adapters on both residual factors?** They bound the number of trainable parameters (523K in the E10 configuration). The update is limited to the residual subspace of dimension $n-r$ and to adapter rank ≤ 8. With larger $\tau$, the residual dimension shrinks and less capacity is available; with smaller $\tau$, more capacity remains but less of the principal subspace is protected.
- **Default $\tau = 0.80$.** E2 scanned 17 values in [0.10, 0.99] (`results/final/E2_tau_scan_results.json`). MSE has a minimum of 0.2477 at $\tau = 0.80$, but stays between 0.248 and 0.250 across $\tau = 0.65$–$0.95$, so the scan supports 0.80 as a selected value rather than a sharply identified optimum.
- **Gradient-flow measurement (E4).** Across 50 epochs and 9 tracked layers, the mean squared residual-gradient energy ratio was $\eta = 0.0054$ (range 0.0046–0.0071; `results/final/E4_gradient_flow_results.json`), i.e. about 99.5% of the physical gradient energy lies in the principal subspace. A naive estimate from the unretained energy fraction $1-\tau = 0.20$ would give $\eta \approx 0.20$, about 37× larger. That estimate is a heuristic reference, not a fitted baseline.
- **Alternatives present in the repository:** Full fine-tuning, LoRA-r8 and bottleneck adapters are implemented under `main/baselines/` and compared in E1. No EWC or Fisher-information implementation is present, and no diffusion baseline is implemented.

![E4 gradient projection ratio](results/final/E4_gradient_flow.png)

*Stored result figure `results/final/E4_gradient_flow.png`: measured residual-subspace gradient projection ratio $\eta$ over 50 epochs; the dashed line marks 0.8.*

### Installation

```bash
git clone https://github.com/dreamnight16/osft.git
cd osft
pip install -e .

# Development tools
pip install -e ".[dev]"

# Optional visualization dependencies
pip install -e ".[viz]"
```

Requirements: Python ≥ 3.10, PyTorch ≥ 2.0 (`torch`), NumPy, SciPy, Matplotlib, Pillow, and `solidspy` for FEM validation. `pyproject.toml` restricts setuptools package discovery to `main*` and requires `solidspy>=1.0` (the latest PyPI release is 1.1.0.post1). Experiment drivers in `main/experiments/run_all.py` construct `torch.device("cuda")` directly; GPU runs are required for those experiments.

### Quick Start

No datasets are stored in the repository or on Hugging Face. Generate synthetic data for a pipeline run, or generate SIMP topology data:

```bash
# Synthetic 7-channel data (default: 500 samples, 64x128, data/synthetic_train.npy)
python scripts/generate_synthetic_data.py --n-samples 500 --output data/synthetic_train.npy

# SIMP cantilever data (writes data/cantilever_train.npy)
python scripts/generate_simp_data.py --problems "Cantilever" --n-samples 300 --workers 4 --output-dir data
```

Download the pretrained generator checkpoint (317 MB):

```bash
huggingface-cli download DreamNight16/osft-weights quickstart/pretrained_generator.pt --local-dir checkpoints
# -> checkpoints/quickstart/pretrained_generator.pt
```

Run the E1 comparison suite (CUDA required; writes `E1_main_results.json` under `--results_dir`):

```bash
python -m main.experiments.run_all --exp E1 \
  --data data/synthetic_train.npy \
  --pretrained checkpoints/quickstart/pretrained_generator.pt \
  --results_dir results/repro --seeds 3 --epochs 50
```

`run_all.py` accepts `--exp` (comma-separated IDs from 1–12 or E1–E12, or `all`), `--data`, `--data_test`, `--results_dir`, `--pretrained`, `--seeds` and `--epochs`. For the SIMP Cantilever script, which expects `data/cantilever_train.npy` and `checkpoints/quickstart/pretrained_generator.pt`:

```bash
python scripts/run_e1_simp.py --all   # flags: --train --eval --fem --all
```

### Experiments and evidence

| ID | Source in repository | Reported result |
| --- | --- | --- |
| E1 | `results/final_eval.json`, `results/simp_e1/e1_results.json` | Synthetic benchmark table above; SIMP Cantilever results in `results/simp_e1/`. |
| E2 | `results/final/E2_tau_scan_results.json`, `results/final/E2_tau_scan.png` | 17 thresholds; MSE minimum 0.2477 at $\tau=0.80$; flat 0.248–0.250 over 0.65–0.95. |
| E4 | `results/final/E4_gradient_flow_results.json` | Mean $\eta=0.0054$ (0.0046–0.0071), 9 layers, 50 epochs. |
| E5 | `results/final/E5_cka_results.json` | CKA vs pretrained: OSFT 0.895, Full FT 0.532, LoRA 0.797; decoder layer d2: OSFT 0.940 vs Full FT 0.090. |
| E6 | `results/final/E6_svd_dynamics_results.json` | Average effective rank 189.7 → 141.7 (Full FT, −25.3%) vs 189.7 → 149.4 (OSFT, −21.2%); 4.1 percentage-point difference. |
| E10 | `results/final/E10_efficiency_results.json` | Parameter counts, GPU memory and per-epoch time as quoted above. |
| E11 | `results/phase2/E11_fem_validation_fixed.json` | FEM compliance error: pretrained 0.838, Full FT 1.054, OSFT 1.899; volume-fraction error: 0.424, 0.298, 0.279. |
| E3 | `results/phase2/E3_betti_ablation.json` | Full-Betti variant preserves β0/β1 (1.0); main and residual ablations report 0.0 preservation. |
| E13 | `results/scaling/E13-R/scaling_summary.json`, `results/scaling/E13-S/scaling_summary.json` | Real data: OSFT has lower MSE at epochs 5 and 10 and at 300; Full FT is lower at 30–200 (U-shape, 3 seeds). Synthetic data: OSFT lower only at epoch 100; Full FT lower at 5, 10, 30, 50 and 300. |
| E14 | `results/e14_layer_freeze/layer_freeze.json` | Stored variants range IOU 0.3427–0.3572. The d3-only IOU 0.483 (+35% vs 0.357) appears only in `docs/notes/`; no corresponding raw JSON is in `results/`. |
| E16 | `docs/notes/` only | Fisher–SVD Pearson correlation ρ = 0.117 across 11 layers is reported in the notes; no computation script or raw JSON was found in the repository. |
| E_Jac | `results/phase2/E_Jac_jacobian.json` | Effective rank 199.9 (OSFT), 159.3 (Full FT), 181.4 (pretrained); computed with 2 samples. |

### Project Structure

```
osft/
├── main/
│   ├── osft/                 # config.py, decomposer.py, subspace_layers.py, trainer.py, checkpoint.py
│   ├── model/                # topologygan.py (TopologyGANGenerator, TopologyGANDiscriminator), physics_loss.py
│   ├── baselines/            # full_finetune.py, lora.py, adapter.py
│   ├── eval/                 # metrics.py, spectral.py, latent_geometry.py, fem_validator.py, visualize.py
│   ├── utils/                # data_loader.py, fem_solver.py, logger.py
│   └── experiments/run_all.py
├── scripts/                  # data generation, experiment and evaluation scripts
├── tests/                    # pytest suite
├── results/                  # stored JSON and PNG experiment artifacts
├── data/                     # preview images; .npy datasets are git-ignored
└── docs/                     # blog drafts and research notes (Chinese)
```

### Data and Model Weights

- **Checkpoints**: [huggingface.co/DreamNight16/osft-weights](https://huggingface.co/DreamNight16/osft-weights). Checked on 2026-12-20, the repository contains checkpoints (`quickstart/pretrained_generator.pt`, `physics_pretrain/`, `real_pretrain_300ep/`, `physics_latent/`, `taylor_gan/`, `vf_conditioned/`) and no dataset files.
- **Dataset format**: one row per sample, `7 * H * W` float values with H=64, W=128, in channel order: 0 volume fraction (input), 1 von Mises stress (input), 2 strain energy (input), 3 topology density (target), 4 boundary conditions (condition), 5 load_x (condition), 6 load_y (condition). Input channels 0–2 and target 3 are min–max normalized in `TopologyDataset`; condition channels 4–6 are not normalized (`main/utils/data_loader.py`).
- **Dataset generation/conversion**: `scripts/generate_synthetic_data.py`, `scripts/generate_simp_data.py` (MBB Beam, L-Beam, Bridge, Cantilever), and `scripts/convert_dataset.py` (TopologyGAN CSV to 7-channel .npy).

### Verification

Last checked: 2026-12-20 on Windows, Python 3.14.3, PyTorch 2.12.0+cu130, CUDA available (NVIDIA GeForce RTX 5070 Ti Laptop GPU, 12 GB).

- `python -m pip install -e . --no-deps` in a test virtual environment: exit 0; `python -m pip install -e . --dry-run`: exit 0. The editable install failed before this pass because setuptools discovered top-level packages `data`, `main`, `results` and `tmp_ckpt`, and `solidspy>=1.2` had no matching PyPI release; both metadata issues are fixed in `pyproject.toml`/`requirements.txt`.
- `PYTHONPATH=main python -m pytest -q`: 134 passed in 46.49 s, exit 0.
- `python -m main.experiments.run_all --help`: exit 0.
- `ruff check main/ tests/ scripts/`: exit 1, 941 findings with ruff 0.15.17. The CI lint job is not green; lint findings were not changed in this documentation pass.
- Full training and evaluation runs were not re-executed. They require CUDA, checkpoints downloaded from Hugging Face, and local datasets; reported numbers are copied from the artifacts listed in [Experiments and evidence](#experiments-and-evidence), and notes-only items are marked. Training logic and test assertions were not modified.

### Limitations

1. **Cross-domain transfer.** Synthetic-to-real: OSFT IOU 0.2289 ± 0.0992 vs Full FT 0.4315 ± 0.0089 (`results/real/e1_real_results.json`; rounded to 0.22 vs 0.40 in older notes). OSFT requires the fine-tuning domain to match the pretraining domain in the experiments run so far.
2. **Dependence on pretraining quality and budget.** In E13-R (real data, 3 seeds), OSFT MSE is lower at epochs 5, 10 and 300, while Full FT is lower at 30–200; in E13-S (synthetic) OSFT is lower only at epoch 100. Results do not support a general claim that OSFT matches or exceeds Full FT at every pretraining budget.
3. **FEM compliance.** E11 reports OSFT compliance error 1.899, higher than Full FT 1.054 and pretrained 0.838, although OSFT has the lowest volume-fraction error (0.279). Lower MSE/IOU error does not imply better FEM compliance in this experiment.
4. **No memory or speed advantage measured.** In E10, OSFT uses 3.52 GB and 8.97 s/epoch vs Full FT 1.66 GB and 8.48 s/epoch. The method targets trainable-parameter count, not runtime or VRAM.
5. **Layer-set dependence of parameter counts.** 523,153 trainable parameters corresponds to the E10 configuration. Other experiment configurations freeze different layer sets (notes mention 540K for Standard OSFT and 9 layers in gradient tracking), so 523K should not be treated as universal.
6. **Evidence boundaries.** E2: MSE plateau means the threshold optimum is weak. E14 d3-only and E16 Fisher–SVD correlation are notes-only. E_Jac uses 2 samples. E3 finds no β0/β1 preservation for the ablated variants. E6's 4.1 percentage-point difference is modest over 50 epochs. E4's 37× factor compares against a heuristic estimate, not a fitted baseline.
7. **Scope.** The repository contains GAN baselines only; no diffusion or EWC implementation is included.

### Citation

```bibtex
@software{peng2026osft,
  author = {Zhiwei Peng},
  title = {{OSFT}: Orthogonal Subspace Fine-Tuning for Physics-Constrained TopologyGAN},
  year = {2026},
  url = {https://github.com/dreamnight16/osft},
}
```

### License

MIT — see [LICENSE](LICENSE).

---

<a name="中文"></a>
## 中文

### 概览

OSFT 是一个用于 TopologyGAN 预训练生成器参数高效微调的研究原型（`main/model/topologygan.py` 中的 `TopologyGANGenerator`）。它对选定的卷积、转置卷积与全连接层权重矩阵 $W$ 做 SVD，将权重拆分为固定的主子空间和可训练的残差子空间：

```
W = U Σ Vᵀ
W_r = U_r Σ_r V_rᵀ                      （冻结）
dW  = U_nr Σ_nr V_nrᵀ                   （残差基）
W_OSFT = W_r + (U_nr + A·B)(V_nr + C·D)ᵀ
```

秩 $r$ 取保留奇异值平方能量达到 $\tau$（默认 0.80）的最小秩。`A`、`B`、`C`、`D` 是施加在左右残差奇异向量因子上的低秩可训练适配器（默认秩 ≤ 8）。`apply_osft_to_generator` 会冻结所有非 OSFT 层参数（BatchNorm、SE-ResNet 卷积、被替换层之外的 bias）。训练损失由重建、GAN 与物理损失（`main/model/physics_loss.py`）组成，并在 OSFT 层上附加两项正则：$U_r^T U_{nr}$ 与 $V_r^T V_{nr}$ 的正交惩罚，以及残差权重的 Frobenius 范数平方惩罚。

| 组件 | 位置 |
| --- | --- |
| 配置（`OSFTConfig`） | `main/osft/config.py` |
| SVD 分解（`SVDWeightDecomposer`、`decompose_model`） | `main/osft/decomposer.py` |
| OSFT 层与替换（`apply_osft_to_generator`、`OrthogonalSubspaceConv2d`、`OrthogonalSubspaceConvTranspose2d`、`OrthogonalSubspaceLinear`） | `main/osft/subspace_layers.py` |
| 训练（`OSFTTrainer`、`apply_svd_decomposition`、`train_step`、`train`） | `main/osft/trainer.py` |
| 物理损失（`VolumeFractionLoss`、`SurrogateComplianceLoss`、`StressFieldLoss`、`PhysicsConstraintLoss`） | `main/model/physics_loss.py` |
| 数据加载（`TopologyDataset`、`create_dataloaders`） | `main/utils/data_loader.py` |

`OSFTConfig.target_layers` 默认值为 `["deconv", "d1", "d2", "d3", "d4", "e1", "e2", "e3"]`，按层名片段匹配。

![E2 奇异值阈值扫描](results/final/E2_tau_scan.png)

*仓库已有结果图 `results/final/E2_tau_scan.png`（E2 阈值扫描）。MSE 在 $\tau \approx 0.65$–$0.95$ 区间基本持平；本次扫描中连通性 β0 与孔洞 β1 保持率分别在 $\tau \ge 0.65$、$\tau \ge 0.30$ 后降为 0。图中柔度误差面板为空，数值以 `results/final/E2_tau_scan_results.json` 为准。*

### 状态

- 研究原型，不保证 API 稳定性或正式发布。`main/osft/trainer.py` 是 Python API，由脚本和测试调用，没有命令行入口。
- 单元测试：CPU 上 134 项通过（见“验证”）。
- 下文结果产生于本次文档修改之前，本次没有重跑实验；数值复制自 `results/` 中的 JSON 产物，仅存在于 `docs/notes/` 的内容会明确标注“仅笔记报告”。
- 完整实验需要 CUDA、预训练检查点和本地数据集，仓库不包含数据集。

### 结果

主对比实验的文档记录设置为：合成悬臂梁数据（7 通道，64×128），3 个随机种子 × 5 种方法 × 50 epoch（`docs/notes/FULL_EXPERIMENT_REPORT.md`）。均值来自 `results/final_eval.json`，CKA 来自 `results/final/E5_cka_results.json`，参数量来自 `results/final/E10_efficiency_results.json`。

| 指标 | 预训练 | 全量微调 | LoRA-r8 | Adapter | OSFT |
| --- | --- | --- | --- | --- | --- |
| MSE ↓ | 0.2481 | 0.2027 ± 0.0072 | 0.2498 | 0.1981 | 0.1822 ± 0.0081 |
| SSIM ↑ | 0.0543 | 0.0573 ± 0.0027 | 0.0525 | 0.0646 | 0.0723 ± 0.0129 |
| IOU ↑ | 0.3565 | 0.3008 ± 0.0201 | 0.3423 | 0.3289 | 0.3561 ± 0.0885 |
| 相对预训练的 CKA | 1.000 | 0.532 | 0.797 | — | 0.895 |
| 可训参数 | — | 79,281,665 | 2,057,952 | 1,093,537 | 523,153 |

- 相对预训练模型，OSFT 的 MSE 降低 26.6%，IOU 基本持平（0.3561 对 0.3565）；全量微调的 IOU 比预训练低 15.6%（0.3008 对 0.3565）。
- OSFT 可训参数 523,153，占完整生成器 79,281,665 个参数的 0.66%（相对全量微调可训参数减少 99.34%）。E10 中的 `trainable_pct` 为 2.95%，分母是分解配置跟踪的 17,742,353 个参数（冻结的主/残差因子加适配器），不是完整生成器参数量。
- E10 中 OSFT 的显存和单 epoch 耗时高于全量微调：3.52 GB、8.97 s 对 1.66 GB、8.48 s。该方法降低的是可训参数量，在该设置下没有带来显存或速度优势。
- 合成到真实跨域结果（`results/real/e1_real_results.json`）：预训练 IOU 0.2145；全量微调 IOU 0.4315 ± 0.0089、MSE 0.3027；OSFT IOU 0.2289 ± 0.0992、MSE 0.3424 ± 0.0312；Adapter IOU 0.1944。该跨域设置下 OSFT 未达到全量微调水平。

### 机制与设计取舍

工作假设是：预训练权重的主奇异子空间承载结构先验，集中在该子空间的微调更新会破坏这些先验。OSFT 固定 $W_r$，只通过低秩适配器更新残差因子。

- **为何做 SVD 拆分而不是只加适配器？** 预训练主成分被精确保留，只有残差部分参与适配。代价是每个目标层需要一次性 SVD，并同时保存 $W_r$ 与残差因子；E10 实测 OSFT 显存高于全量微调。
- **为何在两侧残差因子上使用低秩适配器？** 用于限制可训参数规模（E10 配置为 523K）。可表达的更新受残差子空间维度 $n-r$ 和适配器秩 ≤ 8 约束。$\tau$ 越大，残差维度越小、可训容量越低；$\tau$ 越小，容量越大但受保护的主子空间越少。
- **默认 $\tau = 0.80$。** E2 扫描了 [0.10, 0.99] 内 17 个阈值（`results/final/E2_tau_scan_results.json`）。MSE 在 $\tau=0.80$ 处最低（0.2477），但在 0.65–0.95 区间都在 0.248–0.250 之间，因此 0.80 是扫描选出的取值，并非尖锐的唯一最优。
- **梯度流测量（E4）。** 50 个 epoch、9 个被跟踪层上，残差梯度能量比均值为 $\eta = 0.0054$（范围 0.0046–0.0071；`results/final/E4_gradient_flow_results.json`），即约 99.5% 的物理梯度能量落在主子空间。按未保留能量比例 $1-\tau = 0.20$ 粗略估计会得到 $\eta \approx 0.20$，约为实测值的 37 倍；该估计只是启发式参照，不是拟合基线。
- **仓库中已有的替代方法：** `main/baselines/` 实现了全量微调、LoRA-r8 和瓶颈 Adapter，并在 E1 中比较。仓库没有 EWC 或 Fisher 信息矩阵实现，也没有扩散模型基线。

![E4 梯度投影比例](results/final/E4_gradient_flow.png)

*仓库已有结果图 `results/final/E4_gradient_flow.png`：50 个 epoch 测得的残差子空间梯度投影比 $\eta$；虚线为 0.8 参考线。*

### 安装

```bash
git clone https://github.com/dreamnight16/osft.git
cd osft
pip install -e .

# 开发工具
pip install -e ".[dev]"

# 可选可视化依赖
pip install -e ".[viz]"
```

环境要求：Python ≥ 3.10、PyTorch ≥ 2.0、NumPy、SciPy、Matplotlib、Pillow，以及用于 FEM 验证的 `solidspy`。`pyproject.toml` 将 setuptools 包发现范围限制为 `main*`，并要求 `solidspy>=1.0`（PyPI 最新版本为 1.1.0.post1）。`main/experiments/run_all.py` 中部分实验直接构造 `torch.device("cuda")`，运行这些实验需要 GPU。

### 快速开始

仓库和 Hugging Face 都不存放数据集。合成数据可直接生成，SIMP 拓扑数据也可用脚本生成：

```bash
# 合成 7 通道数据（默认 500 样本、64x128，输出 data/synthetic_train.npy）
python scripts/generate_synthetic_data.py --n-samples 500 --output data/synthetic_train.npy

# SIMP 悬臂梁数据（输出 data/cantilever_train.npy）
python scripts/generate_simp_data.py --problems "Cantilever" --n-samples 300 --workers 4 --output-dir data
```

下载预训练生成器检查点（317 MB）：

```bash
huggingface-cli download DreamNight16/osft-weights quickstart/pretrained_generator.pt --local-dir checkpoints
# 得到 checkpoints/quickstart/pretrained_generator.pt
```

运行 E1 对比实验（需要 CUDA；结果写入 `--results_dir` 下的 `E1_main_results.json`）：

```bash
python -m main.experiments.run_all --exp E1 \
  --data data/synthetic_train.npy \
  --pretrained checkpoints/quickstart/pretrained_generator.pt \
  --results_dir results/repro --seeds 3 --epochs 50
```

`run_all.py` 支持 `--exp`（1–12 或 E1–E12 的逗号分隔列表，或 `all`）、`--data`、`--data_test`、`--results_dir`、`--pretrained`、`--seeds`、`--epochs`。SIMP 悬臂梁脚本默认读取 `data/cantilever_train.npy` 与 `checkpoints/quickstart/pretrained_generator.pt`：

```bash
python scripts/run_e1_simp.py --all   # 可用参数：--train --eval --fem --all
```

### 实验与证据

| 编号 | 仓库内来源 | 报告结果 |
| --- | --- | --- |
| E1 | `results/final_eval.json`、`results/simp_e1/e1_results.json` | 上表合成基准；SIMP 悬臂梁结果见 `results/simp_e1/`。 |
| E2 | `results/final/E2_tau_scan_results.json`、`results/final/E2_tau_scan.png` | 17 个阈值；$\tau=0.80$ 处 MSE 最低 0.2477；0.65–0.95 区间保持在 0.248–0.250。 |
| E4 | `results/final/E4_gradient_flow_results.json` | 均值 $\eta=0.0054$（0.0046–0.0071），9 层、50 epoch。 |
| E5 | `results/final/E5_cka_results.json` | 相对预训练的 CKA：OSFT 0.895、全量微调 0.532、LoRA 0.797；解码层 d2：OSFT 0.940 对全量微调 0.090。 |
| E6 | `results/final/E6_svd_dynamics_results.json` | 平均有效秩 189.7 → 141.7（全量微调，−25.3%），对 189.7 → 149.4（OSFT，−21.2%），相差 4.1 个百分点。 |
| E10 | `results/final/E10_efficiency_results.json` | 参数、显存与单 epoch 耗时见上。 |
| E11 | `results/phase2/E11_fem_validation_fixed.json` | FEM 柔度误差：预训练 0.838、全量微调 1.054、OSFT 1.899；体积分数误差：0.424、0.298、0.279。 |
| E3 | `results/phase2/E3_betti_ablation.json` | 完整 Betti 版本保持 β0/β1（1.0）；主/残差消融的保持率为 0.0。 |
| E13 | `results/scaling/E13-R/scaling_summary.json`、`results/scaling/E13-S/scaling_summary.json` | 真实数据：第 5、10、300 epoch OSFT 的 MSE 更低，第 30–200 epoch 全量微调更低（U 型，3 种子）；合成数据：仅第 100 epoch OSFT 更低，第 5、10、30、50、300 epoch 全量微调更低。 |
| E14 | `results/e14_layer_freeze/layer_freeze.json` | 已有变体 IOU 范围 0.3427–0.3572；d3-only IOU 0.483（相对 0.357 提升 35%）只出现在 `docs/notes/`，`results/` 中没有对应原始 JSON。 |
| E16 | 仅 `docs/notes/` | 11 层 Fisher–SVD 的 Pearson 相关 ρ = 0.117 仅见于笔记；仓库中未找到对应计算脚本或原始 JSON。 |
| E_Jac | `results/phase2/E_Jac_jacobian.json` | 有效秩：OSFT 199.9、全量微调 159.3、预训练 181.4；仅使用 2 个样本。 |

### 项目结构

见英文部分 [Project Structure](#project-structure)。

### 数据与模型权重

- **检查点**：[huggingface.co/DreamNight16/osft-weights](https://huggingface.co/DreamNight16/osft-weights)。2026-12-20 核查时，该仓库只包含检查点（`quickstart/pretrained_generator.pt`、`physics_pretrain/`、`real_pretrain_300ep/`、`physics_latent/`、`taylor_gan/`、`vf_conditioned/`），没有数据集文件。
- **数据格式**：每样本一行，共 `7 * H * W` 个浮点数（H=64，W=128），通道顺序为：0 体积分数（输入）、1 von Mises 应力（输入）、2 应变能（输入）、3 拓扑密度（目标）、4 边界条件（条件）、5 load_x（条件）、6 load_y（条件）。`TopologyDataset` 对输入通道 0–2 和目标通道 3 做 min–max 归一化，条件通道 4–6 不归一化（`main/utils/data_loader.py`）。
- **数据生成/转换**：`scripts/generate_synthetic_data.py`、`scripts/generate_simp_data.py`（支持 MBB Beam、L-Beam、Bridge、Cantilever）与 `scripts/convert_dataset.py`（TopologyGAN CSV 转为 7 通道 .npy）。

### 验证

最近一次检查：2026-12-20，Windows，Python 3.14.3，PyTorch 2.12.0+cu130，CUDA 可用（NVIDIA GeForce RTX 5070 Ti Laptop GPU，12 GB）。

- 测试虚拟环境中 `python -m pip install -e . --no-deps`：退出码 0；`python -m pip install -e . --dry-run`：退出码 0。本次修改前可编辑安装失败，原因是 setuptools 将 `data`、`main`、`results`、`tmp_ckpt` 识别为多个顶层包，且 `solidspy>=1.2` 无匹配的 PyPI 版本；这两处元数据问题已在 `pyproject.toml`/`requirements.txt` 中修复。
- `PYTHONPATH=main python -m pytest -q`：134 项通过，耗时 46.49 s，退出码 0。
- `python -m main.experiments.run_all --help`：退出码 0。
- `ruff check main/ tests/ scripts/`：退出码 1，ruff 0.15.17 报告 941 项问题。CI 的 lint 任务当前未通过；本次文档修改未处理这些问题。
- 未重新执行完整训练与评估。它们需要 CUDA、从 Hugging Face 下载的检查点以及本地数据集；上文数值复制自“实验与证据”列出的产物，仅笔记报告的项目已标注。算法逻辑与测试断言未修改。

### 局限

1. **跨域迁移**：合成到真实数据时，OSFT IOU 为 0.2289 ± 0.0992，全量微调为 0.4315 ± 0.0089（`results/real/e1_real_results.json`；旧笔记中四舍五入为 0.22 对 0.40）。在已做实验中，OSFT 依赖微调域与预训练域一致。
2. **对预训练质量与预算的依赖**：E13-R（真实数据，3 种子）中，第 5、10、300 epoch OSFT 的 MSE 更低，第 30–200 epoch 全量微调更低；E13-S（合成数据）中仅第 100 epoch OSFT 更低。结果不支持“任意预训练预算下 OSFT 都持平或优于全量微调”的概括。
3. **FEM 柔度**：E11 中 OSFT 柔度误差为 1.899，高于全量微调 1.054 与预训练 0.838，虽然 OSFT 体积分数误差最低（0.279）。该实验中 MSE/IOU 更低并不意味着 FEM 柔度更好。
4. **未测得显存或速度优势**：E10 中 OSFT 为 3.52 GB、8.97 s/epoch，全量微调为 1.66 GB、8.48 s/epoch。方法优化的是可训参数量，而非运行时间或显存。
5. **参数量依赖层集合**：523,153 个可训参数对应 E10 配置；其他实验配置冻结的层集合不同（笔记中 Standard OSFT 为 540K，梯度跟踪为 9 层），因此 523K 不是所有配置的通用值。
6. **证据边界**：E2 的 MSE 平台说明阈值最优性较弱；E14 d3-only 与 E16 Fisher–SVD 相关仅见笔记；E_Jac 只用了 2 个样本；E3 中消融变体未表现出 β0/β1 保持；E6 的 4.1 个百分点差异在 50 epoch 下较有限；E4 的 37 倍因子对比的是启发式估计，不是拟合基线。
7. **范围**：仓库只包含 GAN 基线，不包含扩散模型或 EWC 实现。

### 引用

```bibtex
@software{peng2026osft,
  author = {Zhiwei Peng},
  title = {{OSFT}: Orthogonal Subspace Fine-Tuning for Physics-Constrained TopologyGAN},
  year = {2026},
  url = {https://github.com/dreamnight16/osft},
}
```

### 许可

MIT — 详见 [LICENSE](LICENSE)。
