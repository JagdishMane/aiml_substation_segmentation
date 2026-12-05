# Intelligent Substation Inspection

**Semantic segmentation of 15 classes of electrical substation equipment, embedded in an uncertainty-aware agentic inspection framework.**

AAI-590 Capstone Project &middot; Master of Science in Applied Artificial Intelligence &middot; Shiley-Marcos School of Engineering, University of San Diego.
Authors: Jagdish Mane, Sanjay B G, George David.

---

## Overview

Routine inspection of high-voltage electrical substations is manual, slow, costly, and exposes technicians to energized equipment. This project builds the perception layer for a semi-automated inspection system by framing equipment recognition as **semantic segmentation** — assigning every pixel in a photograph to one of fifteen equipment classes or to background.

We train and compare encoder–decoder segmentation networks on the *Semantically Annotated 15-Class Ground-Truth Dataset for Substation Equipment* (Gomes et al., 2023), then position the best model as one component of a larger **uncertainty-aware agentic inspection framework** that uses LangGraph conditional orchestration, selective LLM reasoning, and human review to decide how much verification each prediction warrants.

## Key results

- **Best model:** U-Net with an ImageNet-pretrained ResNet-34 encoder, enhanced augmentation, and direct-stretch resizing (checkpoint at epoch 59).
- **Held-out test performance:** foreground mean IoU **0.496**, foreground mean Dice **0.65**, pixel accuracy **0.96**.
- U-Net beat SegFormer-B0 by ~3.3 foreground-mIoU points on the test set, winning 13 of 15 foreground classes, at the cost of ~7&times; more parameters (24.4M vs 3.7M).
- Large, well-represented classes segment well (breaker IoU 0.80, power transformer 0.71, recloser 0.69); rare, thin, or infrequently photographed classes remain hard (open-blade disconnect switch 0.19, fuse disconnect switch 0.24).
- With background occupying ~92% of all pixels, pixel accuracy (>95.8% for every model) is a misleading measure — **foreground mean IoU is the primary metric**.

## Data source

This project uses the **Semantically Annotated 15-Class Ground Truth Dataset for Substation Equipment** (Gomes, 2023), published on Zenodo under the CC BY 4.0 license. It contains 1,660 substation images with ~50,700 annotated objects across 15 equipment classes plus background.

- Dataset record: https://zenodo.org/records/7884270
- DOI: [10.5281/zenodo.7884270](https://doi.org/10.5281/zenodo.7884270)
- Direct download (about 1.84 GB): [substation-semantic-dataset.zip](https://zenodo.org/records/7884270/files/substation-semantic-dataset.zip?download=1)

The 15 equipment classes: open- and closed-blade disconnect switches, open- and closed-tandem disconnect switches, tripolar disconnect switch, breaker, fuse disconnect switch, glass-disc and porcelain-pin insulators, muffle, lightning arrester, recloser, and power, current, and potential transformers.

To download the archive, run [notebooks/01_data_preparation.ipynb](notebooks/01_data_preparation.ipynb). It saves the zip to `data/raw/` when run locally, or to Google Drive (`MyDrive/`) when run in Colab, and verifies it against the checksum published on Zenodo.

## Repository structure

```
aiml_substation_segmentation/
├── notebooks/
│   ├── 01_data_preparation.ipynb                  # Download & checksum-verify the Zenodo archive
│   ├── 02_substation_Semantic_Segmentation_EDA_V1.ipynb  # Exploratory analysis & data-quality checks
│   ├── 03_model_training_and_evaluation.ipynb     # U-Net (ResNet-34) training & evaluation
│   ├── 04_deeplabv3plus.ipynb                      # DeepLabV3+ training & evaluation
│   ├── 05_segformer_b0.ipynb                       # SegFormer-B0 (MiT-B0) training & evaluation
│   └── 06_uncertainty_calibration_segformer.ipynb # Pixel-level uncertainty estimation on SegFormer-B0
├── app/                                            # Uncertainty-aware agentic inspection application
│   ├── app.py                                      # Streamlit UI (inspection, review, reporting)
│   ├── agent_graph.py                              # LangGraph conditional inspection workflow
│   ├── segmentation_service.py                     # Loads the selected U-Net and runs inference
│   ├── uncertainty_service.py                      # Frozen-policy uncertainty assessment & routing
│   ├── validation_tools.py                         # Local image/mask consistency checks
│   ├── llm_service.py                              # Selective, evidence-grounded LLM explanation
│   ├── auth.py                                     # Argon2 + SQLite accounts, roles, audit log
│   ├── performance_tracker.py                      # Local SQLite event log
│   ├── requirements.txt                            # Application dependencies
│   └── artifacts/                                  # Model checkpoint + frozen policy (not committed)
├── src/
│   ├── data/                                       # Data-handling code
│   └── model/                                      # Model code
└── README.md
```

The `data/` directory (the ~1.84 GB downloaded dataset) is git-ignored and recreated by notebook `01`. The `app/artifacts/` model files, the app's `substation-semantic-dataset/` images, and the runtime `*.sqlite3` stores are also git-ignored.

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `01_data_preparation` | Downloads the substation dataset archive from Zenodo and verifies it against the published checksum. |
| `02_substation_Semantic_Segmentation_EDA_V1` | Exploratory data analysis: archive inspection, annotation-to-mask validation, EXIF-orientation resolution, duplicate detection, and class-imbalance quantification. |
| `03_model_training_and_evaluation` | Trains and evaluates the **U-Net** (ResNet-34 encoder) with standard segmentation metrics (mean IoU, per-class IoU, Dice, pixel accuracy). |
| `04_deeplabv3plus` | End-to-end training and evaluation of a **DeepLabV3+** decoder (ASPP) as an additional architecture. |
| `05_segformer_b0` | End-to-end training and evaluation of **SegFormer-B0** (hierarchical MiT-B0 Transformer encoder + all-MLP decoder). |
| `06_uncertainty_calibration_segformer` | Pixel-level **uncertainty estimation** (softmax confidence, entropy) on the trained SegFormer-B0 checkpoint, toward calibrated predictive uncertainty for the inspection framework. |

## Methodology

- **Preprocessing:** EXIF-aware decoding, RGB conversion, resize to 640&times;640 (masks via nearest-neighbour), ImageNet normalization. Two resizing schemes compared — *letterbox* (aspect-preserving pad, ignore-index 255) and *direct stretch*.
- **Split:** acquisition-group-aware 70/15/15 (1,177 / 257 / 226 images) that keeps same-site photos and the one byte-identical duplicate pair on the same side, preventing train/test leakage.
- **Loss:** equal-weight combination of class-weighted cross-entropy (inverse-square-root pixel frequency, capped at 10) and a foreground Dice term.
- **Training:** 60 epochs, batch size 4, mixed precision, AdamW (encoder LR 1e-4, decoder LR 1e-3, weight decay 1e-4), two warmup epochs, cosine decay, seed 42. Best checkpoint by validation foreground mean IoU.
- **Comparison:** each backbone evaluated under three matched configurations — baseline/letterbox, enhanced-augmentation/letterbox, enhanced-augmentation/direct-stretch — so differences are attributable to architecture and configuration.

## Uncertainty-aware agentic inspection application (`app/`)

The segmentation model is the perception layer of a larger **local-first** inspection system, implemented as a Streamlit application under [app/](app/):

- **LangGraph orchestration** ([app/agent_graph.py](app/agent_graph.py)) — a directed graph of validation, routing, local verification, optional explanation, and human-review nodes. Reliable predictions proceed directly to reporting; uncertain ones are routed through verification.
- **Segmentation service** ([app/segmentation_service.py](app/segmentation_service.py)) — loads the selected **U-Net ResNet-34** checkpoint and metadata and runs EXIF-aware stretch-resize inference to produce logits and a prediction mask.
- **Uncertainty service** ([app/uncertainty_service.py](app/uncertainty_service.py)) — verifies a SHA-256-pinned **frozen policy**, applies temperature calibration, scores region and omission uncertainty, and routes each inspection to a *LOW / MODERATE / HIGH* verification priority.
- **Local validation** ([app/validation_tools.py](app/validation_tools.py)) — image/mask consistency checks (palette, dimensions, pixel accounting) without asserting visual correctness.
- **Selective LLM reasoning** ([app/llm_service.py](app/llm_service.py)) — a Google Gemini explanation invoked only on eligible uncertain routes, strictly as an evidence-grounded interpreter of structured results, never as a source of visual truth. Configured via `GEMINI_API_KEY` / `GEMINI_MODEL`.
- **Auth & human-in-the-loop** ([app/auth.py](app/auth.py)) — Argon2-hashed accounts over SQLite, role-based access (admin / reviewer / viewer), sessions with lockout, an audit log, and a Human Review tab whose assessments are appended alongside the automated conclusion.
- **Performance tracking** ([app/performance_tracker.py](app/performance_tracker.py)) — a local SQLite event log that records no images, prompts, or API keys.
- **Responsible AI** — transparency, provenance, auditability, human oversight, controlled LLM use, and explicit uncertainty communication as cross-cutting concerns.

### Running the application

```bash
cd app
pip install -r requirements.txt
python auth.py setup-admin        # create the first administrator account (no default credentials)
streamlit run app.py
```

> **Note:** the application expects the trained model files under `app/artifacts/models/`
> (`best.pt` + `selected_segmentation_model.json`) and the frozen uncertainty policy at
> `app/artifacts/uncertainty/deployment_policy_frozen.json`, plus dataset imagery under
> `app/substation-semantic-dataset/`. These artifacts are **not** committed to the
> repository and must be supplied locally. The SQLite stores
> (`inspection_auth.sqlite3`, `human_reviews.sqlite3`, `inspection_performance.sqlite3`)
> are created in `app/` at runtime.

## Reproducing the work

1. Run `notebooks/01_data_preparation.ipynb` to fetch and verify the dataset.
2. Run `notebooks/02_...EDA...` to reproduce the exploratory analysis and data-quality checks.
3. Train and evaluate models with notebooks `03` (U-Net), `04` (DeepLabV3+), and `05` (SegFormer-B0).
4. Run `notebooks/06_uncertainty_calibration_segformer.ipynb` for pixel-level uncertainty estimation on the trained SegFormer-B0 checkpoint.

The notebooks are written to run in Google Colab (dataset mounted from Google Drive) and locally. Core dependencies: PyTorch / torchvision, `segmentation-models-pytorch>=0.4.0`, and `albumentations`.

5. Run the inspection application — see [Running the application](#running-the-application) above.

## Full report

The complete capstone write-up — abstract, data summary, literature review, methodology, results, system architecture, and conclusions — is maintained as a separate document (*AAI590 Capstone Report: Substation Segmentation*) and is not committed to this repository.

## References

- Gomes, A. A. P., et al. (2023). *A semantically annotated 15-class ground truth dataset for substation equipment to train semantic segmentation models.* Data, 8(7), 118. https://doi.org/10.3390/data8070118
- Ronneberger, O., Fischer, P., & Brox, T. (2015). *U-Net: Convolutional networks for biomedical image segmentation.* MICCAI.
- Xie, E., et al. (2021). *SegFormer: Simple and efficient design for semantic segmentation with Transformers.* NeurIPS.
- Chen, L.-C., et al. (2018). *Encoder-decoder with atrous separable convolution for semantic image segmentation.* ECCV.
- Iakubovskii, P. (2019). *Segmentation Models PyTorch.* https://github.com/qubvel/segmentation_models.pytorch
