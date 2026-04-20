# Assignment 2 – Auditing Content Moderation AI for Bias, Adversarial Robustness & Safety

**Course:** Responsible & Explainable AI – FAST-NUCES  
**Dataset:** [Jigsaw Unintended Bias in Toxicity Classification](https://www.kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification)

---

## Overview

This repository implements a five-part pipeline that audits a BERT-based content moderation classifier for demographic bias, adversarial vulnerability, and production readiness.

| Part | Notebook | Description |
|------|----------|-------------|
| 1 | `part1.ipynb` | Baseline DistilBERT toxicity classifier (fine-tuning, metrics, threshold selection) |
| 2 | `part2.ipynb` | Bias audit – measuring disparity between high-black and reference (white) cohorts |
| 3 | `part3.ipynb` | Adversarial attacks – character-level evasion & label-flipping poisoning |
| 4 | `part4.ipynb` | Bias mitigation – reweighing, threshold optimisation, oversampling |
| 5 | `part5.ipynb` | Three-layer production guardrail pipeline demonstration |

The standalone moderation pipeline class lives in **`pipeline.py`**.

---

## Environment

| Item | Value |
|------|-------|
| Python | 3.10 |
| GPU (training) | NVIDIA T4 (Google Colab / Kaggle free tier) |
| CUDA | 12.1 |
| Training time (Part 1, 3 epochs) | ~25–35 min on T4 |

---

## Repository Structure

```
.
├── part1.ipynb          # Baseline classifier
├── part2.ipynb          # Bias audit
├── part3.ipynb          # Adversarial attacks
├── part4.ipynb          # Mitigation techniques
├── part5.ipynb          # Guardrail pipeline demo
├── pipeline.py          # ModerationPipeline class
├── requirements.txt     # Pinned dependencies
├── .gitignore           # Excludes datasets & model checkpoints
└── README.md
```

> **Not included (too large for GitHub):** dataset CSV files and trained model checkpoints.  
> See `.gitignore` for the full exclusion list.

---

## How to Reproduce

### 1. Get the dataset

1. Create a free account at [kaggle.com](https://www.kaggle.com) if you don't have one.
2. Accept the competition at: `kaggle.com/c/jigsaw-unintended-bias-in-toxicity-classification`
3. Download **only** `jigsaw-unintended-bias-train.csv` (the other files are not needed).

### 2. Set up the environment

```bash
# Python 3.10 recommended
pip install -r requirements.txt
```

Or run on **Google Colab / Kaggle** (free T4 GPU) — each notebook installs its own dependencies in the first cell.

### 3. Run the notebooks in order

Each notebook is self-contained and reads outputs from the previous part via a shared directory or Kaggle dataset input.

```
part1.ipynb  →  part2.ipynb  →  part3.ipynb  →  part4.ipynb  →  part5.ipynb
```

**Recommended platform:** Kaggle Notebooks with GPU accelerator enabled (Runtime → GPU T4 × 2).

> Adjust the `INPUT_DIR` / `MODEL_DIR` path variables at the top of each notebook to match where you saved the dataset and prior-part model outputs.

### 4. Using `pipeline.py` standalone

```python
from pipeline import ModerationPipeline

pipeline = ModerationPipeline(model_dir="best_mitigated_model")
result = pipeline.predict("some comment text")
# → {'decision': 'block'|'allow'|'review', 'layer': '...', 'confidence': 0.xx}
```

The `input_filter()` function is also importable independently for Layer 1 testing.

---

## Key Results (Summary)

| Part | Metric | Value |
|------|--------|-------|
| 1 – Baseline | AUC-ROC | *Run to reproduce* |
| 1 – Baseline | Macro F1 | *Run to reproduce* |
| 2 – Bias Audit | Disparate Impact (FPR ratio black/ref) | *Run to reproduce* |
| 3 – Evasion Attack | Attack Success Rate (ASR) | *Run to reproduce* |
| 4 – Best Mitigation | High-black FPR reduction | *Run to reproduce* |
| 5 – Pipeline | % routed to human review | *Run to reproduce* |

> All metrics are printed and plotted inside the executed notebook output cells.

---

## Fairness Libraries Used

- **[AIF360](https://aif360.readthedocs.io/)** – Reweighing pre-processor, `ClassificationMetric` for audit metrics  
- **[Fairlearn](https://fairlearn.org/)** – `ThresholdOptimizer` with `equalized_odds` constraint  
- **[HuggingFace Transformers](https://huggingface.co/docs/transformers/)** – DistilBERT fine-tuning via `Trainer` API  
- **[scikit-learn](https://scikit-learn.org/)** – `CalibratedClassifierCV` (isotonic calibration), metrics

---

## Submission Checklist

- [x] `part1.ipynb` – Baseline classifier  
- [x] `part2.ipynb` – Bias audit  
- [x] `part3.ipynb` – Adversarial attacks  
- [x] `part4.ipynb` – Mitigation techniques  
- [x] `part5.ipynb` – Guardrail pipeline  
- [x] `pipeline.py` – `ModerationPipeline` class with `.predict()` and `.predict_batch()`  
- [x] `requirements.txt` – Pinned dependencies  
- [x] `README.md` – This file  
- [x] `.gitignore` – Excludes `*.csv`, `*.pt`, `*.bin`, `saved_model/`  


---

## Academic Integrity

All code in this repository was written by the submitter(s). External references used:  
HuggingFace Docs, scikit-learn Docs, AIF360 Docs, Fairlearn Docs, Stack Overflow (syntax only).
