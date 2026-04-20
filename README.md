# Dual Alignment Between Language Model Layers and Human Sentence Processing

This repository contains code and results for the ACL 2026 paper:

Tatsuki Kuribayashi, Alex Warstadt, Yohei Oseki, Ethan Gotlieb Wilcox.
"Dual Alignment Between Language Model Layers and Human Sentence Processing."

<img src="fig1.png" alt="Figure 1" width="540" />

## Quick Start

To browse the main reproduced figures and analyses, open:

- `visualization/all_results.ipynb`

## Reproduction from Scratch

### Environment
```bash
python==3.11.10
pip install -r requirements.txt
```


### 1. Configure paths and credentials

Edit: `src/config.py` based on your environment

### 2. Prepare the SAP SPR input data

Generate the base file `data/SPR_allconditions_preprocessed.csv` using the SAP benchmark preprocessing script:

- SAP benchmark repository: https://github.com/caplabnyu/sapbenchmark/tree/main
- Preprocessing script: https://github.com/caplabnyu/sapbenchmark/blob/main/SAP_preprocessing.R

Then open and run the notebook:

- `src/preprocess.ipynb`

### 3. Compute layer-wise measures

```bash
bash scripts/run_surprisal.sh
bash scripts/run_kl.sh
```

- `run_surprisal.sh`: computes surprisal from internal layers.
- `run_kl.sh`: computes probability update measures (KL and JS divergence).

### 4. Fit regression models and estimate reading time slowdown at RoIs

```bash
bash scripts/eval_ppp.sh
bash scripts/eval_slowdown.sh
```

- `eval_ppp.sh`: computes PPP-based analyses.
- `eval_slowdown.sh`: estimates reading-time slowdown at region of interest (RoI).

## Outputs

- Intermediate and final outputs are written under `results/`.
- Aggregated analysis notebooks are in `visualization/`.
