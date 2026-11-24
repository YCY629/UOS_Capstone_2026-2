# UOS_Capstone_2026-2
2026-2 UOS Capstone Design Project

## Project

Synthetic Data Generation Project

## Gaussian VAE Training and Evaluation

### Dataset
- Dataset: Amazon All Beauty Reviews
- Total samples: 30,000
- Train: 21,000
- Validation: 3,000
- Test: 6,000

### Training
- Model: Gaussian VAE
- Epochs: 10
- Final Train Loss: 10.5920
- Final Validation Loss: 10.2308

### Synthetic Data Generation
- Generated samples: 30,000
- Features: 9
- Missing values: 0
- Unknown categorical code (0) excluded during sampling

### Evaluation
Evaluation was performed using 2,000 samples each from
the training, test, and synthetic datasets.

| Metric | Result |
|---|---:|
| Coverage | 0.8580 |
| Clipped Coverage | 0.6612 |
| PCD | 0.7864 |
| KL | 0.0450 |
| MMD | 0.0342 |
| Alpha Precision | 0.9276 |
| Beta Recall | 0.4028 |
| Baseline Classification Accuracy | 0.5560 |
| Synthetic Classification Accuracy | 0.5506 |

Full evaluation results:
`datasets/data/synthetic_eval/gaussian_vae/gaussian_vae_evaluation_summary.csv`