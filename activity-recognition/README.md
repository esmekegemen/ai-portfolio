# Smartphone activity recognition under sensor loss

[Full study](../docs/activity-study.pdf) · [Evaluation code](evaluate.py) · [Timing samples](results/latency.csv) · [Paired tests](results/paired.csv)

A phone worn at the waist recorded walking, going upstairs, going downstairs, sitting, standing and lying down. Each example spans 2.56 seconds. Adjacent windows overlap by half, so splitting by person prevents adjacent windows from appearing on opposite sides of the split.

## Experiment

The 10,299 windows come from [UCI HAR](https://doi.org/10.24432/C54S4K) by Reyes-Ortiz and colleagues. I used 16 people for training, five for validation and nine for testing. Only the training windows determine channel means and standard deviations. Each model processes 16 consecutive blocks of eight samples. Total and body acceleration come from the same accelerometer.

Five architectures × three sensor sets × five seeds gave 75 fits. Validation macro-F1 determined the saved epoch. Scores below average five pooled test macro-F1 values across 2,947 windows. The masked column zeros standardized gyro channels after dual-sensor training. The acceleration column uses separate fits.

| Architecture | Both | Gyro masked | Acceleration only | Median CPU time |
|---|---:|---:|---:|---:|
| CNN | 91.36% | 80.56% | 90.15% | 0.185 ms |
| ResNet | 91.48% | 80.51% | 89.68% | 0.319 ms |
| BiLSTM | 90.02% | 80.41% | 87.37% | 0.302 ms |
| CNN + BiLSTM | 91.24% | 81.85% | 88.81% | 0.482 ms |
| Transformer | 91.12% | 80.39% | 88.89% | 0.323 ms |

The CNN used 13,542 parameters. Its median comes from 1,000 single-window calls on one hosted CPU thread after 100 warm-ups, using seed 42. A physical phone would need separate latency and power tests. None of the 19 participant-level comparisons passed the Holm-adjusted 5% threshold. The acceleration-only versus masked difference is descriptive.

![Class confusions across architectures](results/confusion.png)

## Rebuild locally

Use a fresh copy and Python 3.12. The commands below download UCI HAR, train all 75 fits, evaluate and regenerate figures. They overwrite local output tables and figures. Archived pooled.csv is a snapshot. New per-subject and pooled scores go to metrics.csv (subject 0 denotes pooled scores).

```bash
python -m pip install -r requirements.txt
python prepare.py
python train.py
python evaluate.py
python figures.py
python verify.py
```

Training skips existing checkpoint names. Use a fresh runs directory after changing parameters. The verification script expects all 75 checkpoints and locally generated predictions. Hardware and dependency versions can affect results.

I chose the task, model comparison, sensor tests and efficiency analysis. ChatGPT assisted with experiment design, generated the PyTorch implementation, ran training on a hosted CPU and helped verify and present results. The paper documents these contributions.
