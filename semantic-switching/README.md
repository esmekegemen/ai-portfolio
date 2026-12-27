# Gaussian embeddings for semantic switch detection

[Encoder](embed.py) · [Scoring and inference](final_analysis.py) · [All scores](results/scores.csv) · [Bootstrap intervals](results/inference.json)

A speaker can group animals by habitat, species or another association. The task predicts whether two consecutive animal names cross a group boundary. A second experiment estimates the share of independent raters who marked each pair as a switch.

![Two representation paths and separate evaluation targets](results/figures/architecture.png)

## Held-out results

| Representation | Speaker macro-F1 | Rater majority macro-F1 |
|---|---:|---:|
| Constant prior | 0.364 | 0.404 |
| BERT mean cosine | 0.414 | 0.414 |
| Equal variance | 0.406 | 0.424 |
| Diagonal Gaussian | 0.364 | 0.404 |
| ConceptNet Numberbatch | 0.798 | 0.811 |

The shared evaluation set covers 286 transitions from six unseen speakers and 331 reserved word pairs. Two exact voting ties drop out of majority scoring. Separate logistic classifiers use a fixed 0.50 cutoff. The Gaussian model called no speaker switches. The exact paired test against mean cosine gave p = 0.125.

The frozen two-layer BERT encoder runs in NumPy and SciPy with pretrained weights. Sampling 20,119 contexts from WikiText-103 covered 1,356 of 1,418 speaker transitions jointly with Numberbatch. The initial sample covered 1,100. The Gaussian uses a diagonal covariance with shrinkage and Bhattacharyya distance.

On 116 disputed pairs, the Gaussian reduced MSE by 0.00271 relative to mean cosine. The constant prior still had slightly lower observed error. Both distance and variance treatment change in this comparison, so the result does not isolate a variance effect.

## Run

From this folder, the first command reads published aggregate scores. Full downloads seven source files, verifies digests and writes to work/. Replay then refits the classifiers using local feature tables. Keep these files private.

```bash
python run_project.py summary
python -m pip install -r requirements.txt
python run_project.py full
python run_project.py replay
```

Use Python 3.12 and allow several GB for downloads, environments and outputs. See [source URLs](get_inputs.py) and [digests](checksums.txt). Inputs include [animal fluency data](https://github.com/thelexiconlab/whats-in-my-cluster), [independent ratings](https://osf.io/m4dx3/), WikiText-103, Google BERT L-2 H-128 A-2 and ConceptNet Numberbatch 19.08. Original sources retain their own terms.

This is a portfolio adaptation of my final NLP coursework. OpenAI tools assisted with implementation, experiment execution, figures and documentation.
