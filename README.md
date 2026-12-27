# Egemen Esmek · Machine learning experiments

I study Electrical and Electronics Engineering at Bilkent University. My projects explore how well models transfer to new people and what happens when their inputs change.

**[Explore interactive results ↗](https://esmekegemen.github.io/ai-portfolio/)**

[Tokenizer fairness](tokenizer-fairness/) · [Neural networks](neural-networks/) · [DistilBERT](distilbert-mrpc/) · [Activity recognition](activity-recognition/) · [Semantic switching](semantic-switching/) · [HAR paper](docs/activity-study.pdf) · [LinkedIn](https://www.linkedin.com/in/egemen-esmek-033363219/)

## What happens when a phone loses its gyroscope?

A CNN trained with both sensors scored **91.36% macro-F1** on nine unseen people. Masking the gyroscope at test time cut that to **80.56%**. Training a separate CNN on acceleration alone yielded **90.15%**. For a device without a gyroscope, I would start with that smaller input set.

[Inspect all 75 training runs](activity-recognition/results/pooled.csv) · [Read the implementation](activity-recognition/train.py)

![Model performance and noise sensitivity](activity-recognition/results/performance.png)

## Does variation in word meaning predict a change of topic?

In an animal naming task, a jump from *frog* to *turtle* could stay within pond animals or leave the amphibian group. I compared speaker judgments with independent ratings. More text increased coverage from **77.6% to 95.6%** of transitions, but Gaussian embeddings missed every speaker switch at the fixed cutoff. ConceptNet Numberbatch performed best on both tasks.

[See the comparison](semantic-switching/) · [Inspect the NumPy BERT encoder](semantic-switching/embed.py)

![Speaker and rater macro-F1 for five models](semantic-switching/results/figures/classification.png)

## How much of a sentence pair does DistilBERT need?

Across 16 fine-tuning runs on MRPC, the input limit mattered more than the small gap between the selected pooling methods. With the reference CLS settings, increasing the cap from 32 to 128 tokens raised validation accuracy by **12.50 percentage points**.

[Compare the two classifiers](distilbert-mrpc/) · [Try the CLS checkpoint](https://huggingface.co/Egemen27/distilbert-mrpc-cls)

## How much text fits into the same token budget?

Across 500 WMT16 pairs, English BERT used 2.42 times as many tokens for Turkish sentences as BERTurk. XLM-R had the closest Turkish-to-English ratio to one. [Explore the six tokenizers](tokenizer-fairness/).

## What changes when training one example at a time?

[Three neural network experiments](neural-networks/) cover regression, digit recognition and clothing classification with explicit forward and backward passes.

## Project repositories

- [human-activity-recognition](https://github.com/esmekegemen/human-activity-recognition)
- [gaussian-word-embeddings](https://github.com/esmekegemen/gaussian-word-embeddings)
- [distilbert-paraphrase-detection](https://github.com/esmekegemen/distilbert-paraphrase-detection)
- [nlp-tokenization-analysis](https://github.com/esmekegemen/nlp-tokenization-analysis)
- [neural-networks-from-scratch](https://github.com/esmekegemen/neural-networks-from-scratch)

## Check the results

Run from the repository root with Python 3.12. These checks need no network, GPU or third-party packages.

```bash
python check.py
python semantic-switching/run_project.py summary
```

The first command checks the published summary tables. Each of the first two project folders gives instructions for rebuilding predictions locally. The repository excludes individual response files, pretrained weights and training checkpoints. The interactive comparison is available [online](https://esmekegemen.github.io/ai-portfolio/) or offline in [docs/index.html](docs/index.html).
