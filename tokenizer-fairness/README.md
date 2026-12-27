# Turkish and English token budgets

[Notebook](tokenization.ipynb) · [Recorded results](metrics.csv)

A tokenizer can represent “evlerimizden” in a single piece or split its stem and suffixes across many pieces. How much does this matter across entire sentences?

I compared six tokenizers on the same 500 Turkish–English sentence pairs sampled from the WMT16 news test set (seed 42). Special tokens are excluded. The ratio averages Turkish tokens divided by English tokens **within each pair**. Fertility divides total tokens by the total number of whitespace-separated words.

| Tokenizer | Turkish tokens per sentence | English tokens per sentence | Mean ratio |
|---|---:|---:|---:|
| BERTurk | 22.89 | 41.19 | 0.57 |
| XLM-R | 26.59 | 27.09 | 1.00 |
| o200k_base | 32.17 | 24.38 | 1.35 |
| Qwen2.5 | 37.03 | 25.04 | 1.52 |
| cl100k_base | 43.24 | 24.73 | 1.79 |
| English BERT | 55.30 | 25.64 | 2.19 |

BERTurk used the fewest Turkish tokens but the most English tokens. XLM-R came closest to equal counts across languages. A low ratio alone can therefore be misleading. The experiment measures token efficiency on news text. It does not test comprehension or establish which vocabulary design caused the difference.

Run the notebook in Jupyter with pandas, pyarrow, matplotlib, tiktoken, transformers and sentencepiece installed. It downloads [WMT16](https://huggingface.co/datasets/wmt/wmt16) and tokenizer assets. The price in the budget example is hypothetical.

Adapted from Bilkent EEE 486 coursework. The original exercise supplied the tokenizer choices and dataset setup. ChatGPT assisted with the token-count, metric and budget functions.
