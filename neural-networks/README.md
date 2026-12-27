# Backpropagation from scratch

These scripts explore how initialization, activation functions, step size and momentum affect training. The code was recovered from the Python appendices of my three EEE 443 reports. It uses NumPy for the network math and Numba for the Fashion-MNIST online updates.

| Experiment | Input | Best observed result |
|---|---|---|
| [Regression](regression.py) | Gabor surface and 9,568 power plant records | 4.122 MW test RMSE on power output |
| [Digit recognition](digits.py) | MNIST | 98.64% accuracy |
| [Clothing classification](fashion.py) | Fashion-MNIST | 88.41% accuracy among the four required online runs |

The classification exercises used test scores to compare configurations. Treat the figures as exploratory results. They do not estimate performance after independent model selection.

## Running the experiments

Install NumPy, pandas, Matplotlib, Numba and threadpoolctl in a fresh Python environment. Work inside this folder.

- Run `python regression.py` with Folds5x2_pp.xlsx from the UCI Combined Cycle Power Plant dataset beside the script. Set ASSIGNMENT_SMOKE=1 for a short run.
- Run `python digits.py --smoke-test` with mnist_train.csv and mnist_test.csv in the data directory set by --data-dir. Remove --smoke-test for full training.
- Run `python fashion.py` to load Fashion-MNIST and compare online and mini-batch runs.

Results above come from the original reports. The extracted scripts have been syntax checked. Full training has not been repeated after PDF extraction.
