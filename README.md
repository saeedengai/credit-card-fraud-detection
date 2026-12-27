# Credit Card Fraud Detection

This project compares machine learning models that look for fraud in 284,807 card transactions, of which only 492 (0.17%) are fraud.

## The result

Random Forest gave the best balance. When it flagged a transaction it was right 88% of the time, and it caught 76% of the fraud.

| Model | Precision | Recall | F1 | PR-AUC |
| --- | --- | --- | --- | --- |
| Random Forest | 0.88 | 0.76 | 0.82 | 0.773 |
| LightGBM | 0.65 | 0.79 | 0.71 | 0.776 |
| Logistic Regression (balanced) | 0.03 | 0.89 | 0.07 | 0.768 |

- **Precision:** of the transactions flagged as fraud, how many really were.
- **Recall:** of all the fraud, how much was caught.
- **F1:** precision and recall combined.
- **PR-AUC:** quality across all thresholds, not only one.

Precision, recall and F1 use the default 0.5 threshold. The right choice depends on cost: Logistic Regression misses the least fraud, but about 97 of every 100 transactions it flags are normal.

![Precision and recall curves](docs/pr_curves.png)

## Why accuracy is not used

A model that never flags anything would be 99.8% accurate and catch no fraud. PR-AUC measures how well a model handles the rare fraud cases, so it is used here instead. The three models are almost equal on it, and Random Forest leads on F1.

![Number of normal and fraud transactions](reports/figures/class_distribution.png)

## How it was done

1. Loaded the data and checked row counts, missing values and value ranges.
2. Removed duplicate rows and explored amounts, times and correlations.
3. Split the data by time, training on the earlier half and testing on the later half, as a real system would.
4. Trained and compared the models on the same split.

The full work is in the [notebook](notebooks/Credit%20Card%20Fraud%20Detection.ipynb).

## Limits

- The scores were produced from the CSV file in December 2026 and can change slightly between library versions.
- The data covers about two days, so it says nothing about fraud that changes over months.
- Most columns are anonymized (`V1` to `V28`), so the model cannot explain a decision in business terms.
- `src/train.py` uses a random split, so its scores will differ from the notebook's.

## How to run it

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
git lfs install
git lfs pull                   # downloads the data and the figures

python src/preprocess.py --input data/raw/creditcard.csv --output data/processed/creditcard_clean.csv
python src/train.py --input data/processed/creditcard_clean.csv --target Class --model rf --out models/baseline_rf.pkl
```

Use `--model logreg` for Logistic Regression. To score a saved model on data it has not seen, use `src/evaluate.py`.

The notebook reads `data/raw/creditcard.csv`. To load the data from SQL Server instead, copy `.env.example` to `.env` and fill in your own connection details. Never commit `.env`.

## Data

The public [credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from the Machine Learning Group at Université Libre de Bruxelles.

## License

The code is under the [MIT License](LICENSE). The data keeps its own licence.

Built by [Saeed Hosseinzadeh](https://github.com/saeedengai)
