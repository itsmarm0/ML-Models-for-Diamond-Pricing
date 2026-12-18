# Machine Learning Models for Diamond Pricing

An academic data analysis and machine learning project investigating how physical and quality attributes relate to diamond prices, and whether those attributes can predict a diamond's relative price tier.

**Task:** Four-class classification (Low, Mid, High, Very High)  
**Dataset:** 53,940 diamond records (53,775 after cleaning)  
**Tools:** Python, pandas, NumPy, Matplotlib, scikit-learn, Jupyter

Start with [the corrected analysis notebook](diamond_price_analysis.ipynb) or run the evaluation script. The [original university notebook](final%20project.ipynb) remains available as an archival record.

## Research questions

- How do carat, cut, colour, clarity and dimensions relate to price?
- How well can different classifiers predict relative price tiers from diamond attributes?
- How do models compare against a simple majority-class baseline?

## Data and methodology

The included [CSV dataset](Diamond%20dataset/diamonds.csv) contains carat, cut, color, clarity, depth, table, price and three dimensions (x, y, z), plus a row index.

1. Remove the row index, missing values, invalid non-positive dimensions/carat/price and exact duplicate records.
2. Explore the price distribution, the carat–price relationship and price summaries by cut.
3. Use a reproducible group-aware holdout split (43,022 training rows; 10,753 test rows). Identical feature vectors remain in the same partition.
4. Define price tiers using quartiles of **training prices only**: 954, 2,409 and 5,330 in dataset price units. Apply these boundaries to both partitions.
5. Fit one-hot encoding and numeric scaling inside scikit-learn pipelines, using training data only.
6. Compare fixed model configurations on the same held-out test set, using accuracy and macro F1.

Actual price and price-derived labels are never input features. The original notebook included actual price among its predictors, causing target leakage; its near-perfect scores should not be treated as valid evidence of generalization.

## Results

The following results were reproduced on the exact bundled CSV with Python 3.12, pandas 2.2.3, NumPy 2.3.5 and scikit-learn 1.8.0 (random seed 42).

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| Random forest | 93.02% | 92.99% |
| Neural network (MLP) | 92.94% | 92.91% |
| Logistic regression | 92.23% | 92.22% |
| Decision tree | 91.58% | 91.56% |
| K-nearest neighbors | 88.76% | 88.74% |
| Linear SVM | 85.56% | 85.46% |
| Majority-class baseline | 25.52% | 10.17% |

Random forest and MLP achieved the strongest observed results; logistic regression was also competitive. These values describe a single holdout benchmark, not independently verified production performance. The notebook produces a model comparison chart and a confusion matrix for the preselected random forest.

## Run locally

Use Python 3.10 or later and run these commands from the repository root:

```bash
python -m venv .venv
# macOS/Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest -v test_analysis.py
python analysis.py
jupyter lab
```

Open `diamond_price_analysis.ipynb` in Jupyter and run all cells. The included CSV is loaded from its repository-relative path. Model training can take several minutes depending on the computer.

## Repository structure

| File | Purpose |
|---|---|
| `diamond_price_analysis.ipynb` | Improved exploratory analysis, model comparison and error analysis |
| `analysis.py` | Reusable data preparation, splitting, model pipelines and evaluation |
| `test_analysis.py` | Automated checks for data cleaning, target leakage, split isolation, training-only thresholds and reproducibility |
| `requirements.txt` | Python dependencies |
| `Diamond dataset/diamonds.csv` | Original dataset |
| `final project.ipynb` | Original university work, retained for reference |

## Limitations

- This is relative price-tier classification, not exact price regression, a retail estimate or a diamond appraisal.
- The original dataset's source, collection date and licence were not documented in the repository. Verify them before additional redistribution or external reuse.
- The comparison uses a single group-aware train/test split. Future work should perform group-aware cross-validation and tune on training data, then evaluate using an independent test set.
- Associations between features and price do not establish causation.

## Author

Maryam Mohammadi — Computer Science university project.
