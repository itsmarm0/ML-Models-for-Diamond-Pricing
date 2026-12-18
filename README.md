# Diamond Price Classification Using Machine Learning

A machine learning project exploring how diamond characteristics influence pricing and how accurately different models can classify diamonds into price categories.

Originally developed as a university project, this work was later revisited to improve the data preprocessing, evaluation process, and reliability of the results.

## Project Overview

The goal of this project was to analyze the relationship between diamond attributes and price, then compare several machine learning algorithms for predicting price ranges.

Rather than predicting an exact price, the models classify diamonds into four categories: **Low, Mid, High, and Very High**, based on their characteristics.

The project covers exploratory data analysis, data cleaning, feature preprocessing, model training, and performance evaluation.

## Dataset

The dataset contains **53,940 diamond records**, including:

- **Carat:** Diamond weight
- **Cut:** Quality of the cut
- **Color:** Diamond color grade
- **Clarity:** Presence of internal or external imperfections
- **Depth and Table:** Proportional measurements
- **Dimensions:** Length, width, and depth (x, y, z)
- **Price:** Used to define the target categories

After removing invalid entries and duplicate records, **53,775 observations** remained for analysis.

## Approach

The project follows a straightforward machine learning workflow:

1. **Data cleaning:** Removed missing values, invalid measurements, and duplicate records.
2. **Exploratory analysis:** Examined price distributions and relationships between features such as carat, cut, and price.
3. **Data splitting:** Created reproducible training and testing sets while keeping identical feature combinations together.
4. **Feature preprocessing:** Applied numerical scaling and categorical encoding using scikit-learn pipelines.
5. **Model training:** Trained and compared multiple classification algorithms.
6. **Evaluation:** Measured performance using accuracy and macro F1-score, with a simple baseline for comparison.

Price categories were defined using quartiles calculated from the training data only. The actual price was excluded from model inputs to prevent data leakage.

## Models and Results

Seven approaches were evaluated, including a majority-class baseline.

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| **Random Forest** | **93.02%** | **92.99%** |
| Neural Network (MLP) | 92.94% | 92.91% |
| Logistic Regression | 92.23% | 92.22% |
| Decision Tree | 91.58% | 91.56% |
| K-Nearest Neighbors | 88.76% | 88.74% |
| Linear SVM | 85.56% | 85.46% |
| Majority-Class Baseline | 25.52% | 10.17% |

**Random Forest achieved the highest accuracy at 93.02%,** closely followed by the neural network.

Logistic Regression also performed well, showing that a relatively simple model can still be competitive for this classification task.

These results were obtained using a single held-out test set with a fixed random seed (`42`). They provide a useful comparison of the models but should not be interpreted as production-level performance.

## What I Learned

One of the most important parts of revisiting this project was identifying and correcting target leakage in the original implementation.

The initial notebook included price information among the predictors, which resulted in unrealistically high evaluation scores. Removing that information and restructuring the training process led to a more reliable comparison.

This project helped me gain practical experience with:

- Cleaning and exploring real-world datasets
- Preparing numerical and categorical features for machine learning
- Building reproducible training and evaluation pipelines
- Comparing classification algorithms using appropriate metrics
- Identifying target leakage and other evaluation issues
- Understanding the trade-offs between model complexity and performance

## Technologies Used

**Language:** Python

**Libraries:** pandas, NumPy, Matplotlib, scikit-learn

**Environment:** Jupyter Notebook

## Getting Started

Clone the repository and navigate to the project folder:

```bash
git clone https://github.com/itsmarm0/ML-Models-for-Diamond-Pricing.git
cd ML-Models-for-Diamond-Pricing
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it:

**Windows (PowerShell):**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the automated tests and model evaluation:

```bash
python -m unittest -v test_analysis.py
python analysis.py
```

To explore the analysis interactively:

```bash
jupyter lab
```

Open `diamond_price_analysis.ipynb` and run the notebook cells.

## Repository Structure

| File | Description |
|---|---|
| `diamond_price_analysis.ipynb` | Updated data exploration, model comparison, and error analysis |
| `analysis.py` | Data preprocessing, model training, and evaluation |
| `test_analysis.py` | Automated tests for data integrity and reproducibility |
| `requirements.txt` | Project dependencies |
| `Diamond dataset/diamonds.csv` | Diamond dataset |
| `final project.ipynb` | Original university notebook, kept for reference |

## Limitations and Future Improvements

While the models performed well on the test dataset, there are several opportunities to extend the project:

- Use cross-validation for a more thorough assessment of model performance.
- Explore hyperparameter optimization to improve model selection.
- Investigate feature importance and model interpretability.
- Evaluate performance on an independent dataset.
- Extend the project to predict continuous diamond prices using regression models.

The dataset's original source and licensing information also need to be verified before redistribution or external reuse.

## Author

**Maryam Mohammadi**
