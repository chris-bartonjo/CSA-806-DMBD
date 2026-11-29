# Module 6: machine learning model development and evaluation

Five classification tasks in one notebook, `ml_model_development.ipynb`, all with scikit-learn.

| Question | Task | Data |
|---|---|---|
| 1 | Logistic regression to classify customer churn | Kaggle Customer Churn Dataset |
| 2 | Decision tree to predict Titanic survival, depth and leaf size tuned by cross-validation | Kaggle Titanic Dataset (891 passengers) |
| 3 | KNN (k = 5, Euclidean, min-max scaled) for churn from age, usage frequency and payment delay | Kaggle Customer Churn Dataset |
| 4 | SVM with linear, polynomial and RBF kernels tuned by grid search on F1 | Wisconsin breast cancer data (built into scikit-learn) |
| 5 | A single decision tree against a Random Forest, and which hyperparameters matter most | Kaggle Titanic Dataset |

## Results

| Question | Model | Accuracy | F1 |
|---|---|---|---|
| 1 | Logistic regression | 89.3% | 0.904 |
| 2 | Decision tree (depth 4) | 78.8% | 0.667 |
| 3 | KNN (k = 5) | 71.2% | 0.730 |
| 4 | SVM, RBF kernel (C = 10, gamma = 0.01) | 97.9% | 0.971 |
| 5 | Random Forest, tuned (5-fold CV repeated 5 times) | 82.4% | 0.739 |

- **Churn data.** It is synthetic and has sharp rules: every customer with more than 5 support calls, more than 20 days of payment delay, a monthly contract or an age over 50 churned. The second churn file on the same Kaggle page was drawn differently, and the Question 1 model scores only 57.1% on it.
- **Question 5 uses Titanic.** On the churn data both models score close to 100%, so there is nothing to compare.
- **Repeated cross-validation.** The main comparison in Question 5 uses 5-fold cross-validation repeated 5 times, because one test split of 179 passengers is noisy.
- **What matters most.** Maximum depth moved Random Forest accuracy by 9.3 points and minimum leaf size by 4.5. The number of trees moved it by 0.7 points.

![Effect of tree depth and minimum leaf size](figures/q5_tree_vs_forest.png)

## Running it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace ml_model_development.ipynb   # or open it in Jupyter
```

The Kaggle data is downloaded with `kagglehub` into `data/` on the first run (no Kaggle login needed for public data). The notebook writes the figures to `figures/` and the numbers to `results_m6.json`. With `random_state = 42` the results repeat exactly. Only the timings change.
