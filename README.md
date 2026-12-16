# Machine Learning Laboratory Examination 2026

**Roll number:** 26901345  
**Programme:** M.Tech Artificial Intelligence, NIT Jalandhar

## Contents

| File | Task | Dataset |
|---|---|---|
| `easy.ipynb` | OLS for charges from BMI and smoker status, with residuals by smoker group | DS01 Medical Cost Personal |
| `moderate.ipynb` | Gaussian NB against logistic regression with a sepal area feature | DS08 Iris Species |
| `hard.ipynb` | K-Means from scratch with random and k-means++ initialization at k = 4 | DS11 Mall Customer Segmentation |
| `requirements.txt` | Python dependencies | |

## Datasets

The CSV files are not included in this repository. Download each one from Kaggle (sign-in may be required) and place it in the `data` folder.

| File | Source |
|---|---|
| `data/insurance.csv` | https://www.kaggle.com/datasets/mirichoi0218/insurance |
| `data/Iris.csv` | https://www.kaggle.com/datasets/uciml/iris |
| `data/Mall_Customers.csv` | https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python |

With the Kaggle CLI configured:

```bash
kaggle datasets download -d mirichoi0218/insurance -p data --unzip
kaggle datasets download -d uciml/iris -p data --unzip
kaggle datasets download -d vjchoudhary7/customer-segmentation-tutorial-in-python -p data --unzip
```

## How to run

Run these commands from inside the `26901345` folder. Python 3.10 or later is required.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
```

On Windows, activate the environment with `.venv\Scripts\activate`. Open each notebook and choose **Restart Kernel and Run All Cells**.

To run all three from the command line:

```bash
jupyter nbconvert --to notebook --execute --inplace easy.ipynb moderate.ipynb hard.ipynb
```

## Method

- Supervised tasks use an 80:20 split with `random_state=42`, stratified for Iris.
- Encoding, scaling and feature engineering run inside pipelines and are fitted on training folds only.
- Model selection uses 5-fold cross-validation on the training set. The test set is used only for final evaluation.
- One confirmed duplicate row is removed from the insurance data before splitting.
- Clustering uses all 200 customers. Gender is not used.

## Results

| Task | Model | Result |
|---|---|---|
| Easy | Training-mean baseline | Test RMSE 13,612, R² −0.01 |
| Easy | OLS: BMI + smoker | Test MAE 5,570, RMSE 7,244, R² 0.71 |
| Moderate | Gaussian NB with sepal area | CV macro-F1 0.950, test macro-F1 0.900 |
| Moderate | Logistic regression with sepal area, C = 10 | CV macro-F1 0.966, test macro-F1 1.000 |
| Hard | Random initialization, 5 seeds | Mean inertia 205.23, mean iterations 8.8 |
| Hard | k-means++ initialization, 5 seeds | Mean inertia 214.70, mean iterations 8.6 |

The Iris test set has 30 flowers, so its test scores are uncertain. k-means++ has the higher mean inertia because one of its five seeds reached a poor local minimum; the 200-seed check in `hard.ipynb` shows the two methods perform similarly.
