# Predicting Term-Deposit Subscription (Bank Marketing)

Module: 6COSC017C Machine Learning and Data Analytics, CW1.
Student ID: 00017831
## Project
Binary classification of whether a bank client subscribes to a term deposit.
Models: Logistic Regression, Decision Tree, Random Forest (tuned with GridSearchCV).
The leaky `duration` feature is removed and class imbalance (~12% "yes") is handled
with balanced class weights and F1 / ROC-AUC.

## Data
UCI Bank Marketing, 45,211 records, 16 features.
https://archive.ics.uci.edu/dataset/222  (file used: `bank-full.csv`, `;`-separated)

## Files
- `coursework.ipynb`: EDA, preparation, training, evaluation
- `app.py` and `pages/`: multi-page Streamlit app
- `utils.py`: shared preprocessing and model code
- `requirements.txt`, `Dockerfile`: reproducibility
- `LICENSE`: MIT

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run the notebook
```bash
jupyter notebook coursework.ipynb
```

## Run the app
```bash
streamlit run app.py
```

## Run with Docker
```bash
docker build -t bank-app .
docker run -p 8501:8501 bank-app
```

## Live app
(https://bank-marketing-ml-g6err5swcfk8dg9xmm4qsb.streamlit.app/Model_Training)
