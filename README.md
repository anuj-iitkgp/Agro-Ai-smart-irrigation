# 🌱 Agro AI — Smart Irrigation & Crop Prediction

A machine learning web application built with **Streamlit** that recommends the most suitable crop based on soil nutrients (`N`, `P`, `K`, `pH`) and weather conditions (`temperature`, `humidity`, `rainfall`).

## Features

- **Predict Crop:** Choose between Random Forest (default), Logistic Regression, and Decision Tree to predict the best crop with top-3 confidence probabilities.
- **Model Comparison:** Visual bar chart and summary table comparing the test accuracy of all three models.
- **Dataset & EDA:** Interactive preview of `combined_crop_dataset.csv`, descriptive statistics, crop distribution chart, and view/download access to the `smart_irrigation_EDA_report.html` report.
- **Resilient Loading:** Uses `@st.cache_resource` for model caching and graceful error handling if any `.pkl`, `.csv`, or `.html` file is missing.

## Model Performance

Evaluated on an 80/20 train-test split (`random_state=2`) of `combined_crop_dataset.csv` (2,200 rows, 22 crops):

![Model Comparison Chart](assets/model_comparison.png)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Key Hyperparameters |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Random Forest** *(Best)* | **99.55%** | **99.70%** | **99.43%** | **99.54%** | `n_estimators=20, random_state=5` |
| Logistic Regression | 95.23% | 95.40% | 94.87% | 95.04% | `random_state=2` |
| Decision Tree | 90.00% | 84.30% | 88.16% | 85.37% | `criterion="entropy", max_depth=5, random_state=2` |

> **Why Random Forest wins:** It ensembles 20 decision trees to reduce variance and capture non-linear relationships across soil nutrients and weather parameters, outperforming both the linear Logistic Regression baseline (+4.32%) and the depth-limited Decision Tree (+9.55%).

## Project Structure

```text
Agro-Ai-smart-irrigation/
├── app.py                           # Streamlit web application
├── requirements.txt                 # Python dependencies
├── assets/
│   └── model_comparison.png         # Model comparison chart shown above
├── RandomForest.pkl                 # Trained Random Forest model (99.55%)
├── LogisticRegression.pkl           # Trained Logistic Regression model (95.23%)
├── DecisionTree.pkl                 # Trained Decision Tree model (90.00%)
├── combined_crop_dataset.csv        # Dataset (2,200 rows, 22 crops)
├── smart_irrigation_EDA_report.html # Pre-generated ydata-profiling EDA report
└── Anuj_Crop_Prediction_Model.ipynb # Model training & evaluation notebook
```

## Quick Start

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the Streamlit app
streamlit run app.py
```

The app will open automatically in your browser at `http://localhost:8501`.

> **Note:** All `.pkl` models were trained with `scikit-learn==1.6.1`. Use Python `3.11`–`3.13` with `requirements.txt` for exact version compatibility (newer `scikit-learn >=1.8` breaks loading `RandomForest.pkl` and `DecisionTree.pkl`).
