[README.md](https://github.com/user-attachments/files/29007292/README.md)
# 🏥 Healthcare Readmission Predictor

A data science portfolio project that predicts whether a patient is
likely to be **readmitted to the hospital within 30 days** of discharge,
built with **Python, pandas, scikit-learn, and Streamlit**.

> ⚠️ **Educational project disclaimer:** This project uses 100%
> **synthetic (computer-generated) data** — no real patient records were
> used or accessed. The trained model is for learning and portfolio
> demonstration purposes only. It is **not** a validated clinical tool
> and must never be used to make real healthcare decisions. Real
> patient data is protected by laws like HIPAA and should never be used
> in a public project without proper authorization and de-identification.

## What this project does

1. Loads and cleans a sample patient dataset (handles missing values & duplicates)
2. Performs Exploratory Data Analysis (EDA) with 5 saved chart images
3. Trains a Random Forest classifier to predict 30-day readmission
4. Evaluates the model with **accuracy, precision, recall**, a full
   classification report, and a confusion matrix
5. Shows which features matter most for predicting readmission
6. Provides an interactive Streamlit web app where you enter a new
   patient's details and instantly get a readmission prediction with a
   probability score

## Project structure

```
healthcare-readmission-predictor/
│
├── data/
│   ├── generate_data.py        # Creates the synthetic sample dataset
│   └── patient_data.csv        # Generated dataset (created when you run the script)
│
├── eda_charts/                 # Auto-generated charts from train_model.py
│   ├── readmission_count.png
│   ├── readmission_by_disposition.png
│   ├── readmission_by_diabetes.png
│   ├── prior_admissions_vs_readmission.png
│   ├── length_of_stay_vs_readmission.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── model/                      # Auto-generated trained model files
│   ├── readmission_model.pkl
│   ├── encoders.pkl
│   ├── feature_cols.pkl
│   └── metrics.pkl
│
├── train_model.py              # Cleans data, runs EDA, trains, evaluates & saves the model
├── app.py                      # Streamlit web app for live predictions
├── requirements.txt            # Python packages needed
└── README.md                   # This file
```

## What each file does

**`data/generate_data.py`** — Creates a realistic-looking but entirely
synthetic dataset of 1,000+ patients. It builds in real clinical patterns
(e.g. patients with more prior admissions or who are discharged to a
skilled nursing facility have higher readmission risk) plus some
intentional messiness (missing values, duplicate rows) so the cleaning
step has real problems to solve. Running it creates `data/patient_data.csv`.

**`train_model.py`** — The core data science script. It loads the CSV,
cleans it, runs EDA and saves chart images, encodes categorical columns,
trains a `RandomForestClassifier`, evaluates it with multiple metrics,
prints/saves feature importance, and saves everything the Streamlit app
needs into the `model/` folder.

**`app.py`** — The Streamlit interface. It loads the saved model and lets
you fill in a form describing a new patient, then shows whether they're
likely to be readmitted along with a probability score. It also displays
the model's accuracy/precision/recall and a feature importance chart in
the sidebar.

**`requirements.txt`** — Lists every Python package this project depends on.

## Dataset columns

| Column                     | Description                                              |
|------------------------------|-------------------------------------------------------------|
| patient_id                  | Unique patient identifier                                    |
| age                          | Patient's age                                                 |
| gender                        | Male / Female                                                 |
| length_of_stay               | Number of days in the hospital                                |
| number_of_medications         | Number of medications prescribed                              |
| number_of_lab_procedures      | Number of lab procedures performed                             |
| number_of_diagnoses          | Number of diagnoses recorded                                   |
| prior_admissions              | Number of hospital admissions in the past year                |
| diabetes                     | Yes / No                                                       |
| hypertension                  | Yes / No                                                       |
| discharge_disposition         | Where the patient went after discharge (Home, Home Health Care, Skilled Nursing Facility, Other) |
| readmitted                   | Whether they were readmitted within 30 days (Yes/No) — this is what we predict |

## Step-by-step: how to run this project

### 1. Install Python
Make sure you have **Python 3.9 or newer**:
```bash
python3 --version
```

### 2. Download/clone the project
Put all the files in a folder called `healthcare-readmission-predictor`,
keeping the folder structure shown above.

### 3. (Recommended) Create a virtual environment
```bash
python3 -m venv venv

# Activate it:
# Mac/Linux:
source venv/bin/activate
# Windows:
venv\Scripts\activate
```

### 4. Install the required packages
```bash
pip install -r requirements.txt
```

### 5. Generate the sample dataset
```bash
python data/generate_data.py
```
This creates `data/patient_data.csv`.

### 6. Clean the data, run EDA, train, and evaluate the model
```bash
python train_model.py
```
This will:
- Print cleaning steps and EDA insights to your terminal
- Save 7 chart images into the `eda_charts/` folder
- Print accuracy, precision, recall, a classification report, and a confusion matrix
- Print feature importance
- Save the trained model into the `model/` folder

### 7. Launch the Streamlit app
```bash
streamlit run app.py
```
This opens a browser tab where you can fill in a new patient's details
and click **Predict Readmission Risk** to see the result instantly.

> ⚠️ You must complete step 6 (training) at least once before running
> the app, since the app loads the saved model from the `model/` folder.

## How the model works (in plain English)

We use a **Random Forest** — a "committee" of many decision trees that
each vote on whether a patient will be readmitted, with the majority
vote winning. It's a strong beginner-friendly choice because it handles
mixed numeric/categorical-style data well, needs little tuning, and
naturally reports which features mattered most.

We evaluate it with three complementary metrics rather than accuracy
alone, which matters a lot in healthcare:
- **Accuracy** tells you overall correctness, but can be misleading when
  one outcome (not readmitted) is more common than the other.
- **Precision** tells you how often a "high risk" flag is actually correct.
- **Recall** tells you how many of the truly high-risk patients the model
  actually catches — often the more important number in healthcare, since
  missing an at-risk patient (a false negative) tends to be more costly
  than a false alarm.

## Data science best practices used in this project

- Train/test split with stratification, so the model is evaluated on
  data it never saw during training
- `class_weight="balanced"` to account for readmission being the
  minority class
- Multiple evaluation metrics (accuracy, precision, recall, confusion
  matrix) instead of relying on accuracy alone
- Feature importance for model interpretability
- Saved encoders so new input data is transformed identically to the
  training data, avoiding silent bugs
- Clear separation of concerns: data generation, training/evaluation,
  and the user interface live in separate files

## Ideas to extend this project

- Try other models (Logistic Regression, Gradient Boosting, XGBoost) and compare metrics
- Add an ROC curve and AUC score alongside the confusion matrix
- Add SHAP values for per-patient explanations ("why was this patient flagged?")
- Swap in a real de-identified healthcare dataset, such as the
  [Diabetes 130-US hospitals dataset](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) from the UCI Machine Learning Repository
- Deploy the Streamlit app online with [Streamlit Community Cloud](https://streamlit.io/cloud)
- Add input validation and clinical range warnings to the form

## License

This project is free to use and modify for learning, portfolios, or
personal projects. Remember: synthetic data only — never use real
patient data without proper authorization, de-identification, and
ethical/legal review.
