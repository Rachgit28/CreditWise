# 💳 CreditWise – Intelligent Loan Approval System

A Machine Learning project built for **SecureTrust Bank** to automate and improve the accuracy of loan approval decisions. The system analyses applicant details and predicts whether a loan should be **Approved** or **Rejected** — replacing a slow, biased manual verification process.

---

## 📌 Problem Statement

SecureTrust Bank, a mid-sized financial company offering personal and home loans across urban and rural regions of India, faces two key challenges with its manual loan review process:

1. **Good customers sometimes get rejected** → loss of business
2. **High-risk customers sometimes get approved** → financial losses

This project solves that by building an intelligent ML-powered loan classification system.

---

## 📁 Project Structure

```
CreditWise/
├── credit_wise.ipynb        # Main Jupyter Notebook (full ML pipeline)
├── loan_approval_data.csv   # Dataset with 1000 loan applicant records
├── requirements.txt         # Python dependencies
└── README.md
```

---

## 📊 Dataset

The dataset contains **1000 rows**, each representing a loan applicant with the following features:

| Column | Description |
|---|---|
| `Applicant_ID` | Unique applicant ID |
| `Applicant_Income` | Monthly income of applicant |
| `Coapplicant_Income` | Monthly income of co-applicant |
| `Employment_Status` | Salaried / Self-Employed / Business |
| `Age` | Applicant age |
| `Marital_Status` | Married / Single |
| `Dependents` | Number of dependents |
| `Credit_Score` | Credit bureau score |
| `Existing_Loans` | Number of running loans |
| `DTI_Ratio` | Debt-to-Income ratio |
| `Savings` | Savings balance |
| `Collateral_Value` | Value of collateral provided |
| `Loan_Amount` | Loan amount requested |
| `Loan_Term` | Loan duration (months) |
| `Loan_Purpose` | Home / Education / Personal / Business / Car |
| `Property_Area` | Urban / Semi-Urban / Rural |
| `Education_Level` | Graduate / Postgraduate / Not Graduate |
| `Gender` | Male / Female |
| `Employer_Category` | Government / Private / Self |
| `Loan_Approved` *(Target)* | Yes / No |

---

## 🔄 ML Pipeline

### 1. Data Preprocessing
- Handled missing values using `SimpleImputer` (mean for numerical, mode for categorical columns)
- Dropped the non-informative `Applicant_ID` column

### 2. Exploratory Data Analysis (EDA)
- Class balance check via pie chart
- Distribution plots for `Applicant_Income`, `Coapplicant_Income`, `Credit_Score`
- Box plots to detect outliers across key features vs. loan approval
- Histogram of `Credit_Score` and `Applicant_Income` segmented by loan outcome

### 3. Encoding
- **Label Encoding** for ordinal feature: `Education_Level`, `Loan_Approved`
- **One-Hot Encoding** for nominal features: `Employment_Status`, `Marital_Status`, `Loan_Purpose`, `Property_Area`, `Gender`, `Employer_Category`

### 4. Correlation Analysis
- Heatmap of feature correlations
- Sorted correlation with target variable `Loan_Approved`

### 5. Feature Engineering
- Created squared features: `DTI_Ratio_sq`, `Credit_Score_sq`
- Dropped original `DTI_Ratio` and `Credit_Score` after squaring

### 6. Train-Test Split & Scaling
- 80/20 train-test split (`random_state=42`)
- `StandardScaler` applied to all features

### 7. Model Training & Evaluation

Three classification models were trained and compared:

| Model | Metric Focus |
|---|---|
| Logistic Regression | Baseline linear classifier |
| K-Nearest Neighbors (k=5) | Distance-based classifier |
| Gaussian Naive Bayes | Probabilistic classifier |

Each model is evaluated on **Precision, Recall, F1-Score, Accuracy**, and **Confusion Matrix**.

> ✅ **Best Model: Naive Bayes** — selected based on highest Precision score, which minimises false approvals (high-risk customers being incorrectly approved).

---

## ⚙️ How to Run

1. **Clone the repository**
   ```bash
   git clone https://github.com/Rachgit28/CreditWise.git
   cd CreditWise
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Launch the notebook**
   ```bash
   jupyter notebook credit_wise.ipynb
   ```

4. Make sure `loan_approval_data.csv` is in the same directory as the notebook.

---

## 🛠️ Tech Stack

- **Language:** Python 3.x
- **Notebook:** Jupyter
- **Libraries:** pandas, numpy, matplotlib, seaborn, scikit-learn

---

## 👤 Author

**Rachit Rajput**  
📧 28rachitrajput@gmail.com  
🔗 [GitHub – Rachgit28](https://github.com/Rachgit28)
