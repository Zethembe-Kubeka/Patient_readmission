# Patient_readmission
# 🏥 Patient Readmission Analysis & Prediction

### Turning Healthcare Data into Meaningful Insights

**Can patient data help identify patterns associated with hospital readmission?**

Hospital readmissions are an important healthcare performance indicator. Understanding the characteristics and admission patterns of patients who return to hospital can help healthcare organisations investigate potential risks, evaluate patient outcomes and identify opportunities for improvement.

In this project, I explored a dataset containing **3,000 patient records** to investigate readmission patterns, assess data quality, identify meaningful trends and prepare the data for predictive modelling.

The project demonstrates my ability to take a raw dataset through the data analytics workflow — from inspection and preprocessing to exploratory analysis, interpretation and machine learning preparation.

---

## 📌 Project Overview

| Project detail | Description |
|---|---|
| Industry | Healthcare |
| Project type | Data Analytics & Machine Learning |
| Dataset | Patient Readmission |
| Records | 3,000 |
| Features | 10 columns |
| Programming language | Python |
| Main libraries | Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn |
| Target variable | Readmission |

### 🎯 Business Problem

Healthcare providers need to understand which patient characteristics and hospital admission patterns are associated with readmission.

The objective of this project is to investigate:

- What proportion of patients are readmitted?
- Are certain age groups associated with higher readmission rates?
- Does admission type have a relationship with readmission?
- Does hospital length of stay show any noticeable patterns?
- Are previous admissions associated with readmission?
- Can patient information be used to develop a machine learning model that predicts readmission?

**Project objective:** Transform patient records into actionable analytical insights and prepare a reliable dataset for predictive modelling.

---

## 📊 Dataset Description

The dataset contains 3,000 patient records and the following variables:

| Column | Description |
|---|---|
| Patient ID | Unique patient identifier |
| Age | Patient age |
| Gender | Male or Female |
| Admission Type | Elective or Emergency |
| Length of Stay | Number of days spent in hospital |
| Number of Diagnoses | Number of recorded diagnoses |
| Blood Pressure | Recorded blood pressure measurement |
| Blood Sugar Levels | Recorded blood sugar measurement |
| Previous Admissions | Number of previous hospital admissions |
| Readmission | Whether the patient was readmitted |

**Target variable:** `Readmission`

- `Yes` – Patient was readmitted.
- `No` – Patient was not readmitted.

---

## 🔍 Data Preprocessing & Cleaning

Before conducting the analysis, I performed data-quality checks to assess the reliability and completeness of the dataset.

### Data quality findings

| Quality check | Result |
|---|---:|
| Total records | 3,000 |
| Total columns | 10 |
| Missing values | 0 |
| Duplicate rows | 0 |
| Duplicate patient IDs | 0 |
| IQR outliers detected | 0 |

### Preprocessing performed

- Loaded and inspected the dataset using Pandas.
- Reviewed data types and summary statistics.
- Checked missing values and duplicate records.
- Investigated unique categorical values and formatting consistency.
- Checked numeric values for plausible ranges.
- Used the Interquartile Range (IQR) method to investigate outliers.
- Encoded categorical variables into numerical representations.
- Separated the target variable from the input features.
- Applied StandardScaler to continuous numerical features.
- Split the data into training (80%) and testing (20%) sets.

**Important:** No missing values or IQR outliers were detected, so no imputation or outlier removal was required. Clinical measurement units and definitions still need confirmation.

---

## 📈 Exploratory Data Analysis (EDA)

The analysis focused on understanding patient demographics, admission characteristics and readmission patterns.

### 1. Readmission distribution

Out of 3,000 patients:

- 2,134 patients (71.13%) were not readmitted.
- 866 patients (28.87%) were readmitted.

**Key insight:** The target variable is moderately imbalanced, with considerably more non-readmitted patients than readmitted patients. This is important when selecting and evaluating machine learning models.

### 2. Gender distribution

- Male patients: 1,555 (51.8%).
- Female patients: 1,445 (48.2%).

The dataset has a relatively balanced gender distribution.

### 3. Age and readmission

The average patient age is approximately 53.5 years, with ages ranging from 18 to 89.

Patients aged 70–79 recorded the highest readmission rate among the analysed age groups, at 32.8%.

**Key insight:** Age may be worth investigating as a predictive feature, although readmission rates do not consistently increase with age.

### 4. Admission type

- Elective admissions: 1,563 (52.1%).
- Emergency admissions: 1,437 (47.9%).

Readmission rates:

- Elective: 29.4%.
- Emergency: 28.3%.

**Key insight:** Emergency admissions did not have a higher readmission rate in this dataset, challenging the initial assumption that emergency admissions would necessarily be associated with more readmissions.

### 5. Length of hospital stay

- Minimum stay: 1 day.
- Average stay: approximately 15.2 days.
- Maximum stay: 29 days.

The 15–21-day group recorded a 30.6% readmission rate, compared with 26.8% among patients staying 1–7 days.

**Key insight:** Length of stay may be worth investigating further, although the relationship is not consistently increasing.

### 6. Previous hospital admissions

Patients had between zero and four previous admissions.

Patients with zero previous admissions recorded a 30.9% readmission rate.

**Key insight:** The relationship between previous admissions and readmission was not consistently increasing. Further analysis is needed to establish whether this feature contributes useful predictive information.

---

## 💡 Key Analytical Findings

The analysis revealed several interesting patterns:

1. Approximately 29% of patients were readmitted.
2. The age group 70–79 had the highest observed readmission rate.
3. Elective admissions had a slightly higher readmission rate than emergency admissions.
4. Longer hospital stays showed some variation in readmission rates.
5. Previous admissions did not show a consistent increasing relationship with readmission.
6. Average numerical measurements were relatively similar between readmitted and non-readmitted patients.

### An important analytical challenge

One of the most interesting findings was how similar the average numerical characteristics were between the readmitted and non-readmitted groups.

This raises an important question:

**Can individual patient characteristics accurately explain readmission, or do combinations of variables provide more useful predictive information?**

This question provides the foundation for the next stage of the project.

---

## 🤖 Machine Learning Preparation

The dataset was prepared for a supervised classification problem.

### Feature preparation

- Removed `Patient ID` from the predictive features because it is an identifier.
- Encoded Gender, Admission Type and Readmission.
- Separated the target variable from the independent variables.
- Used an 80/20 train-test split.
- Standardized continuous numerical features using StandardScaler.
- Fitted the scaler on training data only to prevent data leakage.

### Proposed machine learning models

The following models are suitable candidates for further investigation:

| Model | Purpose |
|---|---|
| Logistic Regression | Establish a baseline classification model |
| Decision Tree | Identify interpretable decision patterns |
| Random Forest | Investigate combinations of predictive features |
| K-Nearest Neighbours | Compare predictions based on patient similarity |

### Model evaluation

Accuracy alone will not be sufficient because the target classes are imbalanced.

The proposed evaluation metrics are:

- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

Particular attention will be given to recall for the readmitted class.

**Note:** These models are proposed next steps. No predictive performance or model results are claimed at this stage.

---

## 🛠️ Tools & Technologies

- **Python:** Data analysis and preprocessing.
- **Pandas:** Data manipulation and cleaning.
- **NumPy:** Numerical operations.
- **Matplotlib:** Data visualisation.
- **Seaborn:** Statistical visualisation.
- **Scikit-learn:** Preprocessing, feature scaling and machine learning preparation.
- **Jupyter Notebook / Databricks:** Development environment.
- **GitHub:** Project documentation and version control.

---

## 📂 Project Structure

```text
patient-readmission-analysis/
│
├── data/
│   └── Patient_Readmission_Data.csv
│
├── notebooks/
│   ├── 01_Data_Inspection.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Exploratory_Data_Analysis.ipynb
│   └── 04_Machine_Learning.ipynb
│
├── images/
│   ├── readmission_distribution.png
│   ├── age_readmission.png
│   ├── admission_type.png
│   ├── length_of_stay.png
│   └── correlation_heatmap.png
│
├── README.md
└── requirements.txt
```

---

## 🚀 How to Run This Project

1. Clone or download this repository.
2. Install the required Python libraries.
3. Place the dataset in the `data/` folder.
4. Open the notebooks using Jupyter Notebook or Databricks.
5. Run the notebooks in numerical order.

Install dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

---

## 🎓 Skills Demonstrated

Through this project, I demonstrate practical experience in:

- Data cleaning and preprocessing.
- Data quality assessment.
- Exploratory Data Analysis.
- Statistical interpretation.
- Data visualisation.
- Categorical encoding.
- Feature scaling and normalization.
- Train-test splitting.
- Understanding data leakage.
- Machine learning preparation.
- Translating analytical findings into meaningful insights.

---

## 🔮 Future Improvements

The next phase of this project will focus on:

- Building and comparing classification models.
- Investigating feature importance.
- Analysing relationships between multiple patient variables.
- Addressing class imbalance where appropriate.
- Evaluating model performance.
- Developing an interactive healthcare analytics dashboard.
- Exploring how analytical findings could support healthcare decision-making.

---

## ⚠️ Project Limitations

This dataset is used for educational and portfolio purposes.

The analysis identifies descriptive associations, not causal relationships. The available data does not establish why a patient was readmitted, the clinical circumstances of readmission or the exact readmission time window.

Clinical measurement units and definitions also require verification before drawing clinical conclusions.

Any predictive model developed from this dataset would require further validation before being considered for real-world healthcare use.

---

## 👋 About This Project

I am developing my skills in Data Analytics and Data Science, with a particular interest in using data to solve practical business and operational problems.

This project reflects my approach to analytical work: understand the problem, investigate the data, identify patterns, communicate findings and use evidence to guide the next step.

**I believe data analysis is not just about producing numbers. It is about understanding what those numbers mean and the questions they help us answer.**


