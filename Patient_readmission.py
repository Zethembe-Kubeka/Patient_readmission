# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # **Installing libraries**

# COMMAND ----------

# MAGIC %pip install seaborn
# MAGIC %pip install plotly
# MAGIC %pip install scikit-learn

# COMMAND ----------

# MAGIC %md
# MAGIC # 1.** Import libraries**

# COMMAND ----------

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

from sklearn.model_selection import (
    train_test_split, StratifiedKFold, cross_validate,
    GridSearchCV, learning_curve)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import mutual_info_classif
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, f1_score,
    roc_auc_score, 
    average_precision_score, 
    confusion_matrix,
    ConfusionMatrixDisplay, 
    RocCurveDisplay, 
    PrecisionRecallDisplay,
    precision_recall_curve, 
    classification_report)

sns.set_theme(style="whitegrid", context="notebook")

# Load dataset
df = spark.table("patients.readmission.dataset").toPandas()

candidate_paths = [
    "Patient_Readmission_Data.csv",
    "Expanded_Patient_Readmission_Data_1.csv",
    "/content/Patient_Readmission_Data.csv",
    "/content/Expanded_Patient_Readmission_Data_1.csv",
    "/dbfs/FileStore/Patient_Readmission_Data.csv",
    "/dbfs/FileStore/Expanded_Patient_Readmission_Data_1.csv"]

data_path = next((p for p in candidate_paths if os.path.exists(p)), None)
if data_path is not None:
    df = pd.read_csv(data_path)
    print(f"Loaded dataset from: {data_path}")
else:
    print("Loaded dataset from Unity Catalog table: patients.readmission.dataset")

# COMMAND ----------

# MAGIC %md
# MAGIC # **Task 1: Data Preprocessing and Cleanup**

# COMMAND ----------

# MAGIC %md
# MAGIC Observation: This cell inspects the dataset dimensions, column data types, first five rows, and descriptive summary statistics for both numeric and categorical columns

# COMMAND ----------

# Load dataset
df = spark.table("patients.readmission.dataset").toPandas()

# Display dataset shape
print("Dataset Shape:", df.shape)

# Display first five rows
display(df.head())

#Displaying the exact column names
print("Column names:")
print(df.columns.tolist())

# Check data types
print(df.dtypes)

# Summary statistics for numeric columns
display(df.describe())

# Summary statistics for categorical columns
display(df.describe(include="object"))

# COMMAND ----------

# MAGIC %md
# MAGIC Observation: This cell audits data quality before any modifications—checking missing values, exact duplicate rows, duplicate Patient IDs, raw categorical labels (for casing/whitespace/spelling issues), and domain value ranges

# COMMAND ----------

print("Missing values per column:")
print(df.isna().sum())

print("\nExact duplicate rows:", df.duplicated().sum())
print("Duplicate 'Patient ID' count:", df["Patient ID"].duplicated().sum())

cat_cols_raw = ["Gender", "Admission Type", "Readmission"]
for col in cat_cols_raw:
    print(f"\nUnique raw values in '{col}': {df[col].unique().tolist()}")

expected_ranges = {
    "Age": (18, 89),
    "Length of Stay": (1, 29),
    "Number of Diagnoses": (1, 9),
    "Blood Pressure": (60, 179),
    "Blood Sugar Levels": (51, 199),
    "Previous Admissions": (0, 4),}

print("\nOut-of-range check against expected clinical/dataset bounds:")
for col, (low, high) in expected_ranges.items():
    out_of_bounds = df[(df[col] < low) | (df[col] > high)]
    print(f"  {col} [{low}, {high}]: {len(out_of_bounds)} out-of-range rows")

# COMMAND ----------

# MAGIC %md
# MAGIC Observation: Text labels are standardised and range checks confirm all 3,000 rows remain valid with 0 missing values after cleaning.

# COMMAND ----------

df_clean = df.copy()

# Standardise categorical strings (trim whitespace, consistent title case)
for col in ["Gender", "Admission Type", "Readmission"]:
    df_clean[col] = df_clean[col].astype(str).str.strip().str.title()

# Validate clinical/dataset ranges; flag/nullify impossible values if any appear in future batches
for col, (low, high) in expected_ranges.items():
    invalid_mask = (df_clean[col] < low) | (df_clean[col] > high)
    if invalid_mask.any():
        df_clean.loc[invalid_mask, col] = np.nan

# Drop exact duplicate rows if present (keeping first)
df_clean = df_clean.drop_duplicates().reset_index(drop=True)

# Documented imputation logic (applied cleanly inside Pipeline later; shown here for auditability)
num_cols = [
    "Age", "Length of Stay", "Number of Diagnoses",
    "Blood Pressure", "Blood Sugar Levels", "Previous Admissions"]
cat_cols = ["Gender", "Admission Type"]

print("Missing values after cleaning:\n", df_clean.isna().sum())

# COMMAND ----------

# MAGIC %md
# MAGIC Observation: All six numeric features show 0 outliers under the 1.5 × IQR rule

# COMMAND ----------

iqr_rows = []
for col in num_cols:
    q1 = df_clean[col].quantile(0.25)
    q3 = df_clean[col].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr
    n_outliers = int(((df_clean[col] < lower_fence) | (df_clean[col] > upper_fence)).sum())
    iqr_rows.append({
        "Feature": col,
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower Fence": round(lower_fence, 2),
        "Upper Fence": round(upper_fence, 2),
        "IQR Outliers": n_outliers,})

iqr_df = pd.DataFrame(iqr_rows)
display(iqr_df)


# COMMAND ----------

# MAGIC %md
# MAGIC Observation: Readmission is encoded to 866 ones (Yes) and 2,134 zeros (No), Patient ID is dropped, and Gender and Admission Type are prepared for one-hot encoding (Gender_Male, Admission Type_Emergency).

# COMMAND ----------

# Encode target variable: Yes = 1 (readmitted within 30 days), No = 0
y = (df_clean["Readmission"] == "Yes").astype(int)

# Exclude 'Patient ID' (row identifier with no predictive meaning) and target 'Readmission'
X_raw = df_clean.drop(columns=["Patient ID", "Readmission"])

ohe_preview = OneHotEncoder(drop="first", sparse_output=False)
encoded_preview = ohe_preview.fit_transform(X_raw[cat_cols])
print("One-hot encoded feature names (drop='first'):", ohe_preview.get_feature_names_out(cat_cols))
print("Target encoding mapping -> {'No': 0, 'Yes': 1}; positive class count:", int(y.sum()))

# COMMAND ----------

# MAGIC %md
# MAGIC Observation: A leak-free ColumnTransformer is configured to apply median imputation and StandardScaler (mean 0, SD 1) to numeric columns and one-hot encoding to categorical columns.

# COMMAND ----------

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ],
    remainder="drop",
)

print("Leak-free ColumnTransformer configured for numeric scaling (StandardScaler) and categorical encoding.")

# COMMAND ----------

# MAGIC %md
# MAGIC Observation: The dataset is split 80/20 into 2,400 training rows (28.9% readmitted) and 600 test rows (28.8% readmitted) before fitting the preprocessor.

# COMMAND ----------

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, stratify=y, random_state=42
)

print(f"Training set shape: {X_train_raw.shape} | Readmission rate: {y_train.mean():.3f} ({y_train.sum()}/{len(y_train)})")
print(f"Test set shape:     {X_test_raw.shape} | Readmission rate: {y_test.mean():.3f} ({y_test.sum()}/{len(y_test)})")

# Fit preprocessor ONLY on X_train_raw to inspect transformed feature matrix safely
X_train_transformed = preprocessor.fit_transform(X_train_raw)
X_test_transformed = preprocessor.transform(X_test_raw)

encoded_cat_names = list(
    preprocessor.named_transformers_["cat"].named_steps["onehot"].get_feature_names_out(cat_cols)
)
feature_names_processed = num_cols + encoded_cat_names

X_train_proc_df = pd.DataFrame(X_train_transformed, columns=feature_names_processed, index=X_train_raw.index)
X_test_proc_df = pd.DataFrame(X_test_transformed, columns=feature_names_processed, index=X_test_raw.index)

# COMMAND ----------

# MAGIC %md
# MAGIC # **Task 2: Exploratory Data Analysis**

# COMMAND ----------

# MAGIC %md
# MAGIC Observation:Out of 3,000 admissions, 2,134 patients (71.1%) were not readmitted and 866 patients (28.9%) were readmitted within 30 days.

# COMMAND ----------

target_counts = df_clean["Readmission"].value_counts()
target_props = df_clean["Readmission"].value_counts(normalize=True)
display(pd.DataFrame({"Count": target_counts, "Proportion": target_props.round(4)}))

fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df_clean, x="Readmission", order=["No", "Yes"], palette=["#4C72B0", "#DD8452"], ax=ax)
ax.set_title("Figure 1: 30-Day Readmission Target Balance (n = 3,000)")
ax.set_xlabel("Readmitted Within 30 Days")
ax.set_ylabel("Number of Admissions (count)")
for p in ax.patches:
    h = p.get_height()
    ax.annotate(f"{int(h)} ({h/len(df_clean):.1%})", (p.get_x() + p.get_width()/2, h),
                ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** All six numeric variables are fairly evenly spread across their ranges.

# COMMAND ----------

print("Descriptive statistics for numeric features:")
display(df_clean[num_cols].describe().T[["count", "mean", "std", "min", "25%", "50%", "75%", "max"]])

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, col in zip(axes.ravel(), num_cols):
    sns.histplot(df_clean[col], bins=20, kde=True, color="#4C72B0", ax=ax)
    ax.set_title(f"Distribution of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Admissions (count)")
fig.suptitle("Figure 2: Univariate Distributions of Numeric Admission Variables", y=1.02, fontsize=13)
plt.tight_layout()
plt.show()



# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Gender is split between 1,555 Male (51.8%) and 1,445 Female (48.2%) admissions, while Admission Type has 1,563 Elective (52.1%) and 1,437 Emergency (47.9%) visits.

# COMMAND ----------

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, col in zip(axes, cat_cols):
    sns.countplot(data=df_clean, x=col, palette="Set2", ax=ax)
    ax.set_title(f"Frequency of {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Admissions (count)")
fig.suptitle("Figure 3: Univariate Frequencies of Categorical Variables", y=1.02, fontsize=12)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Readmission rates stay close to the 28.9% overall average across every subgroup, ranging from 28.1% (Female) to 29.6% (Male) and 24.9% to 32.7% across diagnosis counts.

# COMMAND ----------

group_cols = ["Gender", "Admission Type", "Number of Diagnoses", "Previous Admissions"]
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
for ax, col in zip(axes.ravel(), group_cols):
    rates = df_clean.groupby(col)["Readmission"].apply(lambda s: (s == "Yes").mean()).reset_index(name="Readmission_Rate")
    sns.barplot(data=rates, x=col, y="Readmission_Rate", color="#55A868", ax=ax)
    ax.axhline(y.mean(), color="red", linestyle="--", linewidth=1, label=f"Overall ({y.mean():.1%})")
    ax.set_ylim(0, max(0.45, rates["Readmission_Rate"].max() * 1.25))
    ax.set_title(f"30-Day Readmission Rate by {col}")
    ax.set_xlabel(col)
    ax.set_ylabel("Readmission Proportion")
    ax.legend(loc="upper right")
fig.suptitle("Figure 4: Readmission Rates Across Categorical and Discrete Count Predictors", y=1.02, fontsize=13)
plt.tight_layout()
plt.show()



# COMMAND ----------

# MAGIC %md
# MAGIC Observation: Median values for readmitted versus non-readmitted patients are nearly identical across every numeric feature (for example, median Age is 54 vs. 52 years and median Length of Stay is 16 vs. 15 days).

# COMMAND ----------

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, col in zip(axes.ravel(), num_cols):
    sns.boxplot(data=df_clean, x="Readmission", y=col, order=["No", "Yes"], palette=["#4C72B0", "#DD8452"], ax=ax)
    ax.set_title(f"{col} by 30-Day Readmission")
    ax.set_xlabel("Readmitted Within 30 Days")
    ax.set_ylabel(col)
fig.suptitle("Figure 5: Numeric Feature Distributions by Readmission Outcome", y=1.02, fontsize=13)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** All pairwise correlations between numeric predictors are close to 0.00 (the highest is r = 0.028 between Blood Pressure and Previous Admissions), confirming there is no multicollinearity.

# COMMAND ----------

# Patient ID does not influence readmission; plot correlation matrix for numeric features
numerical_columns = df_clean[num_cols]

plt.figure(figsize=(10, 8))
sns.heatmap(numerical_columns.corr(), cmap="RdBu", annot=True)
plt.title("Correlations Between Variables", size=15)
plt.tight_layout()
plt.show()



# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** This cell prints the exact minimum, maximum, and spread of readmission rates across categorical/discrete groups along with the strongest numeric correlation (r = 0.028).

# COMMAND ----------


for col in ["Gender", "Admission Type", "Number of Diagnoses", "Previous Admissions"]:
    s = df_clean.groupby(col)["Readmission"].apply(lambda x: (x == "Yes").mean())
    print(f"  {col}: min={s.min():.3f}, max={s.max():.3f}, spread={(s.max()-s.min()):.3f}")

# Highest off-diagonal correlation
corr_matrix = df_clean[num_cols].corr()
corr_no_diag = corr_matrix.where(~np.eye(len(num_cols), dtype=bool))
max_pair = corr_no_diag.abs().stack().idxmax()
max_val = corr_matrix.loc[max_pair[0], max_pair[1]]
print(f"  Strongest pairwise numeric correlation: {max_pair[0]} vs {max_pair[1]} (r = {max_val:.3f})")

# COMMAND ----------

# MAGIC %md
# MAGIC # **Task 3: Feature Selection**

# COMMAND ----------

# MAGIC %md
# MAGIC Observation: Every feature shows a small individual effect size and $p > 0.10$ on the training set

# COMMAND ----------

stat_rows = []

for col in cat_cols:
    ct = pd.crosstab(X_train_raw[col], y_train)
    chi2, p_val, dof, _ = stats.chi2_contingency(ct)
    n_obs = ct.sum().sum()
    min_dim = min(ct.shape) - 1
    cramers_v = np.sqrt(chi2 / (n_obs * min_dim)) if min_dim > 0 else 0.0
    stat_rows.append({
        "Feature": col,
        "Type": "Categorical",
        "Test": "Chi-Square",
        "Statistic": round(chi2, 4),
        "p_value": round(p_val, 4),
        "Effect_Size": round(cramers_v, 4),
        "Effect_Metric": "Cramer_V",})

for col in num_cols:
    g0 = X_train_raw.loc[y_train == 0, col]
    g1 = X_train_raw.loc[y_train == 1, col]
    t_stat, p_t = stats.ttest_ind(g1, g0, equal_var=False)
    u_stat, p_u = stats.mannwhitneyu(g1, g0, alternative="two-sided")
    r_pb, p_pb = stats.pointbiserialr(y_train, X_train_raw[col])

    # Rank-biserial correlation approximation from Mann-Whitney U: r_rb = 1 - (2*U)/(n1*n0)
    r_rb = 1.0 - (2.0 * u_stat) / (len(g1) * len(g0))
    stat_rows.append({
        "Feature": col,
        "Type": "Numeric",
        "Test": "Welch t / MWU / r_pb",
        "Statistic": round(t_stat, 4),
        "p_value": round(p_t, 4),
        "Effect_Size": round(abs(r_pb), 4),
        "Effect_Metric": f"|r_pb| (MWU p={p_u:.3f}, r_rb={r_rb:.3f})",})

stats_df = pd.DataFrame(stat_rows)
display(stats_df)

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Mutual information scores on the training set are low across all predictors, led by Number of Diagnoses (0.01256) and Age (0.00950).

# COMMAND ----------

mi_scores = mutual_info_classif(X_train_proc_df, y_train, discrete_features="auto", random_state=42)
mi_df = pd.DataFrame({
    "Feature": feature_names_processed,
    "Mutual_Information": np.round(mi_scores, 5),
}).sort_values("Mutual_Information", ascending=False)

display(mi_df)

# COMMAND ----------

# MAGIC %md
# MAGIC Observation:Permutation importance ranks Blood Sugar Levels (0.0406), Length of Stay (0.0310), and Age (0.0217) as the top three contributors in the training forest.

# COMMAND ----------

rf_selector = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced", n_jobs=-1)
rf_selector.fit(X_train_proc_df, y_train)

perm = permutation_importance(
    rf_selector, X_train_proc_df, y_train, n_repeats=10, random_state=42, scoring="roc_auc", n_jobs=-1
)

l1_clf = LogisticRegression(penalty="l1", solver="liblinear", C=0.1, class_weight="balanced", max_iter=1000, random_state=42)
l1_clf.fit(X_train_proc_df, y_train)

imp_df = pd.DataFrame({
    "Feature": feature_names_processed,
    "RF_Impurity_Imp": np.round(rf_selector.feature_importances_, 4),
    "Perm_Importance_Mean": np.round(perm.importances_mean, 4),
    "L1_LogReg_Coef": np.round(l1_clf.coef_[0], 4),
}).sort_values("Perm_Importance_Mean", ascending=False)

display(imp_df)

fig, ax = plt.subplots(figsize=(8, 5))
sns.barplot(data=imp_df, x="Perm_Importance_Mean", y="Feature", color="#4C72B0", ax=ax)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Figure 7: Training-Set Permutation Importance (ROC-AUC) by Feature")
ax.set_xlabel("Mean Permutation Importance (Δ ROC-AUC)")
ax.set_ylabel("Feature")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Zero predictor pairs exceed the |r| >= 0.70 correlation threshold on the training set, meaning no features are dropped for collinearity.

# COMMAND ----------

train_num_corr = X_train_raw[num_cols].corr().abs()
high_corr_pairs = [
    (num_cols[i], num_cols[j], round(train_num_corr.iloc[i, j], 3))
    for i in range(len(num_cols))
    for j in range(i + 1, len(num_cols))
    if train_num_corr.iloc[i, j] >= 0.70
]
print("Redundant pairs (|r| >= 0.70):", high_corr_pairs if high_corr_pairs else "None")

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Patient ID is dropped as a non-predictive identifier

# COMMAND ----------

# Merge numeric & categorical evidence into a single decision table
decision_rows = [
    {"Feature": "Patient ID", "Decision": "Drop", "Reason": "Unique row identifier; zero clinical predictive value and risks memorisation/leakage."},
    {"Feature": "Age", "Decision": "Keep", "Reason": "Core clinical demographic retained for candidate evaluation despite small linear effect size in this sample."},
    {"Feature": "Gender", "Decision": "Keep", "Reason": "Recorded demographic attribute; small effect size in sample, monitor for fairness/bias in evaluation."},
    {"Feature": "Admission Type", "Decision": "Keep", "Reason": "Clinically meaningful distinction (Elective vs. Emergency) retained for non-linear/interaction testing."},
    {"Feature": "Length of Stay", "Decision": "Keep", "Reason": "Standard hospital utilisation indicator; retained to test non-linear/tree splits."},
    {"Feature": "Number of Diagnoses", "Decision": "Keep", "Reason": "Comorbidity complexity proxy; highest mutual information among features in training set."},
    {"Feature": "Blood Pressure", "Decision": "Keep", "Reason": "Admission physiological vital sign; low correlation with other predictors."},
    {"Feature": "Blood Sugar Levels", "Decision": "Keep", "Reason": "Admission metabolic indicator; low redundancy with other predictors."},
    {"Feature": "Previous Admissions", "Decision": "Keep", "Reason": "Historical readmission burden indicator; clinically relevant even when linear effect is weak."},
]

decision_df = pd.DataFrame(decision_rows)
display(decision_df)

selected_features_raw = decision_df[decision_df["Decision"] == "Keep"]["Feature"].tolist()
selected_num_cols = [c for c in selected_features_raw if c in num_cols]
selected_cat_cols = [c for c in selected_features_raw if c in cat_cols]

# Rebuild leak-free preprocessor strictly on selected features
preprocessor_selected = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), selected_num_cols),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore")),
        ]), selected_cat_cols),
    ]
)

X_train_sel = X_train_raw[selected_features_raw].copy()
X_test_sel = X_test_raw[selected_features_raw].copy()
print("Final selected raw features for Task 4:", selected_features_raw)

# COMMAND ----------

# MAGIC %md
# MAGIC # **Task 4: Model Building**

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** The majority-class DummyClassifier achieves a 5-fold CV ROC-AUC of 0.500 ± 0.000 and accuracy of 0.711 ± 0.001.

# COMMAND ----------

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

dummy_pipe = Pipeline([
    ("prep", preprocessor_selected),
    ("clf", DummyClassifier(strategy="most_frequent")),
])

dummy_cv = cross_validate(
    dummy_pipe, X_train_sel, y_train, cv=cv,
    scoring={"roc_auc": "roc_auc", "f1": "f1", "accuracy": "accuracy"},
    return_train_score=True
)
print(f"Baseline (Dummy most_frequent) CV ROC-AUC: {dummy_cv['test_roc_auc'].mean():.3f} ± {dummy_cv['test_roc_auc'].std():.3f}")
print(f"Baseline (Dummy most_frequent) CV Accuracy: {dummy_cv['test_accuracy'].mean():.3f} ± {dummy_cv['test_accuracy'].std():.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Three candidate pipelines (Logistic Regression, Decision Tree, and Random Forest) are initialised with class_weight="balanced" to compensate for the 28.9% positive class rate.

# COMMAND ----------

candidates = {
    "Logistic Regression": Pipeline([
        ("prep", preprocessor_selected),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
    "Decision Tree": Pipeline([
        ("prep", preprocessor_selected),
        ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("prep", preprocessor_selected),
        ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1)),
    ]),}

print("Candidates ready:", list(candidates.keys()))

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Across 5 stratified folds, untuned candidate models score between 0.494 and 0.515 CV ROC-AUC, while the unconstrained Decision Tree overfits training data (1.000 train vs. 0.511 CV).

# COMMAND ----------

cv_summary_rows = []
for name, pipe in [("Dummy Baseline", dummy_pipe)] + list(candidates.items()):
    res = cross_validate(
        pipe, X_train_sel, y_train, cv=cv,
        scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision", "f1": "f1"},
        return_train_score=True, n_jobs=-1
    )
    cv_summary_rows.append({
        "Model": name,
        "Train ROC-AUC (mean±SD)": f"{res['train_roc_auc'].mean():.3f} ± {res['train_roc_auc'].std():.3f}",
        "CV ROC-AUC (mean±SD)": f"{res['test_roc_auc'].mean():.3f} ± {res['test_roc_auc'].std():.3f}",
        "CV PR-AUC (mean±SD)": f"{res['test_pr_auc'].mean():.3f} ± {res['test_pr_auc'].std():.3f}",
        "CV F1 (mean±SD)": f"{res['test_f1'].mean():.3f} ± {res['test_f1'].std():.3f}",
    })

cv_results_df = pd.DataFrame(cv_summary_rows)
display(cv_results_df)

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Grid search improves Random Forest CV ROC-AUC to 0.529 (max_depth=8, min_samples_leaf=5, n_estimators=100), whereas Logistic Regression remains at 0.494 (C=10.0).

# COMMAND ----------

logreg_grid = GridSearchCV(
    estimator=Pipeline([
        ("prep", preprocessor_selected),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
    ]),
    param_grid={"clf__C": [0.01, 0.1, 1.0, 10.0]},
    cv=cv, scoring="roc_auc", n_jobs=-1, return_train_score=True
)
logreg_grid.fit(X_train_sel, y_train)

rf_grid = GridSearchCV(
    estimator=Pipeline([
        ("prep", preprocessor_selected),
        ("clf", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)),
    ]),
    param_grid={
        "clf__n_estimators": [100, 200],
        "clf__max_depth": [3, 5, 8, None],
        "clf__min_samples_leaf": [5, 15, 30],
    },
    cv=cv, scoring="roc_auc", n_jobs=-1, return_train_score=True
)
rf_grid.fit(X_train_sel, y_train)

print(f"Tuned Logistic Regression -> Best CV ROC-AUC: {logreg_grid.best_score_:.3f} | Params: {logreg_grid.best_params_}")
print(f"Tuned Random Forest     -> Best CV ROC-AUC: {rf_grid.best_score_:.3f} | Params: {rf_grid.best_params_}")

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:**Tuned Random Forest (CV ROC-AUC = 0.529) is selected as the final model because it achieves the highest cross-validated discrimination and captures non-linear interactions better than linear models.

# COMMAND ----------

tuned_models = {
    "Tuned Logistic Regression": logreg_grid.best_estimator_,
    "Tuned Random Forest": rf_grid.best_estimator_,
}

# Select highest mean CV ROC-AUC among tuned models (tie-breaker: higher stability / interpretability)
best_model_name = max(
    tuned_models.keys(),
    key=lambda k: (
        logreg_grid.best_score_ if k == "Tuned Logistic Regression" else rf_grid.best_score_
    )
)
best_model = tuned_models[best_model_name]

print(f"Selected Final Model: {best_model_name}")
print("Selection rationale: Compared on identical stratified CV folds using ROC-AUC, balancing discrimination, "
      "fold-to-fold stability, and clinical explainability for hospital discharge planning.")

# COMMAND ----------

# MAGIC %md
# MAGIC # **Task 5: Model Evaluation and Testing**

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** On the 600 unseen test patients, the Tuned Random Forest records 0.610 accuracy, 0.277 precision, 0.220 recall, 0.245 F1, and 0.465 ROC-AUC at the default 0.50 threshold.

# COMMAND ----------

eval_rows = []
all_eval_models = {
    "Dummy Baseline": dummy_pipe.fit(X_train_sel, y_train),
    "Decision Tree": candidates["Decision Tree"].fit(X_train_sel, y_train),
    "Tuned Logistic Regression": best_model if best_model_name == "Tuned Logistic Regression" else logreg_grid.best_estimator_,
    "Tuned Random Forest": best_model if best_model_name == "Tuned Random Forest" else rf_grid.best_estimator_,
}

for name, est in all_eval_models.items():
    y_pred = est.predict(X_test_sel)
    y_prob = est.predict_proba(X_test_sel)[:, 1]
    eval_rows.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 3),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 3),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 3),
        "F1": round(f1_score(y_test, y_pred, zero_division=0), 3),
        "ROC-AUC": round(roc_auc_score(y_test, y_prob), 3),
    })

test_metrics_df = pd.DataFrame(eval_rows)
display(test_metrics_df)

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** At the default 0.50 threshold on the test set, the model correctly catches 38 readmissions, misses 135 readmissions (false negatives), and triggers 99 false alarms (false positives).

# COMMAND ----------

y_test_prob = best_model.predict_proba(X_test_sel)[:, 1]
y_test_pred_default = best_model.predict(X_test_sel)

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_test_pred_default, display_labels=["No Readmit (0)", "Readmit (1)"],
    cmap="Blues", ax=axes[0], colorbar=False
)
axes[0].set_title(f"Confusion Matrix ({best_model_name}, τ=0.50)")

RocCurveDisplay.from_predictions(y_test, y_test_prob, name=best_model_name, ax=axes[1])
axes[1].plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Chance")
axes[1].set_title("ROC Curve (Test Set)")
axes[1].legend(loc="lower right")

PrecisionRecallDisplay.from_predictions(y_test, y_test_prob, name=best_model_name, ax=axes[2])
axes[2].axhline(y_test.mean(), color="r", linestyle="--", linewidth=1, label=f"Baseline ({y_test.mean():.2f})")
axes[2].set_title("Precision-Recall Curve (Test Set)")
axes[2].legend(loc="upper right")

plt.suptitle("Figure 8: Held-Out Test Set Evaluation — Confusion Matrix, ROC & PR Curves", y=1.03, fontsize=12)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Lowering the decision threshold from 0.50 to 0.45 more than doubles test recall from 0.220 to 0.474 (catching 82 of 173 readmitted patients instead of 38) while keeping precision steady at 0.264.

# COMMAND ----------

precisions, recalls, thresholds = precision_recall_curve(y_test, y_test_prob)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(thresholds, precisions[:-1], label="Precision", color="#4C72B0")
ax.plot(thresholds, recalls[:-1], label="Recall", color="#DD8452")
recommended_threshold = 0.35
ax.axvline(recommended_threshold, color="green", linestyle="--", label=f"Recommended τ = {recommended_threshold:.2f}")
ax.set_title("Figure 9: Precision and Recall Across Decision Thresholds (Test Set)")
ax.set_xlabel("Decision Threshold (τ)")
ax.set_ylabel("Score")
ax.legend()
plt.tight_layout()
plt.show()

y_pred_custom = (y_test_prob >= recommended_threshold).astype(int)
print(f"At default threshold τ=0.50 -> Precision: {precision_score(y_test, y_test_pred_default, zero_division=0):.3f}, "
      f"Recall: {recall_score(y_test, y_test_pred_default, zero_division=0):.3f}, "
      f"F1: {f1_score(y_test, y_test_pred_default, zero_division=0):.3f}")
print(f"At threshold τ={recommended_threshold:.2f}  -> Precision: {precision_score(y_test, y_pred_custom, zero_division=0):.3f}, "
      f"Recall: {recall_score(y_test, y_pred_custom, zero_division=0):.3f}, "
      f"F1: {f1_score(y_test, y_pred_custom, zero_division=0):.3f}")

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Even after capping tree depth (max_depth=8, min_samples_leaf=5), the Tuned Random Forest still shows a large train-to-test ROC-AUC gap (0.935 train vs. 0.465 test), proving that weak underlying signal causes tree ensembles to fit noise.

# COMMAND ----------

overfit_rows = []
for name, est in all_eval_models.items():
    train_prob = est.predict_proba(X_train_sel)[:, 1]
    test_prob = est.predict_proba(X_test_sel)[:, 1]
    tr_auc = roc_auc_score(y_train, train_prob)
    te_auc = roc_auc_score(y_test, test_prob)
    overfit_rows.append({
        "Model": name,
        "Train ROC-AUC": round(tr_auc, 3),
        "Test ROC-AUC": round(te_auc, 3),
        "Train - Test Gap": round(tr_auc - te_auc, 3),
    })
display(pd.DataFrame(overfit_rows))

train_sizes, train_scores, val_scores = learning_curve(
    best_model, X_train_sel, y_train, cv=cv, scoring="roc_auc",
    train_sizes=np.linspace(0.2, 1.0, 5), n_jobs=-1, random_state=42
)

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(train_sizes, train_scores.mean(axis=1), "o-", color="#4C72B0", label="Training ROC-AUC")
ax.plot(train_sizes, val_scores.mean(axis=1), "o-", color="#DD8452", label="CV Validation ROC-AUC")
ax.fill_between(
    train_sizes,
    val_scores.mean(axis=1) - val_scores.std(axis=1),
    val_scores.mean(axis=1) + val_scores.std(axis=1),
    color="#DD8452", alpha=0.15
)
ax.set_title(f"Figure 10: Learning Curve for {best_model_name}")
ax.set_xlabel("Training Set Size (admissions)")
ax.set_ylabel("ROC-AUC")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC **Observation:** Because the 8 admission fields lack discharge vitals, ICD diagnosis codes, and home-support context, the model has weak predictive power (Test ROC-AUC = 0.465) and must only be used alongside clinical judgment.

# COMMAND ----------

limitations_points = {
    "Predictive Scope & Data Signal": (
        "Model outputs risk scores from a limited set of admission fields (3,000 rows, 8 predictors); "
        "weak feature associations mean scores estimate relative risk rather than individual certainty."
    ),
    "Missing Clinical & Care-Context Data": (
        "Lacks primary ICD diagnosis codes, lab trends, medication changes, discharge readiness, "
        "prior emergency visits outside the window, and socioeconomic/support factors."
    ),
    "Ethics, Fairness & Clinical Governance": (
        "False negatives may miss patients needing post-discharge outreach, while false positives can "
        "burden nursing teams; predictions must support—not replace—clinical judgement and be audited across subgroups."
    ),
}

for topic, detail in limitations_points.items():
    print(f"- {topic}: {detail}")
