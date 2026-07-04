"""
Employee Attrition Analysis
============================
Goal: Understand and predict employee turnover, and surface the factors
driving resignation (age, salary, department, overtime, satisfaction, etc.)
for an HR-facing dashboard of KPIs.

Pipeline:
1. Load + clean data
2. EDA - attrition rate by department, overtime, income, satisfaction, tenure
3. Preprocessing + train/test split
4. Classification models: Logistic Regression, Random Forest, Gradient Boosting
5. Evaluate: Accuracy, Recall, ROC-AUC, confusion matrix
6. HR KPI dashboard (multi-panel summary of attrition drivers)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, recall_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report
)
from sklearn.inspection import permutation_importance

sns.set_theme(style="whitegrid")
OUT = "/home/claude/employee_attrition/outputs"

# ------------------------------------------------------------------
# 1. Load data
# ------------------------------------------------------------------
df = pd.read_csv("/home/claude/employee_attrition/data/hr_attrition.csv")
df["Attrition_flag"] = (df["Attrition"] == "Yes").astype(int)
print("Dataset shape:", df.shape)
print(df["Attrition"].value_counts())

# ------------------------------------------------------------------
# 2. EDA
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 10))

attr_by_dept = df.groupby("Department")["Attrition_flag"].mean().sort_values()
attr_by_dept.plot(kind="bar", ax=axes[0, 0], color="#c0392b")
axes[0, 0].set_title("Attrition Rate by Department")
axes[0, 0].set_ylabel("Attrition Rate")
axes[0, 0].tick_params(axis="x", rotation=15)

attr_by_ot = df.groupby("OverTime")["Attrition_flag"].mean()
attr_by_ot.plot(kind="bar", ax=axes[0, 1], color="#e67e22")
axes[0, 1].set_title("Attrition Rate: Overtime vs No Overtime")
axes[0, 1].set_ylabel("Attrition Rate")

sns.boxplot(data=df, x="Attrition", y="MonthlyIncome", ax=axes[1, 0], palette=["#2ecc71", "#c0392b"])
axes[1, 0].set_title("Monthly Income by Attrition Status")

attr_by_wlb = df.groupby("WorkLifeBalance")["Attrition_flag"].mean()
attr_by_wlb.plot(kind="bar", ax=axes[1, 1], color="#2980b9")
axes[1, 1].set_title("Attrition Rate by Work-Life Balance (1=Low, 4=High)")
axes[1, 1].set_ylabel("Attrition Rate")

plt.tight_layout()
plt.savefig(f"{OUT}/eda_overview.png", dpi=150)
plt.close()
print("Saved EDA overview plot.")

# ------------------------------------------------------------------
# 3. Preprocessing
# ------------------------------------------------------------------
drop_cols = ["EmployeeID", "Attrition", "Attrition_flag"]
X = df.drop(columns=drop_cols)
y = df["Attrition_flag"]

cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = X.select_dtypes(exclude="object").columns.tolist()

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), cat_cols),
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------------------------------------------------
# 4. Models
# ------------------------------------------------------------------
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42, class_weight="balanced"),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42),
}

results = {}
plt.figure(figsize=(7, 6))

for name, clf in models.items():
    pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_proba = pipe.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    results[name] = {"pipeline": pipe, "accuracy": acc, "recall": rec, "roc_auc": auc,
                      "y_pred": y_pred, "y_proba": y_proba}

    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")

    print(f"\n=== {name} ===")
    print(f"Accuracy: {acc:.3f}  Recall: {rec:.3f}  ROC-AUC: {auc:.3f}")
    print(classification_report(y_test, y_pred, target_names=["Stayed", "Attrited"]))

plt.plot([0, 1], [0, 1], "k--", alpha=0.4)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Model Comparison")
plt.legend()
plt.tight_layout()
plt.savefig(f"{OUT}/roc_curves.png", dpi=150)
plt.close()
print("Saved ROC curve comparison.")

best_name = max(results, key=lambda k: results[k]["roc_auc"])
best = results[best_name]
cm = confusion_matrix(y_test, best["y_pred"])

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Stayed", "Attrited"], yticklabels=["Stayed", "Attrited"])
plt.title(f"Confusion Matrix - {best_name}")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(f"{OUT}/confusion_matrix_best_model.png", dpi=150)
plt.close()
print(f"\nBest model by ROC-AUC: {best_name}")

# Feature importance
best_pipe = best["pipeline"]
perm = permutation_importance(best_pipe, X_test, y_test, n_repeats=10, random_state=42, scoring="roc_auc")
imp_df = pd.DataFrame({"feature": X_test.columns, "importance": perm.importances_mean}).sort_values(
    "importance", ascending=False).head(15)

plt.figure(figsize=(8, 6))
sns.barplot(data=imp_df, x="importance", y="feature", color="#8e44ad")
plt.title(f"Top 15 Feature Importances - {best_name}")
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance.png", dpi=150)
plt.close()
print("Saved feature importance plot.")

summary = pd.DataFrame({
    name: {"Accuracy": r["accuracy"], "Recall": r["recall"], "ROC-AUC": r["roc_auc"]}
    for name, r in results.items()
}).T
summary.to_csv(f"{OUT}/model_comparison.csv")
print("\n=== Model Comparison ===")
print(summary.round(3))

# ------------------------------------------------------------------
# 5. HR KPI Dashboard
# ------------------------------------------------------------------
fig = plt.figure(figsize=(15, 9))
gs = gridspec.GridSpec(3, 3, figure=fig)

overall_rate = df["Attrition_flag"].mean()
avg_income = df["MonthlyIncome"].mean()
avg_tenure = df["YearsAtCompany"].mean()
headcount = len(df)

ax_kpi = fig.add_subplot(gs[0, :])
ax_kpi.axis("off")
kpis = [
    ("Headcount", f"{headcount:,}"),
    ("Attrition Rate", f"{overall_rate:.1%}"),
    ("Avg Monthly Income", f"${avg_income:,.0f}"),
    ("Avg Tenure (yrs)", f"{avg_tenure:.1f}"),
]
for i, (label, val) in enumerate(kpis):
    ax_kpi.text(0.05 + i * 0.24, 0.6, val, fontsize=22, fontweight="bold", color="#2c3e50")
    ax_kpi.text(0.05 + i * 0.24, 0.15, label, fontsize=12, color="#7f8c8d")

ax1 = fig.add_subplot(gs[1, 0])
df.groupby("JobSatisfaction")["Attrition_flag"].mean().plot(kind="bar", ax=ax1, color="#e74c3c")
ax1.set_title("Attrition by Job Satisfaction")
ax1.set_xlabel("Satisfaction (1-4)")

ax2 = fig.add_subplot(gs[1, 1])
df.groupby("BusinessTravel")["Attrition_flag"].mean().plot(kind="bar", ax=ax2, color="#3498db")
ax2.set_title("Attrition by Business Travel")
ax2.tick_params(axis="x", rotation=20)

ax3 = fig.add_subplot(gs[1, 2])
bins = [0, 2, 5, 10, 20, 40]
df["tenure_bucket"] = pd.cut(df["YearsAtCompany"], bins=bins)
df.groupby("tenure_bucket")["Attrition_flag"].mean().plot(kind="bar", ax=ax3, color="#27ae60")
ax3.set_title("Attrition by Tenure Bucket")
ax3.tick_params(axis="x", rotation=20)

ax4 = fig.add_subplot(gs[2, 0])
df.groupby("MaritalStatus")["Attrition_flag"].mean().plot(kind="bar", ax=ax4, color="#9b59b6")
ax4.set_title("Attrition by Marital Status")

ax5 = fig.add_subplot(gs[2, 1])
income_bins = pd.qcut(df["MonthlyIncome"], 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
df.groupby(income_bins)["Attrition_flag"].mean().plot(kind="bar", ax=ax5, color="#f39c12")
ax5.set_title("Attrition by Income Quartile")
ax5.tick_params(axis="x", rotation=15)

ax6 = fig.add_subplot(gs[2, 2])
top_roles = df.groupby("JobRole")["Attrition_flag"].mean().sort_values(ascending=False).head(6)
top_roles.plot(kind="barh", ax=ax6, color="#c0392b")
ax6.set_title("Top 6 Job Roles by Attrition Rate")

fig.suptitle("HR Attrition KPI Dashboard", fontsize=18, fontweight="bold", y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(f"{OUT}/hr_kpi_dashboard.png", dpi=150)
plt.close()
print("Saved HR KPI dashboard.")
