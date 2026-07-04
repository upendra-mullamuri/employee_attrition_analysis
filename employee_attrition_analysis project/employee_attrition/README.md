# Employee Attrition Analysis

Predicting and understanding employee turnover — which factors (age, salary,
department, overtime, satisfaction) drive resignation — with an HR-facing
KPI dashboard.

## Dataset

`data/hr_attrition.csv` — 1,470 employees, 23 features (demographics, role,
compensation, tenure, satisfaction/engagement scores), ~14% attrition rate.

> **Note on data source:** built in a sandboxed environment without live
> internet access, so `data/generate_data.py` synthesizes a dataset that
> mirrors the schema and statistical patterns of the real
> [IBM HR Analytics Employee Attrition dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
> (same columns, realistic attrition drivers baked in: low job
> satisfaction, overtime, long commute, frequent travel, low income,
> short tenure). To use the real dataset, download it from Kaggle and save
> as `data/hr_attrition.csv` with matching column names — the pipeline runs
> unchanged.

## Approach

1. **EDA** (`outputs/eda_overview.png`) — attrition rate by department,
   overtime status, income, and work-life balance.
2. **Preprocessing** — scaling + one-hot encoding via sklearn `Pipeline`.
3. **Models** — Logistic Regression, Random Forest, Gradient Boosting.
4. **Evaluation** — Accuracy, Recall, ROC-AUC, confusion matrix, ROC curves.
5. **Interpretability** — permutation feature importance.
6. **HR KPI Dashboard** (`outputs/hr_kpi_dashboard.png`) — headcount,
   overall attrition rate, average income/tenure KPIs, plus attrition
   breakdowns by satisfaction, travel, tenure bucket, marital status,
   income quartile, and job role — built to hand directly to an HR team.

## Results

| Model | Accuracy | Recall | ROC-AUC |
|---|---|---|---|
| Logistic Regression | 0.687 | **0.595** | **0.719** |
| Random Forest | 0.779 | 0.381 | 0.702 |
| Gradient Boosting | **0.833** | 0.119 | 0.683 |

As with churn prediction, **recall on the minority (attrited) class matters
more than raw accuracy** — an HR team wants to catch at-risk employees
before they resign, not just be right most of the time on a dataset that's
86% "stayed." Logistic Regression is the best pick here despite the lowest
raw accuracy, because it catches roughly 60% of employees who actually left,
versus just 12% for Gradient Boosting.

## Key HR insights (from EDA + KPI dashboard)

- **Overtime is one of the strongest attrition signals** — employees
  working overtime attrite at a much higher rate than those who don't.
- **Low job satisfaction and poor work-life balance** correlate strongly
  with leaving — these are actionable, measurable levers for HR.
- **Frequent business travel** increases attrition risk noticeably versus
  rare/no travel.
- **Lower income quartiles attrite more** — but the effect is smaller than
  satisfaction/overtime, suggesting pay alone isn't the main lever.
- **New hires (short tenure) are the highest-risk group** — a strong
  onboarding and early-tenure retention program would target the biggest
  at-risk population.

## Files

```
employee_attrition/
├── data/
│   ├── generate_data.py       # synthetic dataset generator
│   └── hr_attrition.csv       # generated dataset
├── attrition_analysis.py      # full EDA + modeling + dashboard pipeline
├── outputs/
│   ├── eda_overview.png
│   ├── roc_curves.png
│   ├── confusion_matrix_best_model.png
│   ├── feature_importance.png
│   ├── hr_kpi_dashboard.png
│   └── model_comparison.csv
└── README.md
```

## Run it yourself

```bash
pip install pandas numpy scikit-learn matplotlib seaborn
python data/generate_data.py
python attrition_analysis.py
```

## Tech stack
Python, pandas, scikit-learn, matplotlib, seaborn
