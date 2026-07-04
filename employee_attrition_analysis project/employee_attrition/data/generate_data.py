"""
Generates a synthetic dataset mirroring the schema and statistical patterns
of the well-known IBM HR Analytics Employee Attrition dataset.

No internet access in this sandbox to pull the live Kaggle file, so this
generator reproduces realistic feature distributions with genuine attrition
drivers baked in (low job satisfaction, low income, long commute, overtime,
low tenure, poor work-life balance).

To use the real dataset instead: download from
https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
and save as data/hr_attrition.csv with matching column names.
"""

import numpy as np
import pandas as pd

np.random.seed(7)
N = 1470  # matches real IBM HR dataset size

age = np.random.randint(18, 61, N)
gender = np.random.choice(["Male", "Female"], N, p=[0.6, 0.4])
department = np.random.choice(
    ["Sales", "Research & Development", "Human Resources"], N, p=[0.31, 0.65, 0.04]
)
job_role = np.random.choice(
    ["Sales Executive", "Research Scientist", "Laboratory Technician",
     "Manufacturing Director", "Healthcare Representative", "Manager",
     "Sales Representative", "Research Director", "Human Resources"], N
)
education_field = np.random.choice(
    ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"], N,
    p=[0.41, 0.27, 0.11, 0.10, 0.06, 0.05]
)
marital_status = np.random.choice(["Single", "Married", "Divorced"], N, p=[0.32, 0.46, 0.22])
business_travel = np.random.choice(
    ["Travel_Rarely", "Travel_Frequently", "Non-Travel"], N, p=[0.71, 0.19, 0.10]
)

years_at_company = np.random.gamma(shape=1.8, scale=3.5, size=N).astype(int).clip(0, 40)
years_in_current_role = (years_at_company * np.random.uniform(0.2, 0.7, N)).astype(int)
total_working_years = (years_at_company + np.random.randint(0, 15, N)).clip(0, 40)

monthly_income = (
    2000 + total_working_years * 250 + np.random.normal(0, 1500, N)
).clip(1000, 20000).round(0)

distance_from_home = np.random.exponential(scale=8, size=N).astype(int).clip(1, 30)
overtime = np.random.choice(["Yes", "No"], N, p=[0.28, 0.72])
job_satisfaction = np.random.randint(1, 5, N)
env_satisfaction = np.random.randint(1, 5, N)
work_life_balance = np.random.randint(1, 5, N)
job_involvement = np.random.randint(1, 5, N)
performance_rating = np.random.choice([3, 4], N, p=[0.85, 0.15])
num_companies_worked = np.random.randint(0, 10, N)
training_times = np.random.randint(0, 7, N)
stock_option_level = np.random.choice([0, 1, 2, 3], N, p=[0.4, 0.38, 0.16, 0.06])
percent_salary_hike = np.random.randint(11, 26, N)

# ---- Bake in realistic attrition drivers via a logistic latent score ----
score = (
    -0.35 * job_satisfaction
    - 0.30 * work_life_balance
    - 0.25 * env_satisfaction
    + 0.9 * (overtime == "Yes")
    - 0.06 * years_at_company
    + 0.05 * distance_from_home
    - 0.00025 * monthly_income
    + 0.35 * (business_travel == "Travel_Frequently")
    + 0.25 * (marital_status == "Single")
    - 0.05 * age * 0.1
    + 1.05
)
prob_attr = 1 / (1 + np.exp(-score))
attrition = np.random.binomial(1, prob_attr)

df = pd.DataFrame({
    "EmployeeID": [f"EMP-{i:04d}" for i in range(N)],
    "Age": age,
    "Gender": gender,
    "Department": department,
    "JobRole": job_role,
    "EducationField": education_field,
    "MaritalStatus": marital_status,
    "BusinessTravel": business_travel,
    "DistanceFromHome": distance_from_home,
    "MonthlyIncome": monthly_income,
    "OverTime": overtime,
    "JobSatisfaction": job_satisfaction,
    "EnvironmentSatisfaction": env_satisfaction,
    "WorkLifeBalance": work_life_balance,
    "JobInvolvement": job_involvement,
    "PerformanceRating": performance_rating,
    "NumCompaniesWorked": num_companies_worked,
    "TrainingTimesLastYear": training_times,
    "StockOptionLevel": stock_option_level,
    "PercentSalaryHike": percent_salary_hike,
    "TotalWorkingYears": total_working_years,
    "YearsAtCompany": years_at_company,
    "YearsInCurrentRole": years_in_current_role,
    "Attrition": np.where(attrition == 1, "Yes", "No"),
})

df.to_csv("/home/claude/employee_attrition/data/hr_attrition.csv", index=False)
print(df.shape)
print(df["Attrition"].value_counts(normalize=True))
