"""
Student Performance Prediction
Python | Scikit-learn | Pandas

Predicts student exam scores from attendance and study data using a
Random Forest regressor. Pipeline: data generation/loading -> cleaning ->
EDA -> feature engineering -> modeling -> evaluation.

To use a real dataset (e.g. Kaggle "Student Performance Factors"),
put the CSV next to this script as 'students.csv' with matching columns.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

SEED = 42
OUT = os.path.dirname(os.path.abspath(__file__))
PLOTS = os.path.join(OUT, "plots")
os.makedirs(PLOTS, exist_ok=True)


# ---------------------------------------------------------------- 1. DATA
def make_dataset(n=5000, seed=SEED):
    """Generate a realistic student dataset with noise, missing values and outliers."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "student_id": np.arange(1, n + 1),
        "gender": rng.choice(["Male", "Female"], n),
        "attendance_pct": rng.normal(82, 10, n).clip(40, 100),
        "hours_studied_per_week": rng.gamma(4, 4, n).clip(0, 45),
        "previous_score": rng.normal(68, 12, n).clip(30, 100),
        "sleep_hours": rng.normal(7, 1.2, n).clip(4, 10),
        "tutoring_sessions": rng.poisson(1.5, n),
        "assignments_completed_pct": rng.normal(80, 15, n).clip(10, 100),
        "extracurricular": rng.choice(["Yes", "No"], n, p=[0.4, 0.6]),
        "parental_education": rng.choice(["High School", "Bachelor", "Postgraduate"], n,
                                         p=[0.45, 0.4, 0.15]),
        "internet_access": rng.choice(["Yes", "No"], n, p=[0.85, 0.15]),
    })
    edu = df["parental_education"].map({"High School": 0, "Bachelor": 1.5, "Postgraduate": 3})
    score = (
        8
        + 0.28 * df["attendance_pct"]
        + 0.55 * df["hours_studied_per_week"] - 0.006 * df["hours_studied_per_week"] ** 2
        + 0.30 * df["previous_score"]
        - 1.2 * (df["sleep_hours"] - 7.5) ** 2
        + 1.1 * df["tutoring_sessions"]
        + 0.06 * df["assignments_completed_pct"]
        + edu
        + 1.5 * (df["internet_access"] == "Yes")
        - 6.0 * (df["attendance_pct"] < 70)                               # attendance threshold
        + 0.012 * df["hours_studied_per_week"] * (df["previous_score"] - 68)  # interaction
        + rng.normal(0, 2.0, n)
    )
    df["exam_score"] = score.clip(0, 100).round(1)

    # Inject real-world messiness
    for col in ["attendance_pct", "sleep_hours", "parental_education"]:
        df.loc[rng.choice(n, int(n * 0.03), replace=False), col] = np.nan
    df.loc[rng.choice(n, 15, replace=False), "hours_studied_per_week"] = rng.uniform(120, 200, 15)
    df["gender"] = df["gender"].where(rng.random(n) > 0.05, df["gender"].str.lower())
    df = pd.concat([df, df.sample(40, random_state=seed)], ignore_index=True)  # duplicates
    return df


path = os.path.join(OUT, "students.csv")
raw = pd.read_csv(path) if os.path.exists(path) else make_dataset()
raw.to_csv(os.path.join(OUT, "students_raw.csv"), index=False)
print(f"Raw records: {len(raw):,}")


# ------------------------------------------------------------ 2. CLEANING
df = raw.drop_duplicates().copy()
print(f"Removed {len(raw) - len(df)} duplicate rows")

df["gender"] = df["gender"].str.strip().str.title()                    # fix inconsistent labels
df = df[df["hours_studied_per_week"] <= 80]                             # drop impossible values
for col in ["attendance_pct", "sleep_hours"]:
    df[col] = df[col].fillna(df[col].median())                          # numeric -> median
df["parental_education"] = df["parental_education"].fillna(df["parental_education"].mode()[0])
print(f"Clean records: {len(df):,} | missing values left: {df.isna().sum().sum()}")


# ----------------------------------------------------------------- 3. EDA
num_cols = df.select_dtypes("number").columns.drop("student_id")
print("\nSummary statistics:\n", df[num_cols].describe().round(2))

plt.figure(figsize=(9, 7))
sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Matrix"); plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "correlation_heatmap.png")); plt.close()

plt.figure(figsize=(7, 4))
sns.histplot(df["exam_score"], bins=30, kde=True)
plt.title("Exam Score Distribution"); plt.tight_layout()
plt.savefig(os.path.join(PLOTS, "score_distribution.png")); plt.close()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ["attendance_pct", "hours_studied_per_week", "previous_score"]):
    sns.scatterplot(data=df, x=col, y="exam_score", alpha=0.3, ax=ax)
plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "key_relationships.png")); plt.close()


# ------------------------------------------------- 4. FEATURE ENGINEERING
df["study_efficiency"] = df["hours_studied_per_week"] * df["attendance_pct"] / 100
df["engagement_index"] = (df["attendance_pct"] + df["assignments_completed_pct"]) / 2
df["sleep_deviation"] = (df["sleep_hours"] - 7.5).abs()
df["has_tutoring"] = (df["tutoring_sessions"] > 0).astype(int)
df["parental_education"] = df["parental_education"].map(
    {"High School": 0, "Bachelor": 1, "Postgraduate": 2})                 # ordinal encoding
df = pd.get_dummies(df, columns=["gender", "extracurricular", "internet_access"],
                    drop_first=True, dtype=int)                           # one-hot encoding

X = df.drop(columns=["student_id", "exam_score"])
y = df["exam_score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)


# ------------------------------------------------------------ 5. MODELING
baseline = LinearRegression().fit(X_train, y_train)
base_r2 = r2_score(y_test, baseline.predict(X_test))

grid = GridSearchCV(
    RandomForestRegressor(random_state=SEED, n_jobs=-1),
    {"n_estimators": [200, 400], "max_depth": [None, 15], "min_samples_leaf": [1, 3]},
    cv=5, scoring="r2", n_jobs=-1,
).fit(X_train, y_train)
rf = grid.best_estimator_
pred = rf.predict(X_test)


# ---------------------------------------------------------- 6. EVALUATION
r2 = r2_score(y_test, pred)
mae = mean_absolute_error(y_test, pred)
rmse = np.sqrt(mean_squared_error(y_test, pred))
cv = cross_val_score(rf, X, y, cv=5, scoring="r2")
within5 = np.mean(np.abs(y_test - pred) <= 5) * 100

print("\n========== RESULTS ==========")
print(f"Best params:             {grid.best_params_}")
print(f"Linear baseline R²:      {base_r2:.3f}")
print(f"Random Forest R²:        {r2:.3f}  ({r2*100:.1f}% variance explained)")
print(f"5-fold CV R²:            {cv.mean():.3f} ± {cv.std():.3f}")
print(f"MAE:                     {mae:.2f} points")
print(f"RMSE:                    {rmse:.2f} points")
print(f"Predictions within ±5:   {within5:.1f}%")

imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values()
print("\nTop features:\n", imp.sort_values(ascending=False).head(5).round(3))
imp.plot.barh(figsize=(8, 6), title="Feature Importance")
plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "feature_importance.png")); plt.close()

plt.figure(figsize=(6, 6))
plt.scatter(y_test, pred, alpha=0.4)
plt.plot([y.min(), y.max()], [y.min(), y.max()], "r--")
plt.xlabel("Actual"); plt.ylabel("Predicted"); plt.title("Actual vs Predicted")
plt.tight_layout(); plt.savefig(os.path.join(PLOTS, "actual_vs_predicted.png")); plt.close()
