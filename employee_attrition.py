import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
import xgboost as xgb
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.utils import resample
df = pd.read_csv("Employee_Performance_Retention.csv")
df = df.drop(columns=["Employee_ID"])
df = pd.get_dummies(df, drop_first=True)
X = df.drop("Attrition_Yes", axis=1)
y = df["Attrition_Yes"]
df_comb = pd.concat([X, y], axis=1)
df_major = df_comb[df_comb.Attrition_Yes==0]
df_minor = df_comb[df_comb.Attrition_Yes==1]
df_minor_upsampled = resample(df_minor, replace=True, n_samples=len(df_major), random_state=42)
df_bal = pd.concat([df_major, df_minor_upsampled])
X = df_bal.drop("Attrition_Yes", axis=1)
y = df_bal["Attrition_Yes"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
rf = RandomForestClassifier(random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)
svm = SVC(probability=True, random_state=42)
svm.fit(X_train_scaled, y_train)
y_pred_svm = svm.predict(X_test_scaled)
xgb_model = xgb.XGBClassifier(eval_metric="logloss", random_state=42)
xgb_model.fit(X_train_scaled, y_train)
y_pred_xgb = xgb_model.predict(X_test_scaled)
def report_and_plot(y_test, y_pred, model_name):
    print(f"\n=== {model_name} ===")
    print(classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()
    plt.savefig(f"{model_name}_conf_matrix.png")
    plt.close()
report_and_plot(y_test, y_pred_rf, "RandomForest")
report_and_plot(y_test, y_pred_svm, "SVM")
report_and_plot(y_test, y_pred_xgb, "XGBoost")
importances_rf = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
importances_rf.plot(kind="barh", figsize=(8,5))
plt.title("Random Forest Feature Importance")
plt.tight_layout()
plt.savefig("RandomForest_FeatureImportance.png")
plt.close()
xgb.plot_importance(xgb_model)
plt.title("XGBoost Feature Importance")
plt.tight_layout()
plt.savefig("XGBoost_FeatureImportance.png")
plt.close()
df_bal.to_csv("cleaned_employee_data.csv", index=False)
print("\n✅ All done! Saved cleaned dataset and plots.")
