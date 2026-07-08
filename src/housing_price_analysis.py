# =========================
# 0. IMPORT LIBRARIES
# =========================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import chi2_contingency

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

from sklearn.inspection import permutation_importance


# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv("train.csv", sep=";")

print("Dataset shape:", df.shape)
print(df.head())


# =========================
# 2. CREATE TARGET LABEL
# =========================
def price_category(price):
    if price < 160000:
        return "Low"
    elif price < 260000:
        return "Medium"
    else:
        return "High"

df["PriceCategory"] = df["SalePrice"].apply(price_category)

print("\nPrice Category Distribution:")
print(df["PriceCategory"].value_counts())


# =========================
# 3. FEATURE SELECTION
# =========================
numerical_features = [
    "GrLivArea",
    "TotalBsmtSF",
    "GarageArea",
    "GarageCars",
    "BedroomAbvGr",
    "FullBath",
    "OverallQual",
    "OverallCond",
    "YearBuilt"
]

categorical_features = [
    "HouseStyle",
    "BldgType",
    "Neighborhood",
    "MSZoning",
    "SaleType",
    "SaleCondition"
]


# =========================
# 4. PEARSON CORRELATION
# =========================
pearson_corr = (
    df[numerical_features + ["SalePrice"]]
    .corr()["SalePrice"]
    .drop("SalePrice")
    .sort_values(key=abs, ascending=False)
)

print("\nPearson Correlation with SalePrice:")
print(pearson_corr)

plt.figure(figsize=(8, 5))
sns.barplot(
    x=pearson_corr.values,
    y=pearson_corr.index
)
plt.title("Pearson Correlation with SalePrice")
plt.xlabel("Correlation Coefficient")
plt.ylabel("Numerical Features")
plt.axvline(0, color="gray", linestyle="--")
plt.tight_layout()
plt.show()


# =========================
# 6. PREPARE DATA
# =========================
X = df[numerical_features].copy()
y = df["PriceCategory"]

X = X.fillna(X.median())

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =========================
# 7. SCALE DATA FOR KNN
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_scaled_all = scaler.transform(X)


# =========================
# 8. MODEL 1: KNN
# =========================
knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_scaled, y_train)

knn_pred = knn_model.predict(X_test_scaled)
knn_prob = knn_model.predict_proba(X_test_scaled)

knn_accuracy = accuracy_score(y_test, knn_pred)
knn_precision = precision_score(y_test, knn_pred, average="weighted")
knn_recall = recall_score(y_test, knn_pred, average="weighted")
knn_f1 = f1_score(y_test, knn_pred, average="weighted")

print("\n======================")
print("KNN Result")
print("======================")
print("Accuracy:", round(knn_accuracy * 100, 2), "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, knn_pred))
print("\nClassification Report:")
print(classification_report(y_test, knn_pred))


# KNN Confusion Matrix
plt.figure(figsize=(6, 5))
sns.heatmap(
    confusion_matrix(y_test, knn_pred),
    annot=True,
    fmt="d",
    cmap="Blues"
)
plt.title("KNN Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()


# KNN ROC Curve
classes = ["Low", "Medium", "High"]
y_test_bin = label_binarize(y_test, classes=classes)

plt.figure(figsize=(7, 6))

for i, cls in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], knn_prob[:, i])
    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{cls} AUC={roc_auc:.3f}"
    )

plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.title("KNN ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# KNN Permutation Importance
knn_perm = permutation_importance(
    knn_model,
    X_test_scaled,
    y_test,
    n_repeats=10,
    random_state=42
)

knn_importance = pd.DataFrame({
    "Feature": numerical_features,
    "Importance": knn_perm.importances_mean
}).sort_values("Importance", ascending=False)

print("\nKNN Permutation Importance:")
print(knn_importance)

plt.figure(figsize=(8, 6))
sns.barplot(
    data=knn_importance,
    x="Importance",
    y="Feature"
)
plt.title("KNN Permutation Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()


# KNN Predicted Probability Distribution
knn_prob_df = pd.DataFrame(
    knn_prob,
    columns=[f"KNN_{c}" for c in knn_model.classes_]
)

plt.figure(figsize=(8, 5))

for col in knn_prob_df.columns:
    sns.kdeplot(knn_prob_df[col], label=col)

plt.title("KNN Predicted Probability Distribution")
plt.xlabel("Predicted Probability")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.show()


# =========================
# 9. MODEL 2: RANDOM FOREST
# =========================
rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)
rf_precision = precision_score(y_test, rf_pred, average="weighted")
rf_recall = recall_score(y_test, rf_pred, average="weighted")
rf_f1 = f1_score(y_test, rf_pred, average="weighted")

print("\n======================")
print("Random Forest Result")
print("======================")
print("Accuracy:", round(rf_accuracy * 100, 2), "%")
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))
print("\nClassification Report:")
print(classification_report(y_test, rf_pred))


# Random Forest Confusion Matrix
plt.figure(figsize=(6, 5))
sns.heatmap(
    confusion_matrix(y_test, rf_pred),
    annot=True,
    fmt="d",
    cmap="Greens"
)
plt.title("Random Forest Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()


# Random Forest ROC Curve
plt.figure(figsize=(7, 6))

for i, cls in enumerate(classes):
    fpr, tpr, _ = roc_curve(y_test_bin[:, i], rf_prob[:, i])
    roc_auc = auc(fpr, tpr)

    plt.plot(
        fpr,
        tpr,
        label=f"{cls} AUC={roc_auc:.3f}"
    )

plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
plt.title("Random Forest ROC Curve")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# Random Forest Feature Importance
rf_importance = pd.DataFrame({
    "Feature": numerical_features,
    "Importance": rf_model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nRandom Forest Feature Importance:")
print(rf_importance)

plt.figure(figsize=(8, 6))
sns.barplot(
    data=rf_importance,
    x="Importance",
    y="Feature"
)
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.tight_layout()
plt.show()


# Random Forest Predicted Probability Distribution
rf_prob_df = pd.DataFrame(
    rf_prob,
    columns=[f"RF_{c}" for c in rf_model.classes_]
)

plt.figure(figsize=(8, 5))

for col in rf_prob_df.columns:
    sns.kdeplot(rf_prob_df[col], label=col)

plt.title("Random Forest Predicted Probability Distribution")
plt.xlabel("Predicted Probability")
plt.ylabel("Density")
plt.legend()
plt.tight_layout()
plt.show()


# =========================
# 10. MODEL COMPARISON
# =========================
comparison = pd.DataFrame({
    "Model": ["KNN", "Random Forest"],
    "Accuracy": [knn_accuracy, rf_accuracy],
    "Precision": [knn_precision, rf_precision],
    "Recall": [knn_recall, rf_recall],
    "F1 Score": [knn_f1, rf_f1]
})

print("\nModel Comparison:")
print(comparison)

comparison.set_index("Model").plot(
    kind="bar",
    figsize=(8, 6)
)

plt.title("Model Comparison: KNN vs Random Forest")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# =========================
# 11. SELECT BEST MODEL
# =========================
if knn_accuracy >= rf_accuracy:
    best_model_name = "KNN"
    best_accuracy = knn_accuracy
    df["PredictedCategory"] = knn_model.predict(X_scaled_all)
else:
    best_model_name = "Random Forest"
    best_accuracy = rf_accuracy
    df["PredictedCategory"] = rf_model.predict(X)

df["CorrectPrediction"] = (
    df["PriceCategory"] == df["PredictedCategory"]
)

print("\n======================")
print("Best Model")
print("======================")
print("Best Model:", best_model_name)
print("Best Accuracy:", round(best_accuracy * 100, 2), "%")


# =========================
# 12. EXPORT RESULTS
# =========================
df.to_csv("output/housing_classification_result.csv", index=False)
comparison.to_csv("output/classification_model_comparison.csv", index=False)
rf_importance.to_csv("output/random_forest_feature_importance.csv", index=False)
knn_importance.to_csv("output/knn_permutation_importance.csv", index=False)

print("\nExported files:")
print("housing_classification_result.csv")
print("classification_model_comparison.csv")
print("random_forest_feature_importance.csv")
print("knn_permutation_importance.csv")