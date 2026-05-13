from pyspark.sql import SparkSession
from pyspark.sql.functions import col
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve, auc)
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

spark = SparkSession.builder \
    .appName("MLModels") \
    .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# Gold'dan oku
gold_df = spark.read.format("delta").load("/delta/gold").toPandas()
gold_df = gold_df.dropna()

feature_cols = ["recency_days", "frequency", "monetary",
                "avg_basket_size", "unique_products", "total_quantity"]

X = gold_df[feature_cols]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# KMeans segmentasyon (etiket üretimi)
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
gold_df["segment"] = kmeans.fit_predict(X_scaled)
classes = sorted(gold_df["segment"].unique())

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, gold_df["segment"], test_size=0.2, random_state=42
)

# MLflow
mlflow.set_tracking_uri("http://mlflow:5000")
mlflow.set_experiment("retail_segmentation")

models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "DecisionTree": DecisionTreeClassifier(max_depth=10, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "LinearSVC": LinearSVC(max_iter=1000, random_state=42)
}

results = {}
fitted_models = {}

for name, model in models.items():
    with mlflow.start_run(run_name=name):
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc       = accuracy_score(y_test, y_pred)
        f1        = f1_score(y_test, y_pred, average="weighted")
        precision = precision_score(y_test, y_pred, average="weighted")
        recall    = recall_score(y_test, y_pred, average="weighted")

        # AUC-ROC hesabı
        # LinearSVC'nin decision_function çıktısı probability değil;
        # softmax ile [0,1] aralığına çekip probability'e dönüştürüyoruz.
        # Ardından y_test'te olmayan sınıf sütunlarını çıkarıp yeniden normalize ediyoruz.
        if hasattr(model, "predict_proba"):
            raw_scores = model.predict_proba(X_test)
        else:
            df = model.decision_function(X_test)
            exp = np.exp(df - df.max(axis=1, keepdims=True))
            raw_scores = exp / exp.sum(axis=1, keepdims=True)
        model_classes   = list(model.classes_)
        test_classes    = sorted(y_test.unique())
        col_idx         = [model_classes.index(c) for c in test_classes]
        y_score_aligned = raw_scores[:, col_idx]
        y_score_aligned = y_score_aligned / y_score_aligned.sum(axis=1, keepdims=True)
        roc_auc = roc_auc_score(y_test, y_score_aligned, multi_class="ovr", average="weighted")

        mlflow.log_param("model", name)
        mlflow.log_metric("accuracy",  acc)
        mlflow.log_metric("f1_score",  f1)
        mlflow.log_metric("precision", precision)
        mlflow.log_metric("recall",    recall)
        mlflow.log_metric("auc_roc",   roc_auc)
        mlflow.sklearn.log_model(model, name)

        results[name] = {
            "accuracy":  round(acc, 4),
            "f1_score":  round(f1, 4),
            "precision": round(precision, 4),
            "recall":    round(recall, 4),
            "auc_roc":   round(roc_auc, 4),
        }
        fitted_models[name] = (model, y_pred, y_score_aligned, test_classes, raw_scores)
        print(f"{name}: accuracy={acc:.4f}, f1={f1:.4f}, auc_roc={roc_auc:.4f}")

# ── Model karşılaştırma grafiği ────────────────────────────────────────────
results_df = pd.DataFrame(results).T
fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(results_df))
width = 0.15

metrics = ["accuracy", "f1_score", "precision", "recall", "auc_roc"]
colors  = ["steelblue", "orange", "green", "red", "purple"]
labels  = ["Accuracy", "F1 Score", "Precision", "Recall", "AUC-ROC"]

for i, (metric, color, label) in enumerate(zip(metrics, colors, labels)):
    offset = (i - 2) * width
    ax.bar(x + offset, results_df[metric], width, label=label, color=color)

ax.set_xlabel("Models")
ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison (5 Metrics)")
ax.set_xticks(x)
ax.set_xticklabels(results_df.index, rotation=15)
ax.legend()
ax.set_ylim(0, 1.1)

plt.tight_layout()
plt.savefig("/notebooks/model_comparison.png", dpi=150)
print("Model karşılaştırma grafiği kaydedildi!")
plt.close()

# ── Feature Importance (Random Forest) ────────────────────────────────────
rf_model = models["RandomForest"]
importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": rf_model.feature_importances_
}).sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(importance_df["feature"], importance_df["importance"], color="purple")
ax.set_title("Feature Importance (Random Forest)")
ax.set_xlabel("Importance")
plt.tight_layout()
plt.savefig("/notebooks/feature_importance.png", dpi=150)
print("Feature importance grafiği kaydedildi!")
plt.close()

# ── ROC Curve — predict_proba destekleyen modeller ────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))

for name, (model, _, y_score_aligned, test_cls, _raw) in fitted_models.items():
    if not hasattr(model, "predict_proba"):
        continue
    y_test_bin  = label_binarize(y_test, classes=test_cls)
    fpr_all, tpr_all, _ = roc_curve(y_test_bin.ravel(), y_score_aligned.ravel())
    roc_auc_val = auc(fpr_all, tpr_all)
    ax.plot(fpr_all, tpr_all, linewidth=2,
            label=f"{name} (AUC={roc_auc_val:.4f})")

ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random (AUC=0.50)")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curve — Micro-Average (Tüm Sınıflar)", fontsize=14, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("/notebooks/roc_curve.png", dpi=150)
print("ROC curve grafiği kaydedildi: /notebooks/roc_curve.png")
plt.close()

print("\nTüm modeller tamamlandı!")
print(results_df.to_string())
