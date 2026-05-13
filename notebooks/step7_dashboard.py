# Databricks notebook source
# MAGIC %md
# MAGIC # 🛒 Online Retail II — Big Data Dashboard
# MAGIC **Pipeline:** Docker · Kafka · Spark Streaming · Delta Lake · MLflow
# MAGIC
# MAGIC Bu notebook, pipeline sonunda üretilen **Silver** ve **Gold** Delta tablolarını kullanarak
# MAGIC 7 farklı görselleştirme üretir.

# COMMAND ----------

# MAGIC %md
# MAGIC ## ⚙️ Konfigürasyon
# MAGIC Aşağıdaki yolları kendi Databricks ortamınıza göre güncelleyin.

# COMMAND ----------

# Delta Lake tablo yolları (DBFS veya Unity Catalog)
# Docker ortamında: /delta/silver, /delta/gold
# Databricks ortamında aşağıdaki yolları kendi DBFS path'lerinize göre güncelleyin
SILVER_PATH = "/delta/silver"
GOLD_PATH = "/delta/gold"

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📦 Kütüphaneler & Veri Yükleme

# COMMAND ----------

from pyspark.sql.functions import col, to_timestamp
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             confusion_matrix, roc_auc_score, roc_curve, auc)
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import pandas as pd
import numpy as np

# COMMAND ----------

# Silver tablosunu oku
silver_df = spark.read.format("parquet").load(SILVER_PATH)
silver_df = silver_df.withColumn("InvoiceDate", to_timestamp(col("timestamp"), "yyyy-MM-dd HH:mm:ss"))
pdf = silver_df.toPandas()

# Gold tablosunu oku
gold_df = spark.read.format("parquet").load(GOLD_PATH).toPandas().dropna()

print(f"Silver satır sayısı: {len(pdf):,}")
print(f"Gold satır sayısı:   {len(gold_df):,}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🔬 KMeans Segmentasyon & ML Model Eğitimi

# COMMAND ----------

feature_cols = ["recency_days", "frequency", "monetary", "avg_basket_size", "unique_products", "total_quantity"]

X = gold_df[feature_cols]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# KMeans segmentasyon (4 segment)
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
gold_df["segment"] = kmeans.fit_predict(X_scaled)

segment_names = {0: "Lost_Customer", 1: "Champion", 2: "Wholesale", 3: "Loyal_Customer"}
gold_df["segment_name"] = gold_df["segment"].map(segment_names)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, gold_df["segment"], test_size=0.2, random_state=42
)

# 5 ML Modeli
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
    "DecisionTree": DecisionTreeClassifier(max_depth=10, random_state=42),
    "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
    "GradientBoosting": GradientBoostingClassifier(n_estimators=100, random_state=42),
    "LinearSVC": LinearSVC(max_iter=1000, random_state=42)
}

classes = sorted(gold_df["segment"].unique())

results = {}
fitted_models = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="weighted")
    prec = precision_score(y_test, y_pred, average="weighted")
    rec  = recall_score(y_test, y_pred, average="weighted")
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
    results[name] = {"accuracy": round(acc, 4), "f1_score": round(f1, 4),
                     "precision": round(prec, 4), "recall": round(rec, 4), "auc_roc": round(roc_auc, 4)}
    fitted_models[name] = (model, y_pred, y_score_aligned, test_classes)
    print(f"{name}: accuracy={acc:.4f}, f1={f1:.4f}, auc_roc={roc_auc:.4f}")

results_df = pd.DataFrame(results).T
print("\n=== MODEL SONUÇLARI ===")
print(results_df.to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📊 Grafik 1 — Model Performance Comparison
# MAGIC 5 ML modelinin Accuracy, F1, Precision ve Recall karşılaştırması.

# COMMAND ----------

fig, ax = plt.subplots(figsize=(14, 6))
x = np.arange(len(results_df))
width = 0.2

colors = ["#4A90D9", "#F5A623", "#7ED321", "#D0021B"]
metrics = ["accuracy", "f1_score", "precision", "recall"]
labels = ["Accuracy", "F1 Score", "Precision", "Recall"]

for i, (metric, label, color) in enumerate(zip(metrics, labels, colors)):
    offset = (i - 1.5) * width
    ax.bar(x + offset, results_df[metric], width, label=label, color=color, edgecolor="white", linewidth=0.5)

ax.set_xlabel("Models", fontsize=12, fontweight="bold")
ax.set_ylabel("Score", fontsize=12, fontweight="bold")
ax.set_title("Model Performance Comparison", fontsize=14, fontweight="bold", pad=15)
ax.set_xticks(x)
ax.set_xticklabels(results_df.index, rotation=15, fontsize=10)
ax.legend(loc="lower right", fontsize=10)
ax.set_ylim(0.95, 1.01)
ax.grid(axis="y", alpha=0.3)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🌟 Grafik 2 — Feature Importance (Random Forest)
# MAGIC Hangi müşteri özellikleri segmentasyonda en etkili?

# COMMAND ----------

rf_model = fitted_models["RandomForest"][0]
importance_df = pd.DataFrame({
    "feature": feature_cols,
    "importance": rf_model.feature_importances_
}).sort_values("importance", ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(importance_df["feature"], importance_df["importance"], color="#9B59B6", edgecolor="white", linewidth=0.5)

for bar, val in zip(bars, importance_df["importance"]):
    ax.text(val + 0.005, bar.get_y() + bar.get_height()/2, f"{val:.3f}", va="center", fontsize=10)

ax.set_title("Feature Importance (Random Forest)", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Importance", fontsize=12)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🎯 Grafik 3 — Customer Segment Distribution
# MAGIC KMeans (k=4) ile oluşturulan müşteri segmentlerinin dağılımı.

# COMMAND ----------

fig, ax = plt.subplots(figsize=(8, 8))
seg_counts = gold_df["segment_name"].value_counts()

colors = ["#FF6B6B", "#4ECDC4", "#45B7D1", "#96CEB4"]
explode = [0.03] * len(seg_counts)

wedges, texts, autotexts = ax.pie(
    seg_counts.values,
    labels=seg_counts.index,
    autopct="%1.1f%%",
    colors=colors,
    explode=explode,
    shadow=True,
    startangle=90,
    textprops={"fontsize": 11}
)

for autotext in autotexts:
    autotext.set_fontweight("bold")

ax.set_title("Customer Segment Distribution", fontsize=14, fontweight="bold", pad=20)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🌍 Grafik 4 — Top 10 Countries by Transactions

# COMMAND ----------

fig, ax = plt.subplots(figsize=(12, 6))
country_counts = pdf["country"].value_counts().head(10)

bars = ax.bar(country_counts.index, country_counts.values, color="#4A90D9", edgecolor="white", linewidth=0.5)

for bar, val in zip(bars, country_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + val*0.01, f"{val:,}", ha="center", va="bottom", fontsize=9)

ax.set_title("Top 10 Countries by Transactions", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Country", fontsize=12)
ax.set_ylabel("Transaction Count", fontsize=12)
ax.tick_params(axis="x", rotation=45)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## ⏰ Grafik 5 — Hourly Transaction Trend

# COMMAND ----------

fig, ax = plt.subplots(figsize=(12, 6))
pdf["hour"] = pdf["InvoiceDate"].dt.hour
hourly = pdf.groupby("hour").size()

ax.plot(hourly.index, hourly.values, marker="o", color="#F5A623", linewidth=2.5, markersize=8, markerfacecolor="white", markeredgecolor="#F5A623", markeredgewidth=2)
ax.fill_between(hourly.index, hourly.values, alpha=0.15, color="#F5A623")

ax.set_title("Hourly Transaction Trend", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Hour of Day", fontsize=12)
ax.set_ylabel("Transaction Count", fontsize=12)
ax.set_xticks(range(0, 24))
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📅 Grafik 6 — Monthly Transaction Trend

# COMMAND ----------

fig, ax = plt.subplots(figsize=(12, 6))
pdf["month"] = pdf["InvoiceDate"].dt.month
monthly = pdf.groupby("month").size()

month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
month_labels = [month_names[m-1] for m in monthly.index]

bars = ax.bar(monthly.index, monthly.values, color="#7ED321", edgecolor="white", linewidth=0.5)

for bar, val in zip(bars, monthly.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + val*0.01, f"{val:,}", ha="center", va="bottom", fontsize=9)

ax.set_title("Monthly Transaction Trend", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Month", fontsize=12)
ax.set_ylabel("Transaction Count", fontsize=12)
ax.set_xticks(monthly.index)
ax.set_xticklabels(month_labels)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(axis="y", alpha=0.3)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 🔷 Grafik 7 — Confusion Matrix (Logistic Regression)
# MAGIC En iyi performans gösteren modelin confusion matrix'i.

# COMMAND ----------

fig, ax = plt.subplots(figsize=(8, 7))
best_pred = fitted_models["LogisticRegression"][1]
cm = confusion_matrix(y_test, best_pred)  # noqa: E501 — tuple index 1 = y_pred

im = ax.imshow(cm, cmap="Blues", aspect="auto")
ax.set_title("Confusion Matrix — Logistic Regression", fontsize=14, fontweight="bold", pad=15)
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("Actual Label", fontsize=12)

# Hücre değerlerini yaz
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        color = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=14, fontweight="bold")

plt.colorbar(im, ax=ax, shrink=0.8)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📈 Grafik 8 — ROC Curve (Micro-Average)
# MAGIC predict_proba destekleyen modellerin ROC eğrisi karşılaştırması.

# COMMAND ----------

y_test_bin = label_binarize(y_test, classes=classes)

fig, ax = plt.subplots(figsize=(10, 7))

roc_colors = ["#4A90D9", "#F5A623", "#7ED321", "#9B59B6"]
color_idx = 0

for name, (model, _, y_score_aligned, test_cls) in fitted_models.items():
    if not hasattr(model, "predict_proba"):
        continue
    y_test_bin = label_binarize(y_test, classes=test_cls)
    fpr_all, tpr_all, _ = roc_curve(y_test_bin.ravel(), y_score_aligned.ravel())
    roc_auc_val = auc(fpr_all, tpr_all)
    ax.plot(fpr_all, tpr_all, linewidth=2.5, color=roc_colors[color_idx],
            label=f"{name}  (AUC = {roc_auc_val:.4f})")
    color_idx += 1

ax.plot([0, 1], [0, 1], "k--", linewidth=1.5, label="Random Classifier (AUC = 0.50)")
ax.set_xlabel("False Positive Rate", fontsize=12, fontweight="bold")
ax.set_ylabel("True Positive Rate", fontsize=12, fontweight="bold")
ax.set_title("ROC Curve — Micro-Average (Tüm Sınıflar)", fontsize=14, fontweight="bold", pad=15)
ax.legend(loc="lower right", fontsize=10)
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# COMMAND ----------

# MAGIC %md
# MAGIC ## 📋 Özet İstatistikler

# COMMAND ----------

print("=" * 60)
print("        ONLINE RETAIL II — PIPELINE ÖZET")
print("=" * 60)
print(f"  Toplam İşlem Sayısı    : {len(pdf):>10,}")
print(f"  Benzersiz Müşteri      : {pdf['customer_id'].nunique():>10,}")
print(f"  Benzersiz Ürün         : {pdf['stock_code'].nunique():>10,}")
print(f"  Ülke Sayısı            : {pdf['country'].nunique():>10,}")
print(f"  Müşteri Segmenti       : {gold_df['segment'].nunique():>10}")
print("-" * 60)
print("  ML Model Sonuçları:")
print("-" * 60)
for name, metrics in results.items():
    print(f"    {name:25s} | Acc: {metrics['accuracy']:.4f} | F1: {metrics['f1_score']:.4f} | AUC: {metrics['auc_roc']:.4f}")
print("=" * 60)

# COMMAND ----------

# MAGIC %md
# MAGIC ## ✅ Segment Detayları

# COMMAND ----------

segment_summary = gold_df.groupby("segment_name").agg(
    count=("customer_id", "count"),
    avg_recency=("recency_days", "mean"),
    avg_frequency=("frequency", "mean"),
    avg_monetary=("monetary", "mean")
).round(2)

print(segment_summary.to_string())
