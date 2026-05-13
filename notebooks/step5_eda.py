from pyspark.sql import SparkSession
from pyspark.sql.functions import col, count, sum, avg, month, hour, to_timestamp
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')
import pandas as pd

spark = SparkSession.builder \
    .appName("EDA") \
    .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# ── Eksik Değer Analizi (Ham Excel verisi üzerinde) ───────────────────────
# Bronze'a yazılmadan önce producer nullları temizlediği için
# gerçek eksik değerleri görmek için ham kaynağa bakıyoruz.
print("=== EKSİK DEĞER ANALİZİ (HAM VERİ) ===")
raw_df = pd.read_excel("/data/online_retail_II.xlsx", sheet_name=None)
raw_df = pd.concat(raw_df.values(), ignore_index=True)

total_rows = len(raw_df)
null_counts = raw_df.isnull().sum()
null_pct    = (null_counts / total_rows * 100).round(2)

for col_name in raw_df.columns:
    print(f"  {col_name:20s}: {null_counts[col_name]:>6} null  ({null_pct[col_name]:.2f}%)")

fig_null, ax_null = plt.subplots(figsize=(10, 5))
cols_sorted = null_pct.sort_values(ascending=False).index.tolist()
vals_sorted = [null_pct[c] for c in cols_sorted]
bars = ax_null.bar(
    cols_sorted, vals_sorted,
    color=["#D0021B" if v > 0 else "#7ED321" for v in vals_sorted],
    edgecolor="white"
)
for bar, val in zip(bars, vals_sorted):
    ax_null.text(bar.get_x() + bar.get_width()/2, val + 0.2,
                 f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
ax_null.set_title("Eksik Değer Analizi — Ham Veri (% Null)", fontsize=14, fontweight="bold")
ax_null.set_xlabel("Sütun")
ax_null.set_ylabel("Null Oranı (%)")
ax_null.tick_params(axis="x", rotation=30)
ax_null.spines["top"].set_visible(False)
ax_null.spines["right"].set_visible(False)
plt.tight_layout()
plt.savefig("/notebooks/null_analysis.png", dpi=150, bbox_inches="tight")
print("Eksik değer grafiği kaydedildi: /notebooks/null_analysis.png")
plt.close()

# ── Silver'dan oku (temizlenmiş veri) ─────────────────────────────────────
df = spark.read.format("delta").load("/delta/silver")
df = df.withColumn("InvoiceDate", to_timestamp(col("timestamp"), "yyyy-MM-dd HH:mm:ss"))

print("\n=== TEMEL İSTATİSTİKLER (SILVER) ===")
print(f"Toplam işlem: {df.count()}")
print(f"Benzersiz müşteri: {df.select('customer_id').distinct().count()}")
print(f"Benzersiz ürün: {df.select('stock_code').distinct().count()}")
print(f"Benzersiz ülke: {df.select('country').distinct().count()}")

# Pandas'a çevir
pdf = df.toPandas()

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Online Retail II - EDA Dashboard', fontsize=16)

# 1. Ülke dağılımı
country_counts = pdf['country'].value_counts().head(10)
axes[0,0].bar(country_counts.index, country_counts.values, color='steelblue')
axes[0,0].set_title('Top 10 Countries')
axes[0,0].set_xlabel('Country')
axes[0,0].set_ylabel('Transaction Count')
axes[0,0].tick_params(axis='x', rotation=45)

# 2. Saatlik dağılım
pdf['hour'] = pdf['InvoiceDate'].dt.hour
hourly = pdf.groupby('hour').size()
axes[0,1].plot(hourly.index, hourly.values, marker='o', color='orange')
axes[0,1].set_title('Hourly Transaction Distribution')
axes[0,1].set_xlabel('Hour')
axes[0,1].set_ylabel('Transaction Count')

# 3. Aylık dağılım
pdf['month'] = pdf['InvoiceDate'].dt.month
monthly = pdf.groupby('month').size()
axes[0,2].bar(monthly.index, monthly.values, color='green')
axes[0,2].set_title('Monthly Transaction Distribution')
axes[0,2].set_xlabel('Month')
axes[0,2].set_ylabel('Transaction Count')

# 4. Quantity dağılımı
axes[1,0].hist(pdf['quantity'].clip(0, 100), bins=50, color='purple')
axes[1,0].set_title('Quantity Distribution (0-100)')
axes[1,0].set_xlabel('Quantity')
axes[1,0].set_ylabel('Frequency')

# 5. Price dağılımı
axes[1,1].hist(pdf['price'].clip(0, 50), bins=50, color='red')
axes[1,1].set_title('Price Distribution (0-50)')
axes[1,1].set_xlabel('Price')
axes[1,1].set_ylabel('Frequency')

# 6. Revenue per country (top 5)
pdf['revenue'] = pdf['quantity'] * pdf['price']
country_revenue = pdf.groupby('country')['revenue'].sum().sort_values(ascending=False).head(5)
axes[1,2].pie(country_revenue.values, labels=country_revenue.index, autopct='%1.1f%%')
axes[1,2].set_title('Revenue by Country (Top 5)')

plt.tight_layout()
plt.savefig('/notebooks/eda_dashboard.png', dpi=150, bbox_inches='tight')
print("EDA grafikleri kaydedildi: /notebooks/eda_dashboard.png")
