# Online Retail II — Uçtan Uca Büyük Veri Pipeline

**Ders:** Büyük Veri Analizine Giriş  
**Veri Seti:** Online Retail II (UCI Repository) — ~1M işlem  
**Teknolojiler:** Docker · Kafka · Spark Streaming · Delta Lake · MLflow · Databricks

---

## Gereksinimler

- **Docker Desktop** (v24+) — [docker.com](https://www.docker.com/products/docker-desktop)
- **Python 3.8+**
- **macOS veya Linux** (Windows'ta WSL2 ile çalışır)
- **RAM:** minimum 8GB, önerilen 16GB
- **Disk:** minimum 5GB boş alan
- **Databricks** (görselleştirme notebook'u için)

---

## Kurulum

### 1. Repoyu Klonla

```bash
git clone https://github.com/kkaranalbant/big-data.git
cd big-data
```

### 2. Veri Setini İndir

UCI Repository'den veriyi indir:
👉 https://archive.ics.uci.edu/dataset/502/online+retail+ii

İndirilen `online_retail_II.xlsx` dosyasını `data/` klasörüne koy:

```bash
cp ~/Downloads/online_retail_II.xlsx data/
```

---

## Pipeline'ı Çalıştırma (Sırayla)

### Adım 1 — Docker servislerini başlat

```bash
docker compose up -d
```

İlk çalıştırmada imajlar indirileceği için 5-10 dakika sürebilir. Tüm servislerin ayağa kalktığını kontrol et:

```bash
docker compose ps
```

```
kafka       Up
zookeeper   Up
spark       Up
mlflow      Up
producer    Up
```

### Adım 2 — Kafka Producer (otomatik başlar)

Producer, `docker compose up` ile birlikte otomatik olarak Kafka'ya veri göndermeye başlar. Logları kontrol etmek için:

```bash
docker compose logs -f producer
```

```
INFO: Kafka'ya bağlandı!
INFO: 1000 mesaj gönderildi
INFO: 2000 mesaj gönderildi
...
```

### Adım 3 — Spark Structured Streaming (yeni terminal)

Kafka'dan gelen veriyi okuyup Delta Lake Bronze katmanına yazar. Bu terminal açık kaldığı sürece streaming devam eder.

```bash
docker exec spark /opt/spark/bin/spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0,io.delta:delta-spark_2.12:3.2.0 \
  /notebooks/step3_spark_streaming.py
```

### Adım 4 — Silver & Gold Katmanları / Feature Engineering (yeni terminal)

Bronze veriyi temizleyip Silver katmanına yazar, ardından RFM özelliklerini hesaplayarak Gold katmanını oluşturur.

```bash
docker exec spark /opt/spark/bin/spark-submit \
  --packages io.delta:delta-spark_2.12:3.2.0 \
  /notebooks/step4_silver_gold.py
```

```
Bronze satır sayısı: 824364
Silver satır sayısı: 779423
Gold satır sayısı: 5878
```

### Adım 5 — EDA — Keşifsel Veri Analizi

```bash
docker exec spark pip install matplotlib pandas openpyxl
docker exec spark /opt/spark/bin/spark-submit \
  --packages io.delta:delta-spark_2.12:3.2.0 \
  /notebooks/step5_eda.py
```

Üretilen görseller: `notebooks/null_analysis.png`, `notebooks/eda_dashboard.png`

### Adım 6 — ML Modelleri + MLflow

5 farklı model eğitilir, MLflow'a loglanır, karşılaştırma ve ROC grafikleri üretilir.

```bash
docker exec spark pip install scikit-learn mlflow
docker exec spark /opt/spark/bin/spark-submit \
  --packages io.delta:delta-spark_2.12:3.2.0 \
  /notebooks/step6_ml_models.py
```

Üretilen görseller: `notebooks/model_comparison.png`, `notebooks/feature_importance.png`, `notebooks/roc_curve.png`

### Adım 7 — Dashboard — Databricks

1. `notebooks/step7_dashboard.py` dosyasını Databricks workspace'e import et
2. Cluster'a bağla
3. `SILVER_PATH` ve `GOLD_PATH` değişkenlerini kendi ortamına göre güncelle
4. Notebook'u çalıştır

8 görselleştirme içerir: Model Comparison, Feature Importance, Segment Distribution, Top 10 Countries, Hourly Trend, Monthly Trend, Confusion Matrix, ROC Curve.

---

## Arayüzler

| Servis | URL |
|--------|-----|
| MLflow UI | http://localhost:5001 |
| Spark UI | http://localhost:8080 |

---

## Proje Yapısı

```
big-data/
├── docker-compose.yml              # Tüm servisler
├── README.md                       # Bu dosya
├── data/
│   └── online_retail_II.xlsx       # Ham veri (buraya koy)
├── producer/
│   ├── Dockerfile
│   └── kafka_producer.py           # Kafka'ya veri gönderir
├── notebooks/
│   ├── step3_spark_streaming.py    # Adım 3: Kafka → Delta Bronze
│   ├── step4_silver_gold.py        # Adım 4: Bronze → Silver → Gold (Feature Engineering)
│   ├── step5_eda.py                # Adım 5: Keşifsel veri analizi + eksik değer
│   ├── step6_ml_models.py          # Adım 6: 5 ML modeli + MLflow + AUC-ROC
│   └── step7_dashboard.py          # Adım 7: Databricks görselleştirme (8 grafik)
├── delta/                          # Delta Lake verileri (otomatik oluşur)
│   ├── bronze/
│   ├── silver/
│   └── gold/
└── mlflow/                         # MLflow deneyleri (otomatik oluşur)
```

---

## Mimari

```
online_retail_II.xlsx
        ↓
[Kafka Producer] → [Kafka Topic: retail-topic]
                              ↓
                   [Spark Structured Streaming]
                              ↓
                   [Delta Lake Bronze Layer]
                              ↓
                   [Silver Layer - Temizleme]
                              ↓
                   [Gold Layer - RFM Features]
                              ↓
              [KMeans Segmentasyon - 4 Segment]
                              ↓
         [5 ML Modeli - Sklearn + MLflow Tracking]
                              ↓
               [Databricks Dashboard - 8 Grafik]
```

---

## ML Modelleri ve Sonuçlar

| Model | Accuracy | F1 Score | AUC-ROC |
|-------|----------|----------|---------|
| Logistic Regression | 99.83% | 99.83% | ~1.000 |
| Decision Tree | 99.49% | 99.48% | ~1.000 |
| Random Forest | 99.49% | 99.49% | ~1.000 |
| Gradient Boosting | 99.49% | 99.49% | ~1.000 |
| Linear SVC | 99.40% | 99.40% | — |

**En iyi model:** Logistic Regression  
**Değerlendirme metrikleri:** Accuracy, F1, Precision, Recall, AUC-ROC  
**Üretilen görseller:** model_comparison.png, feature_importance.png, roc_curve.png

---

## Müşteri Segmentleri

| Segment | Açıklama | Müşteri Sayısı |
|---------|----------|----------------|
| Lost_Customer | Uzun süredir alışveriş yapmayan | 4,736 |
| Loyal_Customer | Düzenli, sadık müşteriler | 1,123 |
| Champion | En aktif, en yüksek harcama | 18 |
| Wholesale | Toptan alıcılar | 1 |

---

## Sık Karşılaşılan Sorunlar

**Port 5000 meşgul hatası:**
```bash
# docker-compose.yml'de mlflow portunu 5001 yap
ports:
  - "5001:5000"
```

**Spark imajı bulunamıyor:**
```bash
# docker-compose.yml'de şunu kullan:
image: apache/spark:3.5.0
```

**Producer Kafka'ya bağlanamıyor:**
```bash
# Kafka'nın tamamen başlamasını bekle (~30 saniye)
docker compose logs kafka
```

**Pip paketleri eksik:**
```bash
docker exec spark pip install matplotlib pandas scikit-learn mlflow
```

---

## Servisler Durdurma

```bash
docker compose down
```

Verileri de silmek için:
```bash
docker compose down -v
rm -rf delta/ mlflow/
```
