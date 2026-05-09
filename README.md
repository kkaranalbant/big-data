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

### 3. Docker Servislerini Başlat

```bash
docker compose up -d
```

İlk seferinde imajlar indirileceği için **5-10 dakika** sürebilir.

Servislerin çalıştığını kontrol et:

```bash
docker compose ps
```

Şu servislerin **Up** olması lazım:

```
kafka       ✅
zookeeper   ✅
spark       ✅
mlflow      ✅
producer    ✅
```

---

## Pipeline'ı Çalıştırma (Sırayla)

### Adım 1 — Kafka Producer (Otomatik Başlar)

Producer Docker ile otomatik başlar. Logları kontrol et:

```bash
docker compose logs producer
```

Şunu görmelisin:
```
INFO: Kafka'ya bağlandı!
INFO: 1000 mesaj gönderildi
INFO: 2000 mesaj gönderildi
...
```

### Adım 2 — Spark Streaming (Yeni Terminal)

```bash
docker exec spark /opt/spark/bin/spark-submit \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.0,io.delta:delta-spark_2.12:3.2.0 \
  /notebooks/spark_streaming.py
```

> ⚠️ Bu terminal **açık kalmalı** — streaming devam ediyor demektir.

### Adım 3 — Silver & Gold Katmanları (Yeni Terminal)

```bash
docker exec spark /opt/spark/bin/spark-submit \
  --packages io.delta:delta-spark_2.12:3.2.0 \
  /notebooks/silver_gold.py
```

Beklenen çıktı:
```
Bronze satır sayısı: 824364
Silver satır sayısı: 779423
Gold satır sayısı: 5878
Silver ve Gold katmanları hazır!
```

### Adım 4 — EDA

```bash
docker exec spark pip install matplotlib pandas
docker exec spark /opt/spark/bin/spark-submit \
  --packages io.delta:delta-spark_2.12:3.2.0 \
  /notebooks/eda.py
```

### Adım 5 — ML Modelleri + MLflow

```bash
docker exec spark pip install scikit-learn mlflow
docker exec spark /opt/spark/bin/spark-submit \
  --packages io.delta:delta-spark_2.12:3.2.0 \
  /notebooks/ml_models.py
```

### Adım 6 — Dashboard (Databricks)

Görselleştirme **Databricks** üzerinde yapılmaktadır.

1. `notebooks/databricks_dashboard.py` dosyasını Databricks workspace'inize import edin
2. Cluster'ınıza bağlayın
3. Delta Lake tablo yollarını (`SILVER_PATH`, `GOLD_PATH`) ortamınıza göre güncelleyin
4. Notebook'u çalıştırın

> 📊 Notebook 7 farklı görselleştirme içerir: Model Comparison, Feature Importance, Segment Distribution, Top 10 Countries, Hourly Trend, Monthly Trend ve Confusion Matrix.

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
│   ├── spark_streaming.py          # Adım 2: Kafka → Delta Bronze
│   ├── silver_gold.py              # Adım 3: Bronze → Silver → Gold
│   ├── eda.py                      # Adım 4: Keşifsel veri analizi
│   ├── ml_models.py                # Adım 5: 5 ML modeli + MLflow
│   └── databricks_dashboard.py     # Adım 6: Databricks görselleştirme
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
               [Databricks Dashboard - 7 Grafik]
```

---

## ML Modelleri ve Sonuçlar

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Logistic Regression | 99.83% | 99.83% |
| Decision Tree | 99.49% | 99.48% |
| Random Forest | 99.49% | 99.49% |
| Gradient Boosting | 99.49% | 99.49% |
| Linear SVC | 99.40% | 99.40% |

**En iyi model:** Logistic Regression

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
