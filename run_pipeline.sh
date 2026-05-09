#!/bin/bash

echo "Adım 3 - Silver & Gold Katmanları çalıştırılıyor..."
docker exec spark /opt/spark/bin/spark-submit --packages io.delta:delta-spark_2.12:3.2.0 /notebooks/silver_gold.py

echo "Adım 4 - Kütüphaneler yükleniyor (matplotlib, pandas)..."
docker exec spark pip install matplotlib pandas

echo "Adım 4 - EDA çalıştırılıyor..."
docker exec spark /opt/spark/bin/spark-submit --packages io.delta:delta-spark_2.12:3.2.0 /notebooks/eda.py

echo "Adım 5 - Kütüphaneler yükleniyor (scikit-learn, mlflow)..."
docker exec spark pip install scikit-learn mlflow

echo "Adım 5 - ML Modelleri çalıştırılıyor..."
docker exec spark /opt/spark/bin/spark-submit --packages io.delta:delta-spark_2.12:3.2.0 /notebooks/ml_models.py

echo "Pipeline başarıyla tamamlandı!"
echo "Görselleştirme için notebooks/databricks_dashboard.py dosyasını Databricks ortamına import edin."
