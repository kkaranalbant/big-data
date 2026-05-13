Write-Host "Adım 3 - Silver & Gold Katmanları (Feature Engineering) çalıştırılıyor..."
docker exec spark /opt/spark/bin/spark-submit --packages io.delta:delta-spark_2.12:3.2.0 /notebooks/step4_silver_gold.py

Write-Host "Adım 4 - Kütüphaneler yükleniyor (matplotlib, pandas, openpyxl)..."
docker exec spark pip install matplotlib pandas openpyxl

Write-Host "Adım 4 - EDA çalıştırılıyor..."
docker exec spark /opt/spark/bin/spark-submit --packages io.delta:delta-spark_2.12:3.2.0 /notebooks/step5_eda.py

Write-Host "Adım 5 - Kütüphaneler yükleniyor (scikit-learn, mlflow)..."
docker exec spark pip install scikit-learn mlflow

Write-Host "Adım 5 - ML Modelleri çalıştırılıyor..."
docker exec spark /opt/spark/bin/spark-submit --packages io.delta:delta-spark_2.12:3.2.0 /notebooks/step6_ml_models.py

Write-Host "Pipeline başarıyla tamamlandı!"
Write-Host "Görselleştirme için notebooks/step7_dashboard.py dosyasını Databricks ortamına import edin."
