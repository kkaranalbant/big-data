Write-Host "Adım 3 - Silver & Gold Katmanları çalıştırılıyor..."
docker exec spark /opt/spark/bin/spark-submit --packages io.delta:delta-spark_2.12:3.2.0 /notebooks/silver_gold.py

Write-Host "Adım 4 - Kütüphaneler yükleniyor (matplotlib, pandas)..."
docker exec spark pip install matplotlib pandas

Write-Host "Adım 4 - EDA çalıştırılıyor..."
docker exec spark /opt/spark/bin/spark-submit --packages io.delta:delta-spark_2.12:3.2.0 /notebooks/eda.py

Write-Host "Adım 5 - Kütüphaneler yükleniyor (scikit-learn, mlflow)..."
docker exec spark pip install scikit-learn mlflow

Write-Host "Adım 5 - ML Modelleri çalıştırılıyor..."
docker exec spark /opt/spark/bin/spark-submit --packages io.delta:delta-spark_2.12:3.2.0 /notebooks/ml_models.py

Write-Host "Adım 6 - Dashboard oluşturuluyor..."
docker exec spark /opt/spark/bin/spark-submit --packages io.delta:delta-spark_2.12:3.2.0 /notebooks/dashboard.py

Write-Host "Pipeline başarıyla tamamlandı! Dashboard'u notebooks/dashboard.html dosyasından açabilirsiniz."
