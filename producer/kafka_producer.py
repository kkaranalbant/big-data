import os
import pandas as pd
import json
import time
import logging
from kafka import KafkaProducer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Saniyede gönderilecek mesaj sayısı (docker-compose SEND_RATE env ile ayarlanabilir)
SEND_RATE = int(os.environ.get("SEND_RATE", 100))
SLEEP_BETWEEN = 1.0 / SEND_RATE

def create_producer():
    while True:
        try:
            producer = KafkaProducer(
                bootstrap_servers='kafka:29092',
                value_serializer=lambda v: json.dumps(v).encode('utf-8')
            )
            logger.info("Kafka'ya bağlandı!")
            return producer
        except Exception as e:
            logger.info(f"Kafka bekleniyor... {e}")
            time.sleep(5)

def main():
    logger.info("Veri okunuyor...")
    df = pd.read_excel('/data/online_retail_II.xlsx', sheet_name=None)
    df_combined = pd.concat(df.values(), ignore_index=True)
    df_combined = df_combined.dropna(subset=['Customer ID'])
    df_combined['InvoiceDate'] = df_combined['InvoiceDate'].astype(str)
    df_combined['Customer ID'] = df_combined['Customer ID'].astype(str)
    
    logger.info(f"Toplam {len(df_combined)} satır yüklendi!")
    logger.info(f"Gönderim hızı: {SEND_RATE} mesaj/saniye")

    producer = create_producer()

    for idx, row in df_combined.iterrows():
        message = {
            "timestamp": row['InvoiceDate'],
            "customer_id": str(row['Customer ID']),
            "event_type": "purchase",
            "invoice_id": str(row['Invoice']),
            "stock_code": str(row['StockCode']),
            "quantity": float(row['Quantity']) if pd.notna(row['Quantity']) else 0,
            "price": float(row['Price']) if pd.notna(row['Price']) else 0,
            "country": str(row['Country'])
        }

        producer.send('retail-topic', value=message)
        time.sleep(SLEEP_BETWEEN)

        if idx % 1000 == 0:
            logger.info(f"{idx} mesaj gönderildi")

if __name__ == "__main__":
    main()