FROM python:3.11-slim

WORKDIR /app

RUN pip install kafka-python pandas openpyxl

COPY kafka_producer.py .

CMD ["python", "kafka_producer.py"]