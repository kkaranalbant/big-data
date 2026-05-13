from pyspark.sql import SparkSession
from pyspark.sql.functions import col, to_timestamp, countDistinct, sum, max, datediff, lit

spark = SparkSession.builder \
    .appName("SilverGold") \
    .config("spark.jars.packages", "io.delta:delta-spark_2.12:3.2.0") \
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension") \
    .config("spark.sql.catalog.spark_catalog", "org.apache.spark.sql.delta.catalog.DeltaCatalog") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# Bronze'dan oku
bronze_df = spark.read.format("delta").load("/delta/bronze")
print(f"Bronze satır sayısı: {bronze_df.count()}")

# Silver — temizleme
silver_df = bronze_df \
    .filter(col("customer_id") != "nan") \
    .filter(col("quantity") > 0) \
    .filter(col("price") > 0) \
    .filter(~col("invoice_id").startswith("C")) \
    .dropDuplicates()

silver_df = silver_df.withColumn(
    "InvoiceDate", to_timestamp(col("timestamp"), "yyyy-MM-dd HH:mm:ss")
)

silver_df.write.format("delta").mode("overwrite").save("/delta/silver")
print(f"Silver satır sayısı: {silver_df.count()}")

# Gold — RFM feature tablosu
max_date = silver_df.select(max("InvoiceDate")).collect()[0][0]

gold_df = silver_df.groupBy("customer_id").agg(
    datediff(lit(max_date), max("InvoiceDate")).alias("recency_days"),
    countDistinct("invoice_id").alias("frequency"),
    sum(col("quantity") * col("price")).alias("monetary"),
    (sum(col("quantity") * col("price")) / countDistinct("invoice_id")).alias("avg_basket_size"),
    countDistinct("stock_code").alias("unique_products"),
    sum("quantity").alias("total_quantity")
)

gold_df.write.format("delta").mode("overwrite").save("/delta/gold")
print(f"Gold satır sayısı: {gold_df.count()}")
print("Silver ve Gold katmanları hazır!")