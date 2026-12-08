# Databricks notebook source
file_path = (
    "/Volumes/amazon_food_reviews/reviews/raw_data/Reviews.csv"
)

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .option("multiLine", True)
    .option("escape", '"')
    .csv(file_path)
)

display(df.limit(10))

# COMMAND ----------

df.printSchema()

print("Total records:", df.count())

print("Total columns:", len(df.columns))

# COMMAND ----------

from pyspark.sql.functions import current_timestamp

bronze_df = df.withColumn(
    "ingestion_timestamp",
    current_timestamp()
)

# COMMAND ----------

bronze_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(
        "amazon_food_reviews.reviews.bronze_reviews"
    )

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT *
# MAGIC FROM amazon_food_reviews.reviews.bronze_reviews
# MAGIC LIMIT 10;

# COMMAND ----------

# MAGIC %sql
# MAGIC DROP CATALOG IF EXISTS customer_churn CASCADE;