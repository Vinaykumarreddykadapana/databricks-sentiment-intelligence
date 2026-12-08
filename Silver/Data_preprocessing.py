# Databricks notebook source
df = spark.table(
    "amazon_food_reviews.reviews.bronze_reviews"
)

# COMMAND ----------

from pyspark.sql.functions import (
    col,
    lower,
    trim,
    regexp_replace,
    when,
    from_unixtime
)

silver_df = (
    df
    .dropna(subset=["Text", "Score"])
    .filter(col("Score").between(1, 5))
    .withColumn(
        "clean_text",
        lower(trim(col("Text")))
    )
    .withColumn(
        "clean_text",
        regexp_replace(
            col("clean_text"),
            r"<[^>]+>",
            " "
        )
    )
    .withColumn(
        "clean_text",
        regexp_replace(
            col("clean_text"),
            r"https?://\S+",
            " "
        )
    )
    .withColumn(
        "clean_text",
        trim(regexp_replace(
            col("clean_text"),
            r"\s+",
            " "
        ))
    )
    .filter(col("clean_text") != "")
    .dropDuplicates(["clean_text"])
)

# COMMAND ----------

silver_df = silver_df.withColumn(
    "sentiment",
    when(col("Score") <= 2, "negative")
    .when(col("Score") == 3, "neutral")
    .otherwise("positive")
)

# COMMAND ----------

silver_df = silver_df.withColumn(
    "review_date",
    from_unixtime(col("Time")).cast("timestamp")
)

# COMMAND ----------

display(silver_df)

# COMMAND ----------

silver_df.write \
    .format("delta") \
    .mode("overwrite") \
    .saveAsTable(
        "amazon_food_reviews.reviews.silver_reviews"
    )

# COMMAND ----------

# MAGIC %sql
# MAGIC SELECT
# MAGIC     sentiment,
# MAGIC     COUNT(*) AS total_reviews
# MAGIC FROM amazon_food_reviews.reviews.silver_reviews
# MAGIC GROUP BY sentiment;