# Databricks notebook source
# MAGIC %sql
# MAGIC CREATE CATALOG IF NOT EXISTS amazon_food_reviews;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE SCHEMA IF NOT EXISTS amazon_food_reviews.reviews;

# COMMAND ----------

# MAGIC %sql
# MAGIC DROP CATALOG IF EXISTS amzon_food_reviews CASCADE;

# COMMAND ----------

# MAGIC %sql
# MAGIC CREATE VOLUME IF NOT EXISTS
# MAGIC amazon_food_reviews.reviews.raw_data;

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW SCHEMAS IN amazon_food_reviews;

# COMMAND ----------

# MAGIC %sql
# MAGIC SHOW VOLUMES IN amazon_food_reviews.reviews;

# COMMAND ----------

!pip install kaggle

# COMMAND ----------

import subprocess
import os

download_path = "/Volumes/amazon_food_reviews/reviews/raw_data"

os.makedirs(download_path, exist_ok=True)

kaggle_url = "snap/amazon-fine-food-reviews"

subprocess.run([
    "kaggle",
    "datasets",
    "download",
    "-d", kaggle_url,
    "-p", download_path,
    "--unzip"
], check=True)