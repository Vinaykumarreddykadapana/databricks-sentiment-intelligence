# Databricks notebook source
# DBTITLE 1,%run Model_training notebook with relative path
# MAGIC %run ./Model_training

# COMMAND ----------

import mlflow
import pandas as pd
import re

from mlflow.models import infer_signature


class SentimentModel(mlflow.pyfunc.PythonModel):

    def __init__(self, pipeline):
        self.pipeline = pipeline

    def predict(self, context, model_input, params=None):

        texts = (
            model_input["text"]
            .astype(str)
            .str.lower()
            .apply(
                lambda t: re.sub(
                    r"<[^>]+>|https?://\S+",
                    " ",
                    t
                )
            )
            .str.replace(r"\s+", " ", regex=True)
            .str.strip()
        )

        probabilities = self.pipeline.predict_proba(texts)
        predictions = self.pipeline.predict(texts)

        result = pd.DataFrame({
            "sentiment": predictions,
            "confidence": probabilities.max(axis=1)
        })

        for i, label in enumerate(self.pipeline.classes_):
            result[f"{label}_probability"] = (
                probabilities[:, i]
            )

        return result

# COMMAND ----------

# DBTITLE 1,Corrected catalog path for MLflow model registration
mlflow.set_registry_uri("databricks-uc")

wrapped_model = SentimentModel(model)

input_example = pd.DataFrame({
    "text": [
        "Excellent product",
        "Terrible experience"
    ]
})

output_example = wrapped_model.predict(
    None, input_example
)

signature = infer_signature(
    input_example,
    output_example
)

with mlflow.start_run(
    run_name="sentiment_logistic_regression"
):

    mlflow.log_param(
        "algorithm",
        "TF-IDF + Logistic Regression"
    )

    mlflow.log_metric("accuracy", accuracy)
    mlflow.log_metric("macro_f1", macro_f1)

    model_info = mlflow.pyfunc.log_model(
        artifact_path="sentiment_model",
        python_model=wrapped_model,
        signature=signature,
        input_example=input_example,
        registered_model_name=(
            "amazon_food_reviews.reviews."
            "sentiment_classifier"
        )
    )

print("Model registered successfully")

# COMMAND ----------

