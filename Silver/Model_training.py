# Databricks notebook source
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score
)

# COMMAND ----------

df = (
    spark.table(
        "amazon_food_reviews.reviews.silver_reviews"
    )
    .select("clean_text", "sentiment")
    .sample(fraction=0.1, seed=42)
    .limit(50000)
    .toPandas()
)

display(df.head())

# COMMAND ----------

X = df["clean_text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# COMMAND ----------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=20000,
            ngram_range=(1, 2),
            min_df=2
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )
])

model.fit(X_train, y_train)

# COMMAND ----------

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test, predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("Accuracy:", accuracy)
print("Macro F1:", macro_f1)

print(
    classification_report(
        y_test, predictions
    )
)

# COMMAND ----------

# MAGIC %pip install scikit-learn nltk mlflow transformers torch

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
import nltk

from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from nltk.sentiment import SentimentIntensityAnalyzer

# COMMAND ----------

# DBTITLE 1,Load correct table for sentiment analysis
df = spark.table(
    "amazon_food_reviews.reviews.silver_reviews"
).toPandas()

display(df.head())

# COMMAND ----------

print(df.columns)
print(df.shape)

# COMMAND ----------

df = df[["Text", "sentiment"]].dropna()

df["Text"] = df["Text"].astype(str)

df["sentiment"] = (
    df["sentiment"]
    .astype(str)
    .str.lower()
    .str.strip()
)

df = df[
    df["sentiment"].isin(
        ["positive", "negative", "neutral"]
    )
]

df = df[df["Text"].str.strip().ne("")]

df = df.drop_duplicates(subset=["Text"])

display(df)

# COMMAND ----------

print(df["sentiment"].value_counts())

print(
    df["sentiment"].value_counts(
        normalize=True
    )
)

# COMMAND ----------

X = df["Text"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# COMMAND ----------

lr_model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            max_features=30000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1
        )
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=1.0,
            random_state=42
        )
    )
])

lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

print(
    classification_report(
        y_test,
        lr_predictions
    )
)

# COMMAND ----------

svm_model = CalibratedClassifierCV(
    estimator=Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                max_features=30000,
                ngram_range=(1, 2),
                sublinear_tf=True
            )
        ),
        (
            "classifier",
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                random_state=42
            )
        )
    ]),
    method="sigmoid",
    cv=3
)

svm_model.fit(X_train, y_train)

svm_predictions = svm_model.predict(X_test)

print(
    classification_report(
        y_test,
        svm_predictions
    )
)

# COMMAND ----------

nltk.download("vader_lexicon")

vader = SentimentIntensityAnalyzer()

# COMMAND ----------

def vader_predict(text):

    scores = vader.polarity_scores(text)

    compound = scores["compound"]

    if compound >= 0.05:
        return "positive"

    elif compound <= -0.05:
        return "negative"

    else:
        return "neutral"

# COMMAND ----------

vader_predictions = X_test.apply(
    vader_predict
)

print(
    classification_report(
        y_test,
        vader_predictions
    )
)

# COMMAND ----------

reviews = [
    "I love this product",
    "Waste of money. Do not buy this",
    "The product is okay",
    "Very happy with the purchase"
]

for review in reviews:

    print("Review:", review)

    print(
        "Prediction:",
        vader_predict(review)
    )

    print(
        "Scores:",
        vader.polarity_scores(review)
    )

    print("-" * 50)

# COMMAND ----------

# MAGIC %pip install transformers torch

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import torch

from transformers import pipeline

bert_model = pipeline(
    task="sentiment-analysis",
    model="lxyuan/distilbert-base-multilingual-cased-sentiments-student",
    device=0 if torch.cuda.is_available() else -1
)

# COMMAND ----------

reviews = [
    "I love this product",
    "Waste of money. Do not buy this",
    "The product is okay",
    "Very happy with the purchase",
    "The packaging was damaged"
]

results = bert_model(
    reviews,
    truncation=True,
    max_length=512
)

for review, result in zip(reviews, results):

    print("Review:", review)
    print("Sentiment:", result["label"])
    print("Confidence:", result["score"])
    print("-" * 50)

# COMMAND ----------

results = bert_model(
    reviews,
    top_k=None,
    truncation=True,
    max_length=512
)

for review, result in zip(reviews, results):

    print(review)
    print(result)

# COMMAND ----------

def evaluate_model(name, actual, predicted):

    return {
        "Model": name,

        "Accuracy": accuracy_score(
            actual, predicted
        ),

        "Precision": precision_score(
            actual, predicted,
            average="macro",
            zero_division=0
        ),

        "Recall": recall_score(
            actual, predicted,
            average="macro",
            zero_division=0
        ),

        "F1 Score": f1_score(
            actual, predicted,
            average="macro",
            zero_division=0
        )
    }

# COMMAND ----------

# MAGIC %md
# MAGIC