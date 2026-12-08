
import os
import logging

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from databricks.sdk import WorkspaceClient


# =====================================
# APPLICATION CONFIGURATION
# =====================================

app = FastAPI(
    title="Sentiment Intelligence API",
    description="Databricks NLP Sentiment Analysis",
    version="3.0.0"
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

workspace = WorkspaceClient(
    auth_type="oauth-m2m"
)

ENDPOINT_NAME = os.getenv(
    "SERVING_ENDPOINT",
    "sentiment-model-endpoint"
)


# =====================================
# REQUEST SCHEMAS
# =====================================

class ReviewRequest(BaseModel):
    text: str = Field(
        min_length=1,
        max_length=10000
    )


class BatchRequest(BaseModel):
    reviews: list[str] = Field(
        min_length=1,
        max_length=100
    )


# =====================================
# MODEL INFERENCE
# =====================================

def predict_sentiment(reviews):

    if any(
        not text.strip() or len(text) > 10000
        for text in reviews
    ):
        raise HTTPException(
            status_code=422,
            detail="Invalid review text"
        )

    try:

        response = workspace.serving_endpoints.query(
            name=ENDPOINT_NAME,
            dataframe_records=[
                {"text": text}
                for text in reviews
            ]
        )

        predictions = response.predictions

        if not predictions:
            raise ValueError("Empty model response")

        if len(predictions) != len(reviews):
            raise ValueError("Prediction count mismatch")

        return predictions

    except Exception:

        logger.exception("Model inference failed")

        raise HTTPException(
            status_code=502,
            detail="Model serving request failed"
        )


# =====================================
# HOME ENDPOINT
# =====================================

@app.get("/")
def home():

    return {
        "message": "Sentiment Intelligence API",
        "version": "3.0.0",
        "documentation": "/docs"
    }


# =====================================
# HEALTH ENDPOINT
# =====================================

@app.get("/api/health")
@app.get("/health", include_in_schema=False)
def health():

    return {
        "status": "healthy",
        "version": "3.0.0",
        "serving_endpoint": ENDPOINT_NAME
    }


# =====================================
# REAL-TIME PREDICTION
# =====================================

@app.post("/api/predict")
@app.post("/predict", include_in_schema=False)
def predict(request: ReviewRequest):

    results = predict_sentiment(
        [request.text]
    )

    return results[0]


# =====================================
# BATCH PREDICTION
# =====================================

@app.post("/api/predict/batch")
@app.post("/predict/batch", include_in_schema=False)
def batch_predict(request: BatchRequest):

    results = predict_sentiment(
        request.reviews
    )

    return {
        "total_reviews": len(results),
        "predictions": results
    }
