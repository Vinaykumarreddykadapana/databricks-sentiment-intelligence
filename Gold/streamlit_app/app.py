import io
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from databricks.sdk import WorkspaceClient


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Sentiment Intelligence",
    page_icon="📊",
    layout="wide"
)

API_URL = os.environ.get("FASTAPI_URL", "").rstrip("/")

if not API_URL:
    st.error(
        "FASTAPI_URL is not set. Add it to app.yaml "
        "and redeploy the app."
    )
    st.stop()

workspace = WorkspaceClient()

COLORS = {
    "positive": "#22c55e",
    "neutral": "#eab308",
    "negative": "#ef4444"
}

MAX_REVIEWS = 1000     # limit for Free Edition
MAX_CHARS = 10000      # longest review accepted
CHUNK_SIZE = 50        # reviews per API request
MAX_WORKERS = 4        # parallel API requests (set to 1 if the API errors)


# ==========================================
# API CONNECTION
# ==========================================

def call_api(endpoint, payload):

    headers = workspace.config.authenticate()

    response = requests.post(
        f"{API_URL}/{endpoint}",
        json=payload,
        headers=headers,
        timeout=120
    )

    response.raise_for_status()

    if "application/json" not in response.headers.get("content-type", ""):
        raise RuntimeError(
            f"Non-JSON response ({response.status_code}) from {response.url}: "
            f"{response.text[:300]}"
        )

    return response.json()


def predict_chunk(chunk):
    response = call_api("predict/batch", {"reviews": chunk})
    predictions = response["predictions"]
    if len(predictions) != len(chunk):
        raise ValueError("Prediction count mismatch")
    return predictions


def predict_unique(texts, progress):
    """Score unique reviews in parallel chunks, keeping the original order."""
    chunks = [
        texts[i:i + CHUNK_SIZE]
        for i in range(0, len(texts), CHUNK_SIZE)
    ]

    predictions = []
    done = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for chunk, chunk_preds in zip(chunks, pool.map(predict_chunk, chunks)):
            predictions.extend(chunk_preds)
            done += len(chunk)
            progress.progress(done / len(texts))

    return predictions


# ==========================================
# FILE LOADING
# ==========================================

@st.cache_data(show_spinner=False)
def load_any_file(name, data):
    """Turn any supported upload into a DataFrame."""
    name = name.lower()

    if name.endswith(".csv"):
        return pd.read_csv(io.BytesIO(data))

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data))

    if name.endswith(".json"):
        obj = json.loads(data.decode("utf-8-sig"))
        if isinstance(obj, dict):
            obj = [obj]
        return pd.json_normalize(obj)

    if name.endswith(".jsonl"):
        return pd.read_json(io.BytesIO(data), lines=True)

    if name.endswith(".txt"):
        lines = data.decode("utf-8-sig").splitlines()
        return pd.DataFrame(
            {"text": [line for line in lines if line.strip()]}
        )

    if name.endswith(".docx"):
        from docx import Document

        doc = Document(io.BytesIO(data))

        # If the Word file has a table, use its first row as the header
        if doc.tables:
            rows = [
                [cell.text.strip() for cell in row.cells]
                for row in doc.tables[0].rows
            ]
            return pd.DataFrame(rows[1:], columns=rows[0])

        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return pd.DataFrame({"text": paragraphs})

    if name.endswith(".pdf"):
        import pdfplumber

        lines = []
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page in pdf.pages:
                text = page.extract_text() or ""
                lines.extend(
                    line for line in text.splitlines() if line.strip()
                )
        return pd.DataFrame({"text": lines})

    raise ValueError(f"Unsupported file type: {name}")


def guess_text_column(df):
    """Pick the text column with the longest average content."""
    text_cols = [c for c in df.columns if df[c].dtype == object]
    if not text_cols:
        return df.columns[0]
    return max(
        text_cols,
        key=lambda c: df[c].astype(str).str.len().mean()
    )


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.title("Sentiment Intelligence")

st.sidebar.caption(
    "AI-powered customer feedback analysis"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Real-Time Prediction",
        "Batch Prediction",
        "Sentiment Analytics"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("""
### Technology Stack

- Databricks
- PySpark
- Delta Lake
- MLflow
- Machine Learning
- FastAPI
- Streamlit
""")


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.title("Customer Sentiment Intelligence")

    st.markdown("""
    An end-to-end NLP application for analysing
    customer feedback using machine learning.

    The application classifies customer reviews
    into positive, negative and neutral sentiments.
    """)

    col1, col2, col3 = st.columns(3)

    col1.success("Positive Sentiment")
    col2.warning("Neutral Sentiment")
    col3.error("Negative Sentiment")

    st.subheader("Application Architecture")

    st.code("""
Customer Reviews
      ↓
Databricks Delta Lake
      ↓
NLP Model Training
      ↓
MLflow Model Registry
      ↓
Databricks Model Serving
      ↓
FastAPI Backend
      ↓
Streamlit Frontend
""")

    st.subheader("Application Features")

    st.markdown("""
    - Real-time sentiment prediction
    - Batch processing for CSV, Excel, JSON, Word, TXT and PDF files
    - Sentiment probability visualisation
    - Customer feedback analytics
    - Downloadable prediction results
    """)


# ==========================================
# REAL-TIME PREDICTION
# ==========================================

elif page == "Real-Time Prediction":

    st.title("Real-Time Sentiment Analysis")

    review = st.text_area(
        "Enter customer review",
        height=180,
        max_chars=MAX_CHARS,
        placeholder="Enter your customer feedback..."
    )

    if st.button(
        "Analyse Sentiment",
        type="primary"
    ):

        if not review.strip():

            st.warning("Please enter a review.")

        else:

            try:

                with st.spinner("Analysing sentiment..."):

                    result = call_api(
                        "predict",
                        {"text": review}
                    )

                sentiment = result["sentiment"]

                confidence = result["confidence"]

                col1, col2 = st.columns(2)

                col1.metric(
                    "Predicted Sentiment",
                    sentiment.capitalize()
                )

                col2.metric(
                    "Model Confidence",
                    f"{confidence:.2%}"
                )

                if sentiment == "positive":

                    st.success(
                        "Positive customer feedback"
                    )

                elif sentiment == "negative":

                    st.error(
                        "Negative customer feedback"
                    )

                else:

                    st.warning(
                        "Neutral customer feedback"
                    )

                probability_df = pd.DataFrame({
                    "Sentiment": [
                        "positive",
                        "neutral",
                        "negative"
                    ],
                    "Probability": [
                        result["positive_probability"],
                        result["neutral_probability"],
                        result["negative_probability"]
                    ]
                })

                fig = px.bar(
                    probability_df,
                    x="Sentiment",
                    y="Probability",
                    color="Sentiment",
                    color_discrete_map=COLORS,
                    title="Sentiment Probabilities",
                    text_auto=".1%"
                )

                fig.update_yaxes(
                    range=[0, 1],
                    tickformat=".0%"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                with st.expander("View API Response"):

                    st.json(result)

            except Exception as e:

                st.error(f"Prediction failed: {e}")


# ==========================================
# BATCH PREDICTION
# ==========================================

elif page == "Batch Prediction":

    st.title("Batch Sentiment Analysis")

    st.write(
        "Upload any file with customer reviews: CSV, Excel, JSON, "
        "JSON Lines, TXT, Word (.docx) or PDF."
    )

    uploaded_file = st.file_uploader(
        "Upload a file",
        type=["csv", "xlsx", "xls", "json", "jsonl", "txt", "docx", "pdf"]
    )

    if uploaded_file is not None:

        try:
            df = load_any_file(uploaded_file.name, uploaded_file.getvalue())
        except Exception as e:
            st.error(f"Unable to read this file: {e}")
            st.stop()

        if df.empty:
            st.warning("The file has no rows.")
            st.stop()

        st.subheader("Dataset Preview")

        st.dataframe(df.head(10))

        st.metric("Total Rows", len(df))

        columns = list(df.columns)

        text_column = st.selectbox(
            "Select the review text column",
            columns,
            index=columns.index(guess_text_column(df)),
        )

        if st.button(
            "Run Batch Prediction",
            type="primary"
        ):

            st.session_state.pop("results", None)

            texts = df[text_column].dropna().astype(str).str.strip()
            texts = texts[(texts != "") & (texts.str.len() <= MAX_CHARS)]

            if texts.empty:
                st.warning("No valid reviews found.")
                st.stop()

            if len(texts) > MAX_REVIEWS:
                st.warning(
                    f"Processing the first {MAX_REVIEWS:,} valid reviews."
                )

            texts = texts.head(MAX_REVIEWS)
            values = texts.tolist()

            # Send each unique review once, then reuse the result
            unique_texts = list(dict.fromkeys(values))

            progress = st.progress(0.0, text="Sending reviews to the model...")

            try:
                with st.spinner("Processing customer reviews..."):
                    unique_preds = predict_unique(unique_texts, progress)
            except Exception as e:
                st.error(f"Batch prediction failed: {e}")
                st.stop()

            # Map each row's review text back to its prediction
            lookup = dict(zip(unique_texts, unique_preds))
            prediction_df = pd.DataFrame([lookup[t] for t in values])

            base_df = df.loc[texts.index].reset_index(drop=True)
            base_df = base_df.drop(
                columns=prediction_df.columns,
                errors="ignore"
            )

            results_df = pd.concat([base_df, prediction_df], axis=1)

            st.session_state["results"] = results_df

            st.success(
                f"Analysed {len(results_df):,} rows "
                f"({len(unique_texts):,} unique reviews sent to the model)."
            )

    if "results" in st.session_state:

        results_df = st.session_state["results"]

        st.subheader("Prediction Results")

        st.dataframe(results_df)

        st.download_button(
            label="Download Predictions",
            data=results_df.to_csv(index=False),
            file_name="sentiment_predictions.csv",
            mime="text/csv"
        )


# ==========================================
# SENTIMENT ANALYTICS
# ==========================================

elif page == "Sentiment Analytics":

    st.title("Customer Sentiment Dashboard")

    if "results" not in st.session_state:

        st.info(
            "Please complete batch prediction first."
        )

        st.stop()

    df = st.session_state["results"]

    total = len(df)

    if total == 0:

        st.warning("No predictions available.")
        st.stop()

    counts = df["sentiment"].value_counts()

    positive = counts.get("positive", 0)
    negative = counts.get("negative", 0)
    neutral = counts.get("neutral", 0)

    # KPI cards

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Reviews", total)

    c2.metric(
        "Positive",
        f"{positive / total:.1%}"
    )

    c3.metric(
        "Negative",
        f"{negative / total:.1%}"
    )

    c4.metric(
        "Neutral",
        f"{neutral / total:.1%}"
    )

    st.divider()

    chart_df = counts.rename_axis(
        "Sentiment"
    ).reset_index(name="Count")

    col1, col2 = st.columns(2)

    with col1:

        pie = px.pie(
            chart_df,
            names="Sentiment",
            values="Count",
            hole=0.45,
            color="Sentiment",
            color_discrete_map=COLORS,
            title="Sentiment Distribution"
        )

        st.plotly_chart(
            pie,
            use_container_width=True
        )

    with col2:

        bar = px.bar(
            chart_df,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            color_discrete_map=COLORS,
            title="Sentiment Counts"
        )

        st.plotly_chart(
            bar,
            use_container_width=True
        )

    st.subheader("Model Confidence Distribution")

    histogram = px.histogram(
        df,
        x="confidence",
        color="sentiment",
        color_discrete_map=COLORS,
        nbins=20
    )

    st.plotly_chart(
        histogram,
        use_container_width=True
    )

    st.subheader("Customer Feedback Explorer")

    selected = st.multiselect(
        "Filter by sentiment",
        ["positive", "neutral", "negative"],
        default=["negative"]
    )

    filtered_df = df[
        df["sentiment"].isin(selected)
    ]

    st.dataframe(filtered_df)

    st.download_button(
        "Download Filtered Reviews",
        filtered_df.to_csv(index=False),
        file_name="filtered_reviews.csv",
        mime="text/csv"
    )


# ==========================================
# FOOTER
# ==========================================

st.sidebar.divider()

st.sidebar.caption(
    "End-to-End NLP & MLOps Project"
)