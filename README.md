# 🚀 Databricks Sentiment Intelligence

An end-to-end NLP-powered customer sentiment analysis platform built using Databricks, PySpark, Delta Lake, MLflow, FastAPI and Streamlit.

The project demonstrates the complete machine learning lifecycle, from data ingestion and preprocessing to model training, deployment and interactive customer feedback analytics.

## 🎯 Project Objectives

- Automate customer feedback classification.
- Identify positive, negative and neutral sentiments.
- Enable real-time sentiment prediction through REST APIs.
- Process multiple customer reviews through batch inference.
- Visualise customer sentiment distributions.
- Demonstrate cloud-native ML deployment and MLOps.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python, SQL |
| Data Engineering | PySpark, Delta Lake |
| Cloud Platform | Databricks |
| Data Architecture | Medallion Architecture |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, Text Preprocessing |
| MLOps | MLflow, Unity Catalog |
| Model Deployment | Databricks Model Serving |
| Backend | FastAPI, REST API |
| Frontend | Streamlit |
| Authentication | OAuth 2.0 M2M |
| Version Control | Git, GitHub |

## 🏗️ System Architecture

Customer Reviews → Bronze Layer → Silver Layer → NLP Preprocessing → Model Training → MLflow Registry → Databricks Model Serving → FastAPI → Streamlit

The data pipeline uses Medallion Architecture principles to separate raw data, cleaned datasets and planned business-ready analytics.

## ✨ Key Features

### Real-Time Sentiment Prediction

- Accepts customer reviews through an interactive interface.
- Classifies text into positive, negative or neutral sentiment.
- Displays prediction confidence and class probabilities.
- Connects to the deployed machine learning model through FastAPI.

### Batch Sentiment Analysis

- Supports uploading customer review datasets.
- Validates and preprocesses input records.
- Processes reviews in batches.
- Displays predictions in an interactive table.
- Supports downloading prediction results as CSV.

### Sentiment Analytics

- Customer sentiment distribution.
- Positive, negative and neutral review counts.
- Prediction confidence analysis.
- Interactive data visualisation.

### MLOps and Deployment

- MLflow experiment tracking.
- Model registration and version management.
- Databricks Model Serving.
- FastAPI backend deployment.
- Streamlit application deployment.
- OAuth-based application authentication.

## 📂 Project Structure

    databricks-sentiment-intelligence/
    ├── notebooks/
    ├── fastapi_app/
    ├── streamlit_app/
    ├── data/
    ├── images/
    ├── .gitignore
    └── README.md

## 📸 Application Screenshots

### Home Page

![Home Page](Home.png)

### Real-Time Prediction

![Real-Time Prediction](Positive.png)
![Real-Time Prediction](negative.png)
![Real-Time Prediction](neutral.png)



### Sentiment Analytics

![Sentiment Analytics](Dashboard1.png)
![Sentiment Analytics](Dashboard2.png)
### MLflow Experiments

![MLflow Experiments](images/mlflow_experiments.png)

### Model Serving

![Model Serving](images/model_serving.png)

## 🔄 Machine Learning Workflow

1. Ingest customer review datasets.
2. Store raw records in Bronze Delta tables.
3. Clean and validate data in the Silver layer.
4. Perform exploratory data analysis.
5. Transform text into numerical features.
6. Train and evaluate sentiment classification models.
7. Register the selected model using MLflow.
8. Deploy the model using Databricks Model Serving.
9. Expose predictions through FastAPI.
10. Visualise predictions through Streamlit.

## ⚙️ Deployment

1. Import the notebooks into a Databricks workspace.
2. Configure the required catalog, schema and storage resources.
3. Execute the data preparation and model training notebooks.
4. Register the trained model in Unity Catalog.
5. Configure a Databricks Model Serving endpoint.
6. Deploy the FastAPI application using Databricks Apps.
7. Configure application permissions and OAuth authentication.
8. Deploy the Streamlit application.
9. Validate real-time and batch inference.

## 🧪 Model Evaluation

Model evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

Actual evaluation metrics should be obtained from the labelled test dataset and MLflow experiment runs.

## 🚧 Known Limitations

- Batch and real-time inference consistency requires validation.
- Prediction confidence does not guarantee prediction correctness.
- Compute and inference capacity depend on the Databricks workspace configuration.

## 🔮 Future Enhancements

- Multi-model comparison using Logistic Regression, SVM, VADER and DistilBERT.
- Ensemble learning.
- Gold layer for persistent prediction history and business analytics.
- Aspect-based sentiment analysis.
- Automated model retraining.
- Model drift and data drift monitoring.
- CI/CD using GitHub Actions.
- Historical customer intelligence dashboards.

## 👨‍💻 Author

**Kadapana Vinay Kumar Reddy**

MSc Data Science | AI/ML | Data Engineering | Cloud Computing
