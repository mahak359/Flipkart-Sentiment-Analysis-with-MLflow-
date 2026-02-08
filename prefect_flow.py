from prefect import flow, task
import subprocess
from datetime import timedelta

# ===============================
# Task: Train models
# ===============================
@task(name="Train Sentiment Models with MLflow", retries=2, retry_delay_seconds=10)
def train_model():
    subprocess.run(["python", "train_model_mlflow.py"], check=True)

# ===============================
# Flow
# ===============================
@flow(name="Flipkart Sentiment ML Pipeline")
def sentiment_pipeline():
    train_model()

if __name__ == "__main__":
    sentiment_pipeline()
