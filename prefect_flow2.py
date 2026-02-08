from prefect import task, flow
import pandas as pd
import re

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score


# -------------------- TASKS --------------------

@task
def load_data(file_path: str):
    """Load dataset from CSV"""
    df = pd.read_csv(file_path)
    return df


@task
def preprocess_data(df: pd.DataFrame):
    """Clean text and create sentiment labels"""
    df = df[df["Ratings"] != 3]  # remove neutral reviews
    df["sentiment"] = df["Ratings"].apply(lambda x: 1 if x >= 4 else 0)

    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r"[^a-z\s]", "", text)
        return text

    df["clean_review"] = df["Review text"].apply(clean_text)
    return df


@task
def split_data(df: pd.DataFrame):
    """Train-test split"""
    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"],
        df["sentiment"],
        test_size=0.2,
        random_state=42,
        stratify=df["sentiment"]
    )
    return X_train, X_test, y_train, y_test


@task
def train_model(X_train, y_train):
    """Train sentiment model"""
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
        ("model", MultinomialNB(alpha=0.2))
    ])
    pipeline.fit(X_train, y_train)
    return pipeline


@task
def evaluate_model(model, X_test, y_test):
    """Evaluate model using F1-score"""
    preds = model.predict(X_test)
    f1 = f1_score(y_test, preds)
    return f1


# -------------------- FLOW --------------------

@flow(name="Flipkart Sentiment Training Flow")
def sentiment_training_flow():
    data_path = r"C:\Users\Admin\Downloads\reviews_data_dump (4)\reviews_badminton\data.csv"

    df = load_data(data_path)
    df = preprocess_data(df)
    X_train, X_test, y_train, y_test = split_data(df)
    model = train_model(X_train, y_train)
    f1 = evaluate_model(model, X_test, y_test)

    print("✅ Training completed")
    print("🎯 Test F1 Score:", f1)


# -------------------- RUN --------------------

if __name__ == "__main__":
    sentiment_training_flow()
