# ==================================================
# FLIPKART SENTIMENT ANALYSIS WITH MLFLOW (FINAL)
# ==================================================

import pandas as pd
import re
import nltk
import joblib
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score, accuracy_score

# ===============================
# NLTK setup
# ===============================
nltk.download("stopwords")
nltk.download("wordnet")

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

# ===============================
# Load your dataset
# ===============================
df = pd.read_csv("reviews_badminton/data.csv")

df = df[df["Ratings"] != 3]
df["sentiment"] = df["Ratings"].apply(lambda x: 1 if x >= 4 else 0)
df["clean_review"] = df["Review text"].apply(clean_text)

X = df["clean_review"]
y = df["sentiment"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ===============================
# MLflow experiment
# ===============================
mlflow.set_experiment("FLIPKART_SENTIMENT_ANALYSIS")

# ===============================
# Models
# ===============================
models = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "SVM": LinearSVC(),
    "NaiveBayes": MultinomialNB()
}

# ===============================
# Training loop
# ===============================
for model_name, model in models.items():

    with mlflow.start_run(run_name=model_name):

        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
            ("model", model)
        ])

        # --------------------------
        # Log parameters
        # --------------------------
        mlflow.log_param("model_name", model_name)
        mlflow.log_param("max_features", 5000)
        mlflow.log_param("ngram_range", "(1,2)")

        # --------------------------
        # Train
        # --------------------------
        pipeline.fit(X_train, y_train)

        # --------------------------
        # Evaluate
        # --------------------------
        preds = pipeline.predict(X_test)

        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds)

        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # --------------------------
        # Plot artifact
        # --------------------------
        plt.figure()
        plt.bar(["Accuracy", "F1"], [acc, f1])
        plt.title(f"{model_name} Metrics")
        plot_name = f"{model_name}_metrics.png"
        plt.savefig(plot_name)
        plt.close()
        mlflow.log_artifact(plot_name)

        # --------------------------
        # Save & register model
        # --------------------------
        joblib.dump(pipeline, f"{model_name}_sentiment_model.pkl")

        mlflow.sklearn.log_model(
            pipeline,
            artifact_path=model_name,
            registered_model_name="FlipkartSentimentModel"
        )

        # --------------------------
        # Tags (model management)
        # --------------------------
        mlflow.set_tag("dataset", "Flipkart Reviews")
        mlflow.set_tag("approved", "no")
        mlflow.set_tag("owner", "student")

print("\n✅ ALL MODELS TRAINED & LOGGED IN MLFLOW")
