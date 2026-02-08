import pandas as pd
import re
import nltk
import optuna
import mlflow
import mlflow.sklearn

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import f1_score
import joblib

nltk.download("stopwords")
nltk.download("wordnet")

# ----------------------------
# ONE experiment only
# ----------------------------
mlflow.set_experiment("FLIPKART_SENTIMENT_FINAL")

# ----------------------------
# Load data
# ----------------------------
df = pd.read_csv("reviews_badminton/data.csv")

df = df[df["Ratings"] != 3]
df["sentiment"] = df["Ratings"].apply(lambda x: 1 if x >= 4 else 0)

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", "", text)
    words = text.split()
    return " ".join([lemmatizer.lemmatize(w) for w in words if w not in stop_words])

df["clean_review"] = df["Review text"].apply(clean_text)

X_train, X_test, y_train, y_test = train_test_split(
    df["clean_review"], df["sentiment"],
    test_size=0.2, stratify=df["sentiment"], random_state=42
)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=6000, ngram_range=(1,2))),
    ("model", MultinomialNB(alpha=0.2))
])

# ----------------------------
# TRAIN + LOG
# ----------------------------
with mlflow.start_run(run_name="NaiveBayes_Final_Model"):

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    f1 = f1_score(y_test, preds)

    mlflow.log_param("model", "NaiveBayes")
    mlflow.log_param("max_features", 6000)
    mlflow.log_param("ngram_range", "(1,2)")
    mlflow.log_param("alpha", 0.2)

    mlflow.log_metric("test_f1", f1)

    mlflow.sklearn.log_model(
        pipeline,
        name="sentiment_model",
        registered_model_name="Flipkart_Sentiment_Model"
    )

    print("F1:", f1)

joblib.dump(pipeline, "BEST_sentiment_model.pkl")
