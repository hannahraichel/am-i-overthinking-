import pandas as pd
import pickle

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

# Load dataset
df = pd.read_csv("data/thoughts.csv")

X = df["text"]
y = df["label"]

# Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(stop_words="english")),
    ("clf", MultinomialNB())
])

# Train model
model.fit(X, y)

# Save trained model
with open("model/classifier.pkl", "wb") as f:
    pickle.dump(model, f)

print("Model trained successfully!")
