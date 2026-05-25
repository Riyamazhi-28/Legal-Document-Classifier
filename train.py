import pandas as pd
import pickle
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("data/all_reshaped_clauses.csv")

print("Columns:", df.columns)

# Fix columns automatically
df = df.iloc[:, :2]   # take first 2 columns
df.columns = ['text', 'label']

df = df.dropna()

# Vectorization
vectorizer = TfidfVectorizer(stop_words='english')
X = vectorizer.fit_transform(df['text'])

# Model
model = LogisticRegression(max_iter=200)
model.fit(X, df['label'])

# Save model
pickle.dump(model, open("model/model.pkl", "wb"))
pickle.dump(vectorizer, open("model/vectorizer.pkl", "wb"))

print("✅ Model trained successfully!")