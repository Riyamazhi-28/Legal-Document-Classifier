import re
import nltk

# Safely download stopwords
try:
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
except LookupError:
    nltk.download('stopwords', quiet=True)
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))


def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)


def detect_spam(text):
    spam_keywords = ["win", "free", "offer", "click", "buy now", "prize",
                     "congratulations", "urgent", "limited time", "cash"]
    text = text.lower()
    for word in spam_keywords:
        if word in text:
            return "Spam"
    return "Not Spam"