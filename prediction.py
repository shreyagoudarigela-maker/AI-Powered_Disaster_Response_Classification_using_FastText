
import re
import html
import joblib
import numpy as np

from gensim.models import FastText
from tensorflow.keras.models import load_model


# Load trained artifacts
fasttext_model = FastText.load(
    "fasttext_ann_artifacts/fasttext_model.model"
)

ann_model = load_model(
    "fasttext_ann_artifacts/optuna_ann_model.keras"
)

scaler = joblib.load(
    "fasttext_ann_artifacts/scaler.pkl"
)

label_encoder = joblib.load(
    "fasttext_ann_artifacts/label_encoder.pkl"
)


# Text cleaning
def clean_text(text):

    text = str(text)
    text = html.unescape(text)
    text = text.lower()

    contractions = {
        "i'm": "i am",
        "you're": "you are",
        "we're": "we are",
        "they're": "they are",
        "it's": "it is",
        "that's": "that is",
        "there's": "there is",
        "who's": "who is",
        "what's": "what is",
        "can't": "cannot",
        "won't": "will not",
        "don't": "do not",
        "doesn't": "does not",
        "didn't": "did not",
        "isn't": "is not",
        "aren't": "are not",
        "wasn't": "was not",
        "weren't": "were not",
        "i've": "i have",
        "we've": "we have",
        "they've": "they have"
    }

    for contraction, expansion in contractions.items():
        text = text.replace(contraction, expansion)

    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"\brt\b", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# Generate FastText sentence vector
def get_sentence_vector(tokens):

    word_vectors = []

    for word in tokens:
        word_vectors.append(fasttext_model.wv[word])

    if len(word_vectors) == 0:
        return np.zeros(fasttext_model.vector_size)

    return np.mean(word_vectors, axis=0)


# Predict disaster category
def predict_disaster(text):

    cleaned_text = clean_text(text)

    if not cleaned_text:
        raise ValueError("Please enter meaningful text.")

    tokens = cleaned_text.split()

    sentence_vector = get_sentence_vector(tokens)

    sentence_vector = sentence_vector.reshape(1, -1)

    scaled_vector = scaler.transform(sentence_vector)

    probabilities = ann_model.predict(
        scaled_vector,
        verbose=0
    )[0]

    predicted_index = np.argmax(probabilities)

    predicted_class = label_encoder.inverse_transform(
        [predicted_index]
    )[0]

    confidence = float(probabilities[predicted_index]) * 100

    return {
        "cleaned_text": cleaned_text,
        "predicted_class": predicted_class,
        "confidence": confidence,
        "probabilities": probabilities
    }
