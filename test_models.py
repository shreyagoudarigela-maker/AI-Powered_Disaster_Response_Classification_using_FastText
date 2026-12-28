import joblib
from gensim.models import FastText
from tensorflow.keras.models import load_model

print("Loading FastText model...")
fasttext_model = FastText.load(
    "fasttext_ann_artifacts/fasttext_model.model"
)

print("Loading ANN model...")
ann_model = load_model(
    "fasttext_ann_artifacts/optuna_ann_model.keras"
)

print("Loading scaler...")
scaler = joblib.load(
    "fasttext_ann_artifacts/scaler.pkl"
)

print("Loading label encoder...")
label_encoder = joblib.load(
    "fasttext_ann_artifacts/label_encoder.pkl"
)

print("\nAll artifacts loaded successfully!")

print("FastText vector size:", fasttext_model.vector_size)
print("ANN input shape:", ann_model.input_shape)
print("ANN output shape:", ann_model.output_shape)
print("Number of classes:", len(label_encoder.classes_))
print("Scaler features:", scaler.n_features_in_)
