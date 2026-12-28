
from prediction import predict_disaster
import numpy as np
from prediction import predict_disaster, label_encoder

tweet = "Heavy rainfall has caused severe flooding and people need immediate rescue."

result = predict_disaster(tweet)

print("\nDISASTER RESPONSE PREDICTION")
print("=" * 45)

print("Original Tweet:", tweet)
print("Cleaned Tweet:", result["cleaned_text"])

print("\nTop 3 Predicted Categories:")

top_indices = np.argsort(
    result["probabilities"]
)[::-1][:3]

for rank, index in enumerate(top_indices, start=1):
    category = label_encoder.classes_[index]
    print(
        f"{rank}. {category} - "
        f"{result['probabilities'][index] * 100:.2f}%"
    )
