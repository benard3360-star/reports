import pickle

with open("label_encoders.pkl", "rb") as f:
    label_encoders = pickle.load(f)

with open("top20_shap_features.pkl", "rb") as f:
    top_features = pickle.load(f)

if hasattr(top_features, 'tolist'):
    top_features = top_features.tolist()
elif hasattr(top_features, '__iter__') and not isinstance(top_features, str):
    top_features = list(top_features)

print("Label Encoders:")
for col, encoder in label_encoders.items():
    print(f"\n{col}:")
    print(f"  Classes: {encoder.classes_}")

print("\n\nTop Features:")
print(top_features)
