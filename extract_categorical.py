import pandas as pd
import pickle

# Load your training data
df = pd.read_parquet(r"\\FILEPRINT\BBanking\RETAIL INNOVATION HUB TEAM\Data & Insights\projects\early alert\EARLY ALERT MODEL PROJECT\final_feature_set.parquet")

# Load top features
with open("top20_shap_features.pkl", "rb") as f:
    top_features = pickle.load(f)

if isinstance(top_features, pd.DataFrame):
    top_features = top_features["Feature"].tolist()

# Extract only truly categorical features (object/string types)
categorical_features = {}

for feature in top_features:
    if feature in df.columns:
        # Only include if dtype is object (string/categorical)
        if df[feature].dtype == 'object':
            unique_values = df[feature].dropna().unique().tolist()
            if len(unique_values) > 0 and len(unique_values) < 100:
                categorical_features[feature] = sorted(unique_values)
                print(f"{feature}: {len(unique_values)} unique values")

# Save categorical features
with open("categorical_features.pkl", "wb") as f:
    pickle.dump(categorical_features, f)

print(f"\nSaved {len(categorical_features)} categorical features")
