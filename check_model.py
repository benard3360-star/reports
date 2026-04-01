import pickle
from lightgbm import LGBMClassifier

with open("customer_downgrade_model.pkl", "rb") as f:
    model_data = pickle.load(f)

print("Type:", type(model_data))

if isinstance(model_data, dict):
    print("\nIt's a dictionary with keys:", list(model_data.keys()))
    for key, value in model_data.items():
        print(f"  {key}: {type(value)}")
else:
    print("\nIt's a model object:", type(model_data))
    print("Has predict method:", hasattr(model_data, 'predict'))
