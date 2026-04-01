from flask import Flask, render_template, request, send_file
import pandas as pd
import pickle
import numpy as np
import io
try:
    from lightgbm import LGBMClassifier
except ImportError:
    pass

app = Flask(__name__)

# Load Model and Files

with open("customer_downgrade_model.pkl", "rb") as f:
    model_data = pickle.load(f)

if isinstance(model_data, dict):
    model = model_data.get('lightgbm_model') or model_data.get('xgboost_model') or model_data.get('model') or model_data.get('best_model') or list(model_data.values())[0]
else:
    model = model_data

with open("label_encoders.pkl", "rb") as f:
    label_encoders = pickle.load(f)

with open("top20_shap_features.pkl", "rb") as f:
    top_features = pickle.load(f)

if isinstance(top_features, pd.DataFrame):
    top_features = top_features["Feature"].tolist()

# Dropdown to categorical features 
try:
    with open("categorical_features.pkl", "rb") as f:
        categorical_options = pickle.load(f)
except FileNotFoundError:
    categorical_options = {}

# HOME PAGE (FORM)

@app.route("/")
def home():
    feature_inputs = []

    for feature in top_features:
        if feature in categorical_options:
            feature_inputs.append({
                "name": feature,
                "type": "categorical",
                "options": categorical_options[feature]
            })
        elif feature in label_encoders and hasattr(label_encoders[feature], 'classes_'):
            options = label_encoders[feature].classes_
            feature_inputs.append({
                "name": feature,
                "type": "categorical",
                "options": options
            })
        else:
            feature_inputs.append({
                "name": feature,
                "type": "numeric"
            })

    return render_template("index.html", features=feature_inputs)


# SINGLE PREDICTION

@app.route("/predict", methods=["POST"])
def predict():
    input_data = {}

    for feature in top_features:
        value = request.form.get(feature)

        if feature in label_encoders and hasattr(label_encoders[feature], 'transform'):
            encoder = label_encoders[feature]
            value = encoder.transform([value])[0]
        elif feature in categorical_options:
            value = categorical_options[feature].index(value)
        else:
            value = float(value)

        input_data[feature] = value

    df = pd.DataFrame([input_data])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]
    result = "Likely to Downgrade" if prediction == 1 else "Normal"

    feature_inputs = []
    for feature in top_features:
        if feature in categorical_options:
            feature_inputs.append({
                "name": feature,
                "type": "categorical",
                "options": categorical_options[feature]
            })
        elif feature in label_encoders and hasattr(label_encoders[feature], 'classes_'):
            options = label_encoders[feature].classes_
            feature_inputs.append({
                "name": feature,
                "type": "categorical",
                "options": options
            })
        else:
            feature_inputs.append({
                "name": feature,
                "type": "numeric"
            })

    return render_template(
        "index.html",
        features=feature_inputs,
        prediction=result,
        probability=round(probability, 3)
    )


# BATCH PAGE

@app.route("/batch")
def batch():
    return render_template("batch.html")



# BATCH PREDICTION

@app.route("/batch_predict", methods=["POST"])
def batch_predict():

    file = request.files["file"]

    if file.filename.endswith(".csv"):
        df = pd.read_csv(file)
    else:
        df = pd.read_excel(file)

    df_model = df[top_features].copy()

    # Encode categorical
    for col in categorical_options:
        if col in df_model.columns:
            df_model[col] = df_model[col].map(lambda x: categorical_options[col].index(x))
    
    for col, encoder in label_encoders.items():
        if col in df_model.columns and hasattr(encoder, 'transform'):
            df_model[col] = encoder.transform(df_model[col])

    predictions = model.predict(df_model)
    probabilities = model.predict_proba(df_model)[:,1]

    df["Prediction"] = np.where(
        predictions == 1,
        "Likely to Downgrade",
        "Normal"
    )

    df["Risk_Probability"] = probabilities

    output = io.BytesIO()
    df.to_csv(output, index=False)
    output.seek(0)

    return send_file(
        output,
        mimetype="text/csv",
        as_attachment=True,
        download_name="customer_predictions.csv"
    )


# RUN APP

if __name__ == "__main__":
    app.run(debug=True)