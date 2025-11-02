from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)
model = joblib.load('anomaly_detector_full.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()

    # Convert JSON input to DataFrame
    df = pd.DataFrame([data])

    # Ensure all expected columns exist (even if missing)
    expected_cols = model.named_steps['preprocessor'].feature_names_in_
    for col in expected_cols:
        if col not in df.columns:
            df[col] = 0  # or a sensible default value

    # Reorder columns to match training
    df = df[expected_cols]

    # Predict
    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]

    label = "Anomaly" if pred == 1 else "Normal"

    return jsonify({
        "prediction": label,
        "probability": round(float(prob), 3)
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5001)

