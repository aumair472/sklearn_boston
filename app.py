from flask import Flask, request, jsonify, url_for, render_template
import numpy as np
import pickle

app = Flask(__name__)

# Load trained model and scaler
model = pickle.load(open("regmodel.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# Feature order (MUST match training order)
FEATURE_NAMES = [
    'CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX',
    'RM', 'AGE', 'DIS', 'RAD', 'TAX',
    'PTRATIO', 'B', 'LSTAT'
]


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = []

        # Get form values in correct order
        for feature in FEATURE_NAMES:
            value = float(request.form.get(feature))
            input_data.append(value)

        # Convert to numpy array
        input_array = np.array([input_data])

        # Scale input
        scaled_data = scaler.transform(input_array)

        # Predict
        prediction = model.predict(scaled_data)[0]

        # Prevent negative output
        prediction = max(prediction, 0)

        return render_template(
            "index.html",
            prediction_text=f"Predicted House Price: ${round(prediction, 2)}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text="Error: Please enter valid numeric values."
        )


# Optional API endpoint (JSON response)
@app.route("/predict_api", methods=["POST"])
def predict_api():
    try:
        data = request.json["data"]
        scaled_data = scaler.transform([data])
        prediction = model.predict(scaled_data)[0]
        prediction = max(prediction, 0)

        return jsonify({"prediction": round(float(prediction), 2)})

    except Exception as e:
        return jsonify({"error": "Invalid input"})


if __name__ == "__main__":
    app.run(debug=True)
