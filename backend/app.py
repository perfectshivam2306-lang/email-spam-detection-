# backend/app.py
from flask_cors import CORS
from flask import Flask, request, jsonify
import pickle

app = Flask(__name__)
CORS(app)
# Load trained model & vectorizer
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

@app.route("/")
def home():
    return "✅ Spam Detection API is running..."

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        # Check input
        if "message" not in data:
            return jsonify({"error": "No message provided"}), 400

        message = data["message"]

        # Transform input
        transformed = vectorizer.transform([message])

        # Predict
        prediction = model.predict(transformed)[0]
        probability = model.predict_proba(transformed)[0]

        # Output formatting
        result = "Spam" if prediction == 1 else "Not Spam"
        confidence = round(max(probability) * 100, 2)

        return jsonify({
            "prediction": result,
            "confidence": f"{confidence}%"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


# Optional: Handle GET request for testing in browser
@app.route("/predict", methods=["GET"])
def predict_get():
    return jsonify({
        "message": "Send POST request with JSON: { 'message': 'your text' }"
    })


if __name__ == "__main__":
    app.run(debug=True)