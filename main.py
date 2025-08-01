from flask import Flask, request, jsonify
import joblib
import numpy as np

app=Flask(__name__)
model=joblib.load('ac_model.pkl')

@app.route("/")
def home():
    return "AC project"

@app.route("/predict", methods=['POST'])
def predict():

    data = request.json
    temperature = data.get('temperature')
    humidity = data.get('humidity')
    print(temperature)
    print(humidity)

    if temperature is None or humidity is None:
        return jsonify({"error":"Missing temperature or humidity"}), 400

    # Ensure the input is in the correct format for prediction
    prediction = model.predict(np.array([[temperature, humidity]]))
    status="ON" if prediction[0] == 1 else "OFF"
    return jsonify({"ac_status": status})

if __name__ == "__main__":
    app.run( host="0.0.0.0",port=5000 ,debug=True)


