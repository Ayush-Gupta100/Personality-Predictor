from flask import Flask, request, render_template, jsonify
import joblib
import numpy as np

app = Flask(__name__)
model = joblib.load("introvert_model.pkl")  # Load your trained model

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    features = [
        float(data["Time_spent_Alone"]),
        int(data["Stage_fear"]),
        float(data["Social_event_attendance"]),
        float(data["Going_outside"]),
        int(data["Drained_after_socializing"]),
        int(data["Friends_circle_size"]),
        float(data["Post_frequency"]),
    ]
    pred = model.predict([features])[0]
    ans=""
    if(pred==0):
        ans="Extrovert"
    if(pred==1):
        ans="Introvert"
    return jsonify({"Personality": ans})


if __name__ == "__main__":
    app.run(debug=True)
