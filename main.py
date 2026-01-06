from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app) # Required for your mobile app to connect

# Load the trained AI brain
model = joblib.load('hab_model.pkl')
le = joblib.load('label_encoder.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        month = int(data['month'])
        depth = float(data['depth'])
        loc_name = str(data['location_name']).strip().lower()

        # Match location to training data
        try:
            loc_encoded = le.transform([loc_name])[0]
        except:
            loc_encoded = -1 # New/Unknown location

        # ML Prediction
        prediction = model.predict(np.array([[month, loc_encoded, depth]]))[0]
        risk_label = "High Risk" if prediction == 1 else "Low Risk"
        
        print(f"📡 Request: {loc_name} | AI Result: {risk_label}")
        return jsonify({'risk_label': risk_label})
    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    # Listen on all network interfaces on port 5000
    app.run(host='0.0.0.0', port=5000, debug=True)