from flask import Flask, render_template, request
import joblib
import os
import numpy as np

app = Flask(__name__, static_folder='static')


@app.route("/")
def index():
    return render_template('home.html')


@app.route('/result', methods=['POST'])
def result():
    try:
        # Collect form inputs
        age = int(request.form.get('age', 0))
        sex = int(request.form.get('sex', 0))
        cp = int(request.form.get('cp', 0))
        trestbps = float(request.form.get('trestbps', 0))
        chol = float(request.form.get('chol', 0))
        fbs = float(request.form.get('fbs', 0))
        restecg = float(request.form.get('restecg', 0))
        thalach = float(request.form.get('thalach', 0))
        exang = int(request.form.get('exang', 0))

        # Create feature array
        x = np.array([age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang]).reshape(1, -1)

        # Load scaler (saved with joblib)
        scaler_path = os.path.join(os.path.dirname(__file__), 'models/scaler.pkl')
        if not os.path.exists(scaler_path):
            return "Scaler not found. Please train and save the scaler."
        scaler = joblib.load('models/scaler.pkl')
        clf = joblib.load('models/rfc.sav')

        # Scale input
        x_scaled = scaler.transform(x)

        # Load model
        model_path = os.path.join(os.path.dirname(__file__), 'models/rfc.sav')
        if not os.path.exists(model_path):
            return "Model not found. Please train and save the model."
        clf = joblib.load(model_path)

        # Predict
        y = clf.predict(x_scaled)[0]  # Get scalar value from array

        # Render appropriate template
        if y == 0:
            return render_template('nodisease.html')
        else:
            return render_template('heartdisease.html', stage=int(y))

    except Exception as e:
        # Handle errors gracefully
        return f"Error: {str(e)}"


@app.route('/about')
def about():
    return render_template('about.html')


if __name__ == "__main__":
    app.run(debug=True)
