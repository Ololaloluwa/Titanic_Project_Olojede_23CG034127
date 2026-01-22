from flask import Flask, render_template, request
import joblib
import pandas as pd
import numpy as np
import os

app = Flask(__name__)

# Load the model
MODEL_PATH = 'model/titanic_survival_model.pkl'
model = None

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
    else:
        print(f"Error: Model file not found at {MODEL_PATH}")
except Exception as e:
    print(f"Error loading model: {e}")

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction_text = ""
    if request.method == 'POST':
        try:
            # Get data from form
            pclass = int(request.form['pclass'])
            sex = request.form['sex']
            age = float(request.form['age'])
            fare = float(request.form['fare'])
            embarked = request.form['embarked']

            # Preprocessing
            sex_encoded = 1 if sex == 'female' else 0
            embarked_mapping = {'S': 0, 'C': 1, 'Q': 2}
            embarked_encoded = embarked_mapping.get(embarked, 0) # Default to S if not found

            # Create input array (must match training feature order: Pclass, Sex, Age, Fare, Embarked)
            input_features = pd.DataFrame([[pclass, sex_encoded, age, fare, embarked_encoded]], 
                                          columns=['Pclass', 'Sex', 'Age', 'Fare', 'Embarked'])

            # Make prediction
            if model:
                prediction = model.predict(input_features)[0]
                prediction_text = "Survived" if prediction == 1 else "Did Not Survive"
            else:
                prediction_text = "Model not loaded"

        except Exception as e:
            prediction_text = f"Error: {str(e)}"

    return render_template('index.html', prediction_text=prediction_text)

if __name__ == "__main__":
    app.run(debug=True)
