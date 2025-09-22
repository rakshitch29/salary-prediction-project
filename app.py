
from flask import Flask, request, render_template
import joblib
import os
import numpy as np

app = Flask(__name__)

BASE_DIR = os.path.dirname(__file__)
MODEL_FILE = os.path.join(BASE_DIR, "salary_model.pkl")

# Load model
data = joblib.load(MODEL_FILE)
model = data['model']
features = data['features']
edu_map = data['edu_map']

@app.route('/', methods=['GET'])
def home():
    return render_template('index.html', prediction_text=None)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Read input values from form
        min_salary = float(request.form.get('min_salary', 0))
        max_salary = float(request.form.get('max_salary', 0))
        age = float(request.form.get('age', 0))
        experience = float(request.form.get('experience', 0))
        education = request.form.get('education', 'Bachelors')
        education_num = edu_map.get(education, 0)

        x = np.array([[min_salary, max_salary, age, experience, education_num]])
        pred = model.predict(x)[0]
        return render_template('index.html', prediction_text=f"Predicted Average Salary: ${round(pred,2)}K")
    except Exception as e:
        return render_template('index.html', prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)
