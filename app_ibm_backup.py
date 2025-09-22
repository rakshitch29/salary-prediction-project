from flask import Flask, request, render_template
import requests

app = Flask(__name__)

# IBM Cloud credentials
API_KEY = "DsJyehXRMI3EEHxjhYw7TnIlAnLKH-hR7QjyvWR1cXI8"
DEPLOYMENT_URL = "https://au-syd.ml.cloud.ibm.com/ml/v4/deployments/b74d6a70-5281-4a32-a733-6fb6b70a5edc/predictions?version=2021-05-01"

def get_ibm_token(api_key):
    token_response = requests.post(
        'https://iam.cloud.ibm.com/identity/token',
        data={"apikey": api_key, "grant_type": 'urn:ibm:params:oauth:grant-type:apikey'}
    )
    return token_response.json()["access_token"]

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    job_title = request.form['job_title']
    company_name = request.form['company_name']
    location = request.form['location']
    sector = request.form['sector']
    min_salary = float(request.form['min_salary'])
    max_salary = float(request.form['max_salary'])
    age = int(request.form['age'])
    education = request.form['education']
    experience = float(request.form['experience'])

    payload = {
        "input_data": [{
            "fields": ["Job Title", "Company Name", "Location", "Sector", "min_salary", "max_salary", "age", "education", "experience"],
            "values": [[job_title, company_name, location, sector, min_salary, max_salary, age, education, experience]]
        }]
    }

    try:
        token = get_ibm_token(API_KEY)
        headers = {'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token}
        response = requests.post(DEPLOYMENT_URL, json=payload, headers=headers)

        if response.status_code == 200:
            prediction = response.json()['predictions'][0]['values'][0][0]
            return render_template("index.html", prediction_text=f"Predicted Salary: ${round(prediction, 2)}K")
        else:
            return render_template("index.html", prediction_text=f"Error: {response.status_code} - {response.text}")
    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == '__main__':
    app.run(debug=True)

