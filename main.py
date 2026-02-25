from flask import Flask, render_template, request
import pickle
import numpy as np
import sqlite3

app = Flask(__name__, template_folder="templates", static_folder="static")

# Load the model
MODEL_PATH = "diabetes_decision_model.pkl"
with open(MODEL_PATH, "rb") as file:
    model_data = pickle.load(file)
    model = model_data["model"]  # Ensure we load the model correctly



@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "POST":
        try:
            # Collecting the form inputs (all 8 fields)
            pregnancies = float(request.form.get("pregnancies"))
            glucose = float(request.form.get("glucose"))
            blood_pressure = float(request.form.get("bloodPressure"))
            skin_thickness = float(request.form.get("skinThickness"))
            insulin = float(request.form.get("insulin"))
            bmi = float(request.form.get("bmi"))
            diabetes_pedigree_function = float(request.form.get("diabetesPedigreeFunction"))
            age = float(request.form.get("age"))

            # Construct the input array in the correct order
            input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                                    insulin, bmi, diabetes_pedigree_function, age]])
            
            # Use the model to make a prediction
            prediction = model.predict(input_data)
            prediction_text = "Diabetic 🩺" if prediction[0] == 1 else "Non-Diabetic ✅"

            # Render the predict.html page with the prediction result
            return render_template("predict.html", prediction_text=prediction_text)
        except Exception as e:
            return render_template("predict.html", prediction_text=f"Error: {str(e)}")

    return render_template("predict.html")

@app.route("/article", methods=["GET", "POST"])
def article():
    return render_template("article.html")

if __name__ == "__main__":
    app.run(debug=True)
