# Calorie Loss Predictor Web App

An interactive web application built with Python and Streamlit that estimates the number of calories burned during physical activity. This tool uses a machine learning model trained on user-provided biometrics and activity details to deliver real-time predictions through a user-friendly interface.

![Calorie Predictor App Screenshot](./images/Calorie_predictor_image.png)

## Features

- **Interactive UI:** Built with Streamlit, featuring intuitive sliders for numerical inputs (Age, Weight, Duration, Heart Rate) and dropdowns for categorical data (Gender, Activity Type).
- **Machine Learning Core:** Utilizes a `RandomForestRegressor` model from Scikit-learn to predict calorie expenditure based on input features.
- **Custom Feature Engineering:** Implements one-hot encoding to process categorical inputs like `Gender` and `Activity_Type`, making them compatible with the regression model.
- **Instant Feedback:** Delivers immediate calorie estimations upon clicking the "Predict" button, providing a seamless user experience.
- **Saved Model:** The trained model is saved using `joblib`, allowing the web app to load and use it for instant predictions without retraining.

## Tech Stack

- **Language:** Python
- **Web Framework:** Streamlit
- **Data Manipulation:** Pandas
- **Machine Learning:** Scikit-learn
- **Model Persistence:** Joblib

## How to Run Locally

1.  **Clone the repository:**
    ```bash
    # Make sure to replace with your actual repo URL
    git clone [https://github.com/YourUsername/calorie_predictor.git](https://github.com/YourUsername/calorie_predictor.git)
    cd calorie_predictor
    ```

2.  **Create and activate a virtual environment:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the required dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Train the Model (First-time setup):**
    The application requires the trained model file. Run the training script once to generate it.
    ```bash
    python src/model.py
    ```

5.  **Run the Streamlit app:**
    ```bash
    streamlit run app.py
    ```
    The application will open in your web browser.