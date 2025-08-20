import pandas as pd
import numpy as np # <-- IMPORT NUMPY
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
import joblib

def train_and_evaluate_model():
    """
    This function handles the entire model training and evaluation process.
    """
    # 1. Load the dataset
    try:
        df = pd.read_csv('data/synthetic_calories.csv')
    except FileNotFoundError:
        print("Error: synthetic_calories.csv not found. Make sure it's in the 'data' folder.")
        return None

    # 2. Feature Engineering: One-Hot Encoding for categorical features
    df_processed = pd.get_dummies(df, columns=['Gender', 'Activity_Type'], drop_first=True)

    # 3. Define features (X) and target (y)
    X = df_processed.drop('Calories_Burned', axis=1)
    y = df_processed['Calories_Burned']

    # 4. Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 5. Initialize and train the RandomForestRegressor model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    print("Training the model...")
    model.fit(X_train, y_train)
    print("✅ Model training complete.")

    # 6. Evaluate the model
    y_pred = model.predict(X_test)
    # --- THIS IS THE CORRECTED LINE ---
    rmse = np.sqrt(mean_squared_error(y_test, y_pred)) 
    print(f"Model Performance (RMSE): {rmse:.2f} calories")

    # 7. Save the trained model and the columns to a file for later use
    model_data = {
        'model': model,
        'columns': X.columns.tolist() # Save column order
    }
    joblib.dump(model_data, 'src/calorie_predictor_model.pkl')
    print("💾 Model and columns saved to src/calorie_predictor_model.pkl")
    
    return model_data

# This block allows us to run this script directly to train the model
if __name__ == '__main__':
    train_and_evaluate_model()
