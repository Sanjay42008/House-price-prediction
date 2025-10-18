import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import numpy as np
import joblib
import os

# --- Configuration ---
TRAIN_DATA_PATH = 'train.csv'
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, 'house_price_model.joblib')
MODEL_COMPONENTS_PATH = os.path.join(MODEL_DIR, 'model_components.joblib')

# Create model directory if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)


# --- 1. Data Loading and Preprocessing ---
print("Loading and preprocessing data...")

# Load the training data
df = pd.read_csv(TRAIN_DATA_PATH)

# Drop the Id column as it is not a feature
df = df.drop('Id', axis=1)

# Convert binary categorical variables ('yes'/'no') to integers (1/0)
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
for col in binary_cols:
    df[col] = df[col].map({'yes': 1, 'no': 0})

# Apply one-hot encoding to the 'furnishingstatus' column
df = pd.get_dummies(df, columns=['furnishingstatus'], drop_first=True, dtype=int)


# --- 2. Feature and Target Separation ---

# Define the feature set (X) and the target variable (y)
X = df.drop('price', axis=1)
y = df['price']

# Store the column order, which is crucial for inference
train_columns = X.columns.tolist()


# --- 3. Model Training ---

print("Training the Random Forest Regressor model...")

# Initialize the model with good default parameters
# n_estimators: number of trees in the forest
# random_state: ensures reproducibility
model = RandomForestRegressor(n_estimators=100, random_state=42, min_samples_split=5, oob_score=True)

# Train the model on the entire dataset
model.fit(X, y)


# --- 4. Model Evaluation (Optional, using Out-of-Bag score) ---

# The oob_score is an internal cross-validation method of Random Forest
print(f"Model training complete.")
if hasattr(model, 'oob_score_') and model.oob_score_:
    print(f"Model R^2 Score (Out-of-Bag): {model.oob_score_:.4f}")


# --- 5. Saving the Model and Components ---

print("Saving the model and preprocessing components...")

# Save the trained model to a file
joblib.dump(model, MODEL_PATH)

# Save the list of training columns
joblib.dump({'train_columns': train_columns}, MODEL_COMPONENTS_PATH)

print(f"Model and components successfully saved to the '{MODEL_DIR}' directory.")
print("Training script finished.")