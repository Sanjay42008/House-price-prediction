import pandas as pd
import joblib
import os

# --- Configuration ---
TEST_DATA_PATH = 'test.csv'
MODEL_DIR = 'models'
MODEL_PATH = os.path.join(MODEL_DIR, r"C:\Users\sarat\Computer_vision\House_prediction\models\final\house_price_model.joblib")
MODEL_COMPONENTS_PATH = os.path.join(MODEL_DIR, r"C:\Users\sarat\Computer_vision\House_prediction\models\final\model_components.joblib")
SUBMISSION_PATH = 'submission.csv'


# --- 1. Load Model and Preprocessing Components ---

print("Loading model and preprocessing components...")

# Check if model files exist
if not os.path.exists(MODEL_PATH) or not os.path.exists(MODEL_COMPONENTS_PATH):
    print("Error: Model files not found. Please run the training script (train.py) first.")
    exit()

# Load the trained model
model = joblib.load(MODEL_PATH)

# Load the training columns
model_components = joblib.load(MODEL_COMPONENTS_PATH)
train_columns = model_components['train_columns']


# --- 2. Load and Preprocess Test Data ---

print("Loading and preprocessing test data...")

# Load the test data
df_test = pd.read_csv(TEST_DATA_PATH)

# Keep the Id column for the submission file
test_ids = df_test['Id']

# Drop the Id column for prediction
df_test = df_test.drop('Id', axis=1)

# Apply the same preprocessing as in the training script
# Convert binary columns
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating', 'airconditioning', 'prefarea']
for col in binary_cols:
    df_test[col] = df_test[col].map({'yes': 1, 'no': 0})

# Apply one-hot encoding
df_test = pd.get_dummies(df_test, columns=['furnishingstatus'], drop_first=True, dtype=int)


# --- 3. Align Columns ---

# The test set might be missing some columns that were created during
# one-hot encoding of the training set. We must align them.
X_test = df_test.reindex(columns=train_columns, fill_value=0)

# Ensure the order of columns is identical to the training data
X_test = X_test[train_columns]


# --- 4. Make Predictions ---

print("Making predictions on the test set...")

predictions = model.predict(X_test)


# --- 5. Generate Submission File ---

print(f"Generating submission file at '{SUBMISSION_PATH}'...")

# Create the submission DataFrame
submission_df = pd.DataFrame({'Id': test_ids, 'price': predictions})

# Round predictions to make them cleaner (optional)
submission_df['price'] = submission_df['price'].round(2)

# Save the submission file without the DataFrame index
submission_df.to_csv(SUBMISSION_PATH, index=False)

print("Inference script finished successfully!")