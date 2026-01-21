# Wine Cultivar Origin Prediction System - Model Development

# Import necessary libraries
import pandas as pd
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import warnings
warnings.filterwarnings('ignore')

# 1. Load the Wine Dataset
print("Loading Wine Dataset...")
wine_data = load_wine()
df = pd.DataFrame(data=wine_data.data, columns=wine_data.feature_names)
df['cultivar'] = wine_data.target

print(f"Dataset Shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())

# 2. Data Preprocessing

# Check for missing values
print(f"\nMissing Values:\n{df.isnull().sum()}")

# Feature Selection - Selecting 6 features as required
selected_features = [
    'alcohol',
    'malic_acid',
    'total_phenols',
    'flavanoids',
    'color_intensity',
    'proline'
]

print(f"\nSelected Features: {selected_features}")

# Prepare feature matrix and target variable
X = df[selected_features]
y = df['cultivar']

print(f"\nFeature Matrix Shape: {X.shape}")
print(f"Target Distribution:\n{y.value_counts()}")

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTraining Set Size: {X_train.shape[0]}")
print(f"Testing Set Size: {X_test.shape[0]}")

# Feature Scaling (Mandatory)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature scaling completed.")

# 3. Model Implementation - Random Forest Classifier
print("\n" + "="*50)
print("Training Random Forest Classifier...")
print("="*50)

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)

# 4. Train the Model
model.fit(X_train_scaled, y_train)
print("Model training completed!")

# 5. Model Evaluation
print("\n" + "="*50)
print("Model Evaluation")
print("="*50)

# Predictions
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

# Training Accuracy
train_accuracy = accuracy_score(y_train, y_train_pred)
print(f"\nTraining Accuracy: {train_accuracy:.4f}")

# Testing Accuracy
test_accuracy = accuracy_score(y_test, y_test_pred)
print(f"Testing Accuracy: {test_accuracy:.4f}")

# Classification Report
print("\nClassification Report (Test Set):")
print(classification_report(y_test, y_test_pred, 
                          target_names=['Cultivar 0', 'Cultivar 1', 'Cultivar 2']))

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_test_pred))

# Feature Importance
feature_importance = pd.DataFrame({
    'Feature': selected_features,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("\nFeature Importance:")
print(feature_importance)

# 6. Save the Model and Scaler
print("\n" + "="*50)
print("Saving Model and Scaler...")
print("="*50)

# Save the trained model
joblib.dump(model, 'wine_cultivar_model.pkl')
print("Model saved as: wine_cultivar_model.pkl")

# Save the scaler
joblib.dump(scaler, 'scaler.pkl')
print("Scaler saved as: scaler.pkl")

# Save feature names for later use
joblib.dump(selected_features, 'feature_names.pkl')
print("Feature names saved as: feature_names.pkl")

print("\n" + "="*50)
print("Model Development Completed Successfully!")
print("="*50)

# Test the saved model
print("\nTesting saved model with a sample prediction...")
loaded_model = joblib.load('wine_cultivar_model.pkl')
loaded_scaler = joblib.load('scaler.pkl')

# Sample test input
sample_input = X_test.iloc[0:1]
sample_scaled = loaded_scaler.transform(sample_input)
prediction = loaded_model.predict(sample_scaled)

print(f"Sample Input:\n{sample_input}")
print(f"Predicted Cultivar: {prediction[0]}")
print(f"Actual Cultivar: {y_test.iloc[0]}")