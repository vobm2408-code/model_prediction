import pickle
import pandas as pd
import sys

# Load pretrained model using pickle
with open("house_price_model.pkl", "rb") as file:
    model_data = pickle.load(file)

# Extract model components
model = model_data["model"]
encoders = model_data["label_encoders"]
features = model_data["feature_columns"]

# Read input CSV
data = pd.read_csv(sys.stdin)

# Create a copy for preprocessing
X = data.copy()

# Encode categorical columns
categorical_columns = [
    "property_type",
    "location",
    "city",
    "purpose"
]

for col in categorical_columns:
    if col in encoders:
        X[col] = encoders[col].transform(
            X[col].astype(str)
        )

# Arrange columns in training order
X = X[features]

# Generate predictions
predictions = model.predict(X)

# Add predictions to original data
data["Predicted_Price_PKR"] = predictions.round(2)

# Display results
print(data.to_csv(index=False), end="")
