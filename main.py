import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load dataset
df = pd.read_excel("dataset/student_placement_dataset .xlsx")

# Handle missing values in numeric columns
numeric_columns = df.select_dtypes(include=["number"]).columns

for column in numeric_columns:
    df[column] = df[column].fillna(df[column].mean())

# Handle missing values in categorical columns
categorical_columns = df.select_dtypes(exclude=["number"]).columns

for column in categorical_columns:
    df[column] = df[column].fillna(df[column].mode()[0])

# Remove Student ID
df = df.drop("Student_ID", axis=1)

# Encode categorical columns
# Encode categorical columns and save encoders
encoders = {}

for column in df.select_dtypes(include=["object", "string"]).columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column].astype(str))
    encoders[column] = encoder

# Separate features and target
X = df.drop("Placement_Status", axis=1)
y = df["Placement_Status"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Create Random Forest model
model = RandomForestClassifier(
    n_estimators=200,
    random_state=42
)

# Train model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate model
print("Random Forest Model Training Completed!")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Save the trained model
import joblib

joblib.dump(model, "placement_model.pkl")
print("\nModel saved successfully!")

# Save categorical encoders
joblib.dump(encoders, "encoders.pkl")
print("Encoders saved successfully!")