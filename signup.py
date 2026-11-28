import joblib
import pandas as pd

# Load trained model and encoders
model = joblib.load("placement_model.pkl")
encoders = joblib.load("encoders.pkl")

print("STUDENT PLACEMENT PREDICTION")
print("----------------------------")

# Get student details
gender = input("Enter Gender (Male/Female): ")
age = float(input("Enter Age: "))
branch = input("Enter Branch: ")
tenth = float(input("Enter 10th Percentage: "))
twelfth = float(input("Enter 12th Percentage: "))
cgpa = float(input("Enter CGPA: "))
backlogs = int(input("Enter Backlogs: "))
attendance = float(input("Enter Attendance Percentage: "))
internship = input("Internship (Yes/No): ")
internship_months = int(input("Enter Internship Months: "))
technical_skills = int(input("Enter Technical Skills Score: "))
coding_score = float(input("Enter Coding Score: "))
communication_score = float(input("Enter Communication Score: "))
aptitude_score = float(input("Enter Aptitude Score: "))
projects = int(input("Enter Projects Count: "))
certifications = int(input("Enter Certifications Count: "))
extracurricular = input("Extracurricular (Yes/No): ")
placement_training = input("Placement Training (Yes/No): ")

# Prepare student data
student = pd.DataFrame([{
    "Gender": gender,
    "Age": age,
    "Branch": branch,
    "10th_Percentage": tenth,
    "12th_Percentage": twelfth,
    "CGPA": cgpa,
    "Backlogs": backlogs,
    "Attendance_Percentage": attendance,
    "Internship": internship,
    "Internship_Months": internship_months,
    "Technical_Skills": technical_skills,
    "Coding_Score": coding_score,
    "Communication_Score": communication_score,
    "Aptitude_Score": aptitude_score,
    "Projects_Count": projects,
    "Certifications": certifications,
    "Extracurricular": extracurricular,
    "Placement_Training": placement_training
}])

# Apply the same encoders used during training

# Apply the same encoders used during training
for column, encoder in encoders.items():

    # Skip target column because it is not part of student input
    if column not in student.columns:
        continue

    value = student[column].astype(str)
    known_values = set(encoder.classes_)

    if not value.isin(known_values).all():
        raise ValueError(
            f"Unknown value '{value.iloc[0]}' for {column}. "
            f"Accepted values: {list(encoder.classes_)}"
        )

    student[column] = encoder.transform(value)

# Predict placement status
prediction = model.predict(student)

print("\nPrediction Result:")

if prediction[0] == 1:
    print("Student is likely to be PLACED.")
else:
    print("Student is likely to be NOT PLACED.")


