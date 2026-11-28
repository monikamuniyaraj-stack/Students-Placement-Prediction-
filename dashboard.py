
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import io

# Page Configuration
st.set_page_config(
    page_title="Student Placement Prediction",
    page_icon="🎓",
    layout="wide"
)

ADMIN_USERNAME = "admin"
ADMIN_PASSWORD = "admin123"

st.title("🎓 Student Placement Prediction System")

# Admin Login
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.subheader("Admin Login")

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if st.button("Login"):
        if username == ADMIN_USERNAME and password == ADMIN_PASSWORD:
            st.session_state.logged_in = True
            st.success("Login Successful!")
            st.rerun()
        else:
            st.error("Invalid Username or Password")

else:

    st.sidebar.title("Admin Menu")

    menu = st.sidebar.selectbox(
        "Select Option",
        [
            "Dashboard",
            "Student Records",
            "Placement Statistics",
            "Prediction"
        ]
    )

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.rerun()

    # Load Dataset
    df = pd.read_excel("dataset/student_placement_dataset .xlsx")

    # --------------------------------
    # 1. ADMIN DASHBOARD
    # --------------------------------

    if menu == "Dashboard":

        st.header("Admin Dashboard")
        st.success("Welcome, Admin!")

        total_students = len(df)
        placed_students = (
            df["Placement_Status"] == "Placed"
        ).sum()

        not_placed = total_students - placed_students

        col1, col2, col3 = st.columns(3)

        col1.metric("Total Students", total_students)
        col2.metric("Placed Students", placed_students)
        col3.metric("Not Placed Students", not_placed)

        st.subheader("Placement Overview")

        placement_counts = df["Placement_Status"].value_counts()

        fig, ax = plt.subplots()
        placement_counts.plot(kind="bar", ax=ax)

        ax.set_xlabel("Placement Status")
        ax.set_ylabel("Number of Students")

        st.pyplot(fig)
        plt.close(fig)

    # --------------------------------
    # 2. STUDENT RECORDS WITH SEARCH
    # --------------------------------

    elif menu == "Student Records":

        st.header("Student Records")

        # Search by Student ID
        search_id = st.text_input("Search by Student ID")

        # Filter by Branch
        branches = (
            ["All"] +
            sorted(df["Branch"].dropna().unique().tolist())
        )

        selected_branch = st.selectbox(
            "Filter by Branch",
            branches
        )

        # Filter by Placement Status
        statuses = (
            ["All"] +
            sorted(
                df["Placement_Status"].dropna().unique().tolist()
            )
        )

        selected_status = st.selectbox(
            "Filter by Placement Status",
            statuses
        )

        # Apply Filters
        filtered_df = df.copy()

        if search_id:
            filtered_df = filtered_df[
                filtered_df["Student_ID"].astype(str).str.contains(
                    search_id,
                    case=False,
                    na=False
                )
            ]

        if selected_branch != "All":
            filtered_df = filtered_df[
                filtered_df["Branch"] == selected_branch
            ]

        if selected_status != "All":
            filtered_df = filtered_df[
                filtered_df["Placement_Status"] == selected_status
            ]

        # Display Records
        st.subheader("Filtered Student Records")

        st.dataframe(
            filtered_df,
            use_container_width=True
        )

        st.write(
            "Total Matching Records:",
            len(filtered_df)
        )

        # Download Filtered Records
        output = io.BytesIO()

        filtered_df.to_excel(
            output,
            index=False,
            engine="openpyxl"
        )

        st.download_button(
            label="Download Filtered Records (Excel)",
            data=output.getvalue(),
            file_name="Student_Records.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

    # --------------------------------
    # 3. PLACEMENT STATISTICS
    # --------------------------------

    elif menu == "Placement Statistics":

        st.header("Placement Statistics")

        placement_counts = df["Placement_Status"].value_counts()

        st.subheader("Placement Distribution")

        fig, ax = plt.subplots()

        placement_counts.plot(
            kind="pie",
            autopct="%1.1f%%",
            ax=ax
        )

        ax.set_ylabel("")

        st.pyplot(fig)
        plt.close(fig)

        st.subheader("Branch-wise Placement")

        branch_data = pd.crosstab(
            df["Branch"],
            df["Placement_Status"]
        )

        st.bar_chart(branch_data)

    # --------------------------------
    # 4. STUDENT PLACEMENT PREDICTION
    # --------------------------------

    elif menu == "Prediction":

        st.header("Student Placement Prediction")

        model = joblib.load("placement_model.pkl")
        encoders = joblib.load("encoders.pkl")

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=40,
            value=21
        )

        branch = st.selectbox(
            "Branch",
            sorted(df["Branch"].dropna().unique())
        )

        tenth = st.number_input(
            "10th Percentage",
            0.0, 100.0, 80.0
        )

        twelfth = st.number_input(
            "12th Percentage",
            0.0, 100.0, 80.0
        )

        cgpa = st.number_input(
            "CGPA",
            0.0, 10.0, 8.0
        )

        backlogs = st.number_input(
            "Backlogs",
            0, 20, 0
        )

        attendance = st.number_input(
            "Attendance Percentage",
            0.0, 100.0, 85.0
        )

        internship = st.selectbox(
            "Internship",
            ["Yes", "No"]
        )

        internship_months = st.number_input(
            "Internship Months",
            0, 24, 0
        )

        technical_skills = st.number_input(
            "Technical Skills Score",
            0, 100, 70
        )

        coding_score = st.number_input(
            "Coding Score",
            0, 100, 70
        )

        communication_score = st.number_input(
            "Communication Score",
            0, 100, 70
        )

        aptitude_score = st.number_input(
            "Aptitude Score",
            0, 100, 70
        )

        projects = st.number_input(
            "Projects Count",
            0, 20, 1
        )

        certifications = st.number_input(
            "Certifications Count",
            0, 20, 0
        )

        extracurricular = st.selectbox(
            "Extracurricular",
            ["Yes", "No"]
        )

        placement_training = st.selectbox(
            "Placement Training",
            ["Yes", "No"]
        )

        if st.button("Predict Placement"):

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

            # Encode categorical values
            for column, encoder in encoders.items():

                if column in student.columns:

                    value = student[column].astype(str)

                    if not value.isin(encoder.classes_).all():

                        st.error(
                            f"Unknown category for {column}. "
                            f"Accepted values: {list(encoder.classes_)}"
                        )

                        st.stop()

                    student[column] = encoder.transform(value)

            # Make Prediction
            prediction = model.predict(student)

            if prediction[0] == 1:

                st.success(
                    "Student is likely to be PLACED!"
                )

            else:

                st.warning(
                    "Student is likely to be NOT PLACED."
                )
