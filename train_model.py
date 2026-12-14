
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# Load student dataset
data = pd.read_csv("student_data.csv")

# Select input features
X = data[["Hours_Studied", "Attendance",
          "Previous_Score", "Sleep_Hours"]]

# Select output
y = data["Final_Result"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create Machine Learning model
model = DecisionTreeClassifier(random_state=42)

# Train the model
model.fit(X_train, y_train)

# Predict results
predictions = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, predictions)

print("Student Performance Prediction System")
print("Model trained successfully!")
print("Accuracy:", accuracy * 100, "%")



# Predict a new student's performance

print("\n--- Student Result Prediction ---")

hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance percentage: "))
previous = float(input("Enter previous score: "))
sleep = float(input("Enter sleep hours: "))

new_student = [[hours, attendance, previous, sleep]]

result = model.predict(new_student)

print("Predicted Student Result:", result[0])
