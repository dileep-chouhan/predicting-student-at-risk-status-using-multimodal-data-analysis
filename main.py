import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
# --- 1. Synthetic Data Generation ---
np.random.seed(42)  # for reproducibility
num_students = 200
data = {
    'GPA': np.random.uniform(0, 4, num_students),
    'Attendance': np.random.randint(0, 100, num_students),  # Percentage
    'Homework_Completion': np.random.randint(0, 100, num_students), # Percentage
    'Extracurricular_Activities': np.random.randint(0, 5, num_students), # Number of activities
    'Parent_Involvement': np.random.randint(0, 10, num_students), # Scale of 0-10
    'At_Risk': np.random.randint(0, 2, num_students) # 0: Not at risk, 1: At risk
}
df = pd.DataFrame(data)
# --- 2. Data Cleaning and Feature Engineering ---
# (In a real-world scenario, this would involve handling missing values, outliers, etc.)
# For this example, data is already clean.
# --- 3. Exploratory Data Analysis (EDA) ---
plt.figure(figsize=(10, 6))
sns.histplot(df['GPA'], kde=True)
plt.title('Distribution of GPA')
plt.xlabel('GPA')
plt.ylabel('Frequency')
plt.savefig('gpa_distribution.png')
print("Plot saved to gpa_distribution.png")
plt.figure(figsize=(10, 6))
sns.scatterplot(x='GPA', y='Attendance', hue='At_Risk', data=df)
plt.title('GPA vs. Attendance')
plt.xlabel('GPA')
plt.ylabel('Attendance')
plt.savefig('gpa_attendance.png')
print("Plot saved to gpa_attendance.png")
# --- 4. Predictive Modeling ---
X = df.drop('At_Risk', axis=1)
y = df['At_Risk']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LogisticRegression(max_iter=1000) # Increased max_iter to ensure convergence
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy}")
print(classification_report(y_test, y_pred))
# --- 5. Model Evaluation and Refinement ---
# (In a real-world scenario, this would involve more sophisticated evaluation metrics,
# hyperparameter tuning, and potentially exploring other models.)