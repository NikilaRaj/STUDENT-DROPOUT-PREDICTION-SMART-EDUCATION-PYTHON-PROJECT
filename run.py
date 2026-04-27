# Simple CLI for Student Dropout Prediction
import joblib
import sqlite3
import os
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

DB_NAME = 'education_system.db'
MODEL_PATH = 'mega_model.pkl'

# Create model if not exists
def train_model():
    print("🤖 Training AI Model...")
    np.random.seed(42)
    size = 2000
    X = pd.DataFrame({
        'attendance': np.random.randint(20, 100, size),
        'gpa': np.random.uniform(0.5, 4.0, size),
        'backlogs': np.random.randint(0, 10, size),
        'income': np.random.randint(1, 6, size),
        'study_hrs': np.random.randint(5, 50, size)
    })
    y = ((X['attendance'] < 60) | (X['gpa'] < 1.8) | (X['backlogs'] > 4)).astype(int)
    model = XGBClassifier().fit(X, y)
    joblib.dump(model, MODEL_PATH)
    print("✅ Model saved!")

# Initialize DB
def init_db():
    conn = sqlite3.connect(DB_NAME)
    conn.execute('''CREATE TABLE IF NOT EXISTS students 
        (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT, attendance INT, gpa REAL, 
         backlogs INT, income INT, study_hrs INT, risk_score INT, status TEXT)''')
    conn.close()

# Predict
def predict(attendance, gpa, backlogs, income, study_hrs):
    model = joblib.load(MODEL_PATH)
    data = [[attendance, gpa, backlogs, income, study_hrs]]
    prob = model.predict_proba(data)[0][1]
    return int(prob * 100)

# Main
if __name__ == '__main__':
    if not os.path.exists(MODEL_PATH):
        train_model()
    init_db()
    
    print("\n" + "="*50)
    print("🎓 EduGuard - Student Dropout Predictor")
    print("="*50)
    print("\nEnter student details to predict dropout risk:")
    
    name = input("Name: ")
    att = float(input("Attendance %: "))
    gpa = float(input("GPA: "))
    back = int(input("Backlogs: "))
    inc = int(input("Income (1=Low, 3=Mid, 5=High): "))
    study = int(input("Study hours/week: "))
    
    risk = predict(att, gpa, back, inc, study)
    status = "HIGH RISK" if risk > 50 else "LOW RISK"
    
    # Save
    conn = sqlite3.connect(DB_NAME)
    conn.execute('INSERT INTO students VALUES (?,?,?,?,?,?,?,?,?)',
                (None, name, att, gpa, back, inc, study, risk, status))
    conn.commit()
    conn.close()
    
    print(f"\n{'='*50}")
    print(f"📊 Result: {status}")
    print(f"   Risk Score: {risk}%")
    print(f"{'='*50}")