import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

# Define file paths
# Assuming the script is run from the project root or model directory, we need to handle paths carefully.
# We'll assume the script is in /model/ and data is in project root.
DATA_PATH = '../train.csv'
MODEL_PATH = 'titanic_survival_model.pkl'

def train_model():
    print("Loading dataset...")
    try:
        if os.path.exists(DATA_PATH):
            df = pd.read_csv(DATA_PATH)
        elif os.path.exists('train.csv'): # Fallback if running from root
            df = pd.read_csv('train.csv')
            global MODEL_PATH
            MODEL_PATH = 'model/titanic_survival_model.pkl'
        else:
            raise FileNotFoundError("train.csv not found")
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    # Feature Selection
    # Selected: Pclass, Sex, Age, Fare, Embarked
    features = ['Pclass', 'Sex', 'Age', 'Fare', 'Embarked']
    target = 'Survived'

    print(f"Selected features: {features}")
    
    # Preprocessing
    print("Preprocessing data...")
    X = df[features].copy()
    y = df[target]

    # Handling Missing Values
    # Age: Fill with median
    X['Age'] = X['Age'].fillna(X['Age'].median())
    
    # Embarked: Fill with mode
    X['Embarked'] = X['Embarked'].fillna(X['Embarked'].mode()[0])
    
    # Fare: Fill with median (just in case)
    X['Fare'] = X['Fare'].fillna(X['Fare'].median())

    # Encoding Categorical Variables
    # Sex: map 'male': 0, 'female': 1
    X['Sex'] = X['Sex'].map({'male': 0, 'female': 1})
    
    # Embarked: One-hot encoding or Label encoding? 
    # Let's use simple mapping for simplicity in the web app input
    # 'S', 'C', 'Q'. Let's map them to 0, 1, 2
    embarked_mapping = {'S': 0, 'C': 1, 'Q': 2}
    X['Embarked'] = X['Embarked'].map(embarked_mapping)

    # Check for any remaining NaNs
    if X.isnull().sum().any():
        print("Warning: Missing values still exist!")
        print(X.isnull().sum())

    # Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Model Training
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluation
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")

    # Save Model
    print(f"Saving model to {MODEL_PATH}...")
    joblib.dump(model, MODEL_PATH)
    print("Model saved successfully!")

    # Verify Reload
    print("Verifying model reload...")
    loaded_model = joblib.load(MODEL_PATH)
    sample_pred = loaded_model.predict(X_test.iloc[:5])
    print(f"Sample predictions from loaded model: {sample_pred}")

if __name__ == "__main__":
    train_model()
