import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load dataset
data = pd.read_csv("titanic.csv")

# Select useful columns
data = data[['Pclass', 'Sex', 'Age', 'Fare', 'SibSp', 'Parch', 'Survived']]

# Handle missing values
data['Age'] = data['Age'].fillna(data['Age'].median())

# Convert Male/Female to numbers
encoder = LabelEncoder()
data['Sex'] = encoder.fit_transform(data['Sex'])

# Features and target
X = data.drop('Survived', axis=1)
y = data['Survived']

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train AdaBoost model
model = AdaBoostClassifier(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))