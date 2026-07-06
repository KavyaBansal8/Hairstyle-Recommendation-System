from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import pandas as pd

# Load the dataset
df = pd.read_csv("features_dataset.csv")

# Separate features and target
X = df.drop(columns=['Image_Name', 'Shape'])
y = df['Shape']

# Split into training and test sets with stratification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize the SVM with linear kernel
svm_model = SVC(kernel='linear', C=100)

# Define StratifiedKFold for stratified cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Perform cross-validation with the SVM model using StratifiedKFold
cross_val_scores = cross_val_score(svm_model, X_train, y_train, cv=cv)
print("\nCross-validation accuracy:", cross_val_scores.mean())

# Train the SVM model on the full training set
svm_model.fit(X_train, y_train)

# Test set accuracy
test_accuracy = svm_model.score(X_test, y_test)
print("Test set accuracy:", test_accuracy)
