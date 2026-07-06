from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import pandas as pd

# Load the dataset
df = pd.read_csv("features_dataset.csv")

# Separate features and target
X = df.drop(columns=['Image_Name', 'Shape'])
y = df['Shape']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Initialize and train the SVM with polynomial kernel
svm_model_poly = SVC(kernel='poly', degree=3, C=100, gamma='auto')  # degree=3 for cubic polynomial kernel
svm_model_poly.fit(X_train, y_train)

# Evaluate with cross-validation
cross_val_scores_poly = cross_val_score(svm_model_poly, X_train, y_train, cv=5)
print("Cross-validation accuracy for polynomial kernel SVM:", cross_val_scores_poly.mean())

# Test set accuracy
test_accuracy_poly = svm_model_poly.score(X_test, y_test)
print("Test set accuracy for polynomial kernel SVM:", test_accuracy_poly)
