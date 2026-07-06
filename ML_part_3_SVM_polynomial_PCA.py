from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report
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

# Apply PCA for dimensionality reduction
pca = PCA(n_components=12)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# Initialize the SVM with polynomial kernel
svm_model_poly = SVC(kernel='poly', degree=3, C=100, gamma='auto')

# Define StratifiedKFold for stratified cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Perform cross-validation with the SVM model using StratifiedKFold
cross_val_scores_poly = cross_val_score(svm_model_poly, X_train_pca, y_train, cv=cv)
print("Cross-validation accuracy for polynomial kernel SVM:", cross_val_scores_poly.mean())

# Train the SVM model on the full training set
svm_model_poly.fit(X_train_pca, y_train)

# Test set accuracy
test_accuracy_poly = svm_model_poly.score(X_test_pca, y_test)
print("Test set accuracy for polynomial kernel SVM:", test_accuracy_poly)

# Classification report
y_pred_poly = svm_model_poly.predict(X_test_pca)
print("\nClassification Report for Polynomial Kernel SVM:\n", classification_report(y_test, y_pred_poly))
