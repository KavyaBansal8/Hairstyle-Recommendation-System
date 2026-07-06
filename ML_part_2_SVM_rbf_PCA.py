from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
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
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Define PCA with 99.9% explained variance
pca = PCA(n_components=0.999)
X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

# Define the SVM model with an RBF kernel
svm_rbf = SVC(kernel='rbf')

# Use StratifiedKFold for stratified cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Use GridSearchCV to find the best parameters for C and gamma, with StratifiedKFold
param_grid = {
    'C': [0.1, 1, 10, 100],
    'gamma': [0.001, 0.01, 0.1, 1]
}

grid_search = GridSearchCV(svm_rbf, param_grid, cv=cv)
grid_search.fit(X_train_pca, y_train)

# Best parameters and cross-validation score
print("Best parameters from grid search:", grid_search.best_params_)
print("Best cross-validation accuracy:", grid_search.best_score_)

# Train final model with best parameters
svm_rbf_best = grid_search.best_estimator_

# Test set accuracy
test_accuracy = svm_rbf_best.score(X_test_pca, y_test)
print("Test set accuracy with PCA and RBF kernel:", test_accuracy)

# Classification report
y_pred = svm_rbf_best.predict(X_test_pca)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
