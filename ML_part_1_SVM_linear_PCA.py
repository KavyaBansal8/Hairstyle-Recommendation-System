from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import pandas as pd

# Load the dataset
df = pd.read_csv("features_dataset.csv")

# Separate features and target
X = df.drop(columns=['Image_Name', 'Shape'])
y = df['Shape']

# Split into training and test sets with stratification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Define the pipeline with StandardScaler, PCA, and SVM
pipeline = Pipeline([
    ('scaler', StandardScaler()),         # StandardScaler for feature scaling
    ('pca', PCA(n_components=12)),        # Apply PCA to reduce the features
    ('svm', SVC(kernel='linear', C=100))  # Apply the SVM classifier
])

# Define StratifiedKFold for stratified cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Perform cross-validation with the pipeline and StratifiedKFold
cross_val_scores = cross_val_score(pipeline, X_train, y_train, cv=cv)
print("\nCross-validation accuracy:", cross_val_scores.mean())

# Fit the model on the entire training data and evaluate on the test set
pipeline.fit(X_train, y_train)

# Test set accuracy
test_accuracy = pipeline.score(X_test, y_test)
print("Test set accuracy:", test_accuracy)

# Classification report
y_pred = pipeline.predict(X_test)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
