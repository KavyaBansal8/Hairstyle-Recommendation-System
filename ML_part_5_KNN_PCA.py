from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report
from sklearn.decomposition import PCA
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
pca = PCA(n_components=0.95)  # Keep 95% of the variance
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# Initialize the KNN classifier
knn_model = KNeighborsClassifier(n_neighbors=5)

# Set up StratifiedKFold cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Cross-validation scores on PCA transformed data
cross_val_scores = cross_val_score(knn_model, X_train_pca, y_train, cv=cv)
print("\nCross-validation accuracy:", cross_val_scores.mean())

# Fit the model on the full training data after cross-validation
knn_model.fit(X_train_pca, y_train)

# Test set accuracy
test_accuracy = knn_model.score(X_test_pca, y_test)
print("Test set accuracy:", test_accuracy)

# Classification report
y_pred = knn_model.predict(X_test_pca)
print("\nClassification Report:\n", classification_report(y_test, y_pred))
