from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
import pandas as pd
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Load the dataset
df = pd.read_csv("features_dataset.csv")

# Separate features and target
X = df.drop(columns=['Image_Name', 'Shape'])
y = df['Shape']

# Split into training and test sets with stratification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

'''# Check the distribution in the training and test sets
print("Training set class distribution:\n", y_train.value_counts(normalize=True))
print("\nTest set class distribution:\n", y_test.value_counts(normalize=True))'''

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Apply PCA for dimensionality reduction (explaining 95% of variance, reduce to 12 components)
pca = PCA(n_components=12)
X_train_pca = pca.fit_transform(X_train)
X_test_pca = pca.transform(X_test)

# Initialize and train Random Forest model with best hyperparameters
rf_best = RandomForestClassifier(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=1,
    class_weight='balanced',
    random_state=42
)

# Perform Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cross_val_scores_rf = cross_val_score(rf_best, X_train_pca, y_train, cv=cv)

print("Cross-validation accuracy for Random Forest:", cross_val_scores_rf.mean())

# Train the model
rf_best.fit(X_train_pca, y_train)

# Test set accuracy
y_pred_rf_best = rf_best.predict(X_test_pca)
test_accuracy_rf_best = accuracy_score(y_test, y_pred_rf_best)
print("Test set accuracy with optimized Random Forest:", test_accuracy_rf_best)

# Classification report
print("Classification report for optimized Random Forest:\n", classification_report(y_test, y_pred_rf_best))

'''# Confusion matrix
conf_matrix_rf_best = confusion_matrix(y_test, y_pred_rf_best)
sns.heatmap(conf_matrix_rf_best, annot=True, cmap="Blues", fmt='g', xticklabels=rf_best.classes_, yticklabels=rf_best.classes_)
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.title("Optimized Confusion Matrix for Random Forest")
plt.show()'''
