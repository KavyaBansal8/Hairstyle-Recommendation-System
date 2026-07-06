from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# Load the dataset
df = pd.read_csv("features_dataset.csv")

# Separate features and target
X = df.drop(columns=['Image_Name', 'Shape'])
y = df['Shape']

# Split into training and test sets with stratification
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Scale the features using StandardScaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize and train Random Forest model with fixed hyperparameters
rf_model_fixed = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=10,
    min_samples_leaf=1,
    random_state=42,
    class_weight='balanced'
)

# Train the model
rf_model_fixed.fit(X_train_scaled, y_train)

# Cross-validation scores
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cross_val_scores_rf = cross_val_score(rf_model_fixed, X_train_scaled, y_train, cv=cv)
print("Cross-validation accuracy for Random Forest:", cross_val_scores_rf.mean())

# Test set accuracy
y_pred_rf = rf_model_fixed.predict(X_test_scaled)
test_accuracy_rf = accuracy_score(y_test, y_pred_rf)
print("Test set accuracy for Random Forest:", test_accuracy_rf)

# Classification report
print("Classification report:\n", classification_report(y_test, y_pred_rf))

# Confusion matrix
conf_matrix_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(conf_matrix_rf, annot=True, cmap="Blues", fmt='g', xticklabels=rf_model_fixed.classes_, yticklabels=rf_model_fixed.classes_)
plt.xlabel("Predicted Labels")
plt.ylabel("True Labels")
plt.title("Confusion Matrix for Random Forest")
plt.show()
