# ===============================
# PCA + ML Project (Full Code)
# ===============================

# -------- Libraries --------
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# -------- Load Dataset --------
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target)

print("Dataset Shape:", X.shape)


# -------- Visualization (Before Processing) --------
plt.figure(figsize=(6,4))
sns.histplot(X.iloc[:, 0], kde=True)
plt.title("Feature Distribution Example")
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(X.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# -------- Pre-processing (Scaling) --------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# -------- Apply PCA --------
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Shape after PCA:", X_pca.shape)

plt.figure(figsize=(6,5))
sns.scatterplot(
    x=X_pca[:, 0],
    y=X_pca[:, 1],
    hue=y,
    palette="Set1"
)
plt.title("Data after PCA")
plt.show()


# -------- Train-Test Split --------
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y, test_size=0.2, random_state=42
)


# -------- ML Model (KNN) --------
model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)


# -------- Prediction --------
y_pred = model.predict(X_test)


# -------- Performance Evaluation --------
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# -------- Confusion Matrix --------
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()