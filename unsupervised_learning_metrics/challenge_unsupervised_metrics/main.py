from sklearn.datasets import make_classification
from sklearn.ensemble import IsolationForest
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import (
    precision_score, recall_score, roc_auc_score,
    silhouette_score, davies_bouldin_score, calinski_harabasz_score
)
import numpy as np

# 1. Generate synthetic data with imbalance
X, y_true = make_classification(
    n_samples=1000, n_features=6, n_informative=4, n_redundant=0,
    weights=[0.95, 0.05], random_state=42
)

# --- ANOMALY DETECTION ---
model = IsolationForest(contamination=0.05, random_state=42)
y_pred = model.fit_predict(X)
y_pred = np.where(y_pred == -1, 1, 0)  # 1 = anomaly

precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
roc_auc = roc_auc_score(y_true, y_pred)

# --- PCA EVALUATION ---
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
X_reconstructed = pca.inverse_transform(X_pca)

explained_variance = np.sum(pca.explained_variance_ratio_)
reconstruction_error = np.mean(np.square(X - X_reconstructed))

# --- CLUSTERING ---
kmeans = KMeans(n_clusters=3, random_state=42)
labels = kmeans.fit_predict(X_pca)

inertia = kmeans.inertia_
silhouette = silhouette_score(X_pca, labels)
davies = davies_bouldin_score(X_pca, labels)
calinski = calinski_harabasz_score(X_pca, labels)

# --- PRINT RESULTS ---
print("Anomaly Detection:")
print(f"Precision: {precision:.2f}")
print(f"Recall: {recall:.2f}")
print(f"ROC–AUC: {roc_auc:.2f}\n")

print("PCA Evaluation:")
print(f"Explained Variance Ratio: {explained_variance:.2f}")
print(f"Reconstruction Error: {reconstruction_error:.2f}\n")

print("Clustering Evaluation:")
print(f"Inertia: {inertia:.2f}")
print(f"Silhouette Score: {silhouette:.2f}")
print(f"Davies–Bouldin: {davies:.2f}")
print(f"Calinski–Harabasz: {calinski:.2f}")