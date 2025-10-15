import time
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import numpy as np
from scipy.spatial.distance import euclidean

# Load IRIS
iris = load_iris()
X = iris.data
y = iris.target  # already encoded labels

# Load your centroids from Hadoop output
def load_centroids(file_path):
    centroids = []
    with open(file_path, 'r') as f:
        for line in f:
            point = list(map(float, line.strip().split(',')))
            centroids.append(point)
    return np.array(centroids)

centroids = load_centroids('/home/yugoslavia/kmeans_project/iter4.txt')

# Start timing
start = time.time()

# Predict labels: assign to nearest centroid
predicted_labels = []
for sample in X:
    distances = [euclidean(sample, c) for c in centroids]
    predicted_labels.append(np.argmin(distances))

end = time.time()
runtime = end - start

# Optional: Map predicted clusters to true labels (fixes label permutation issue)
from scipy.stats import mode
true_to_pred = {}
for i in range(3):
    cluster_labels = [y[j] for j in range(len(y)) if predicted_labels[j] == i]
    if cluster_labels:
        most_common = mode(cluster_labels, keepdims=False)[0]
        true_to_pred[i] = most_common

mapped_predictions = [true_to_pred[p] for p in predicted_labels]
accuracy = accuracy_score(y, mapped_predictions)

print(f"Accuracy: {accuracy*100:.2f}%")
print(f"Evaluation Runtime: {runtime:.4f} seconds")
