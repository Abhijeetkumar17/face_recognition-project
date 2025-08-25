import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

# --- CONFIGURATION ---
dataset_path = "dataset/faces"
image_size = (100, 100)
test_size = 0.4

# --- Load and preprocess images ---
def load_images(path):
    images, labels = [], []
    for person in sorted(os.listdir(path)):
        person_folder = os.path.join(path, person)
        if not os.path.isdir(person_folder):
            continue
        print(f"📥 Loading images for {person}...")
        for file in os.listdir(person_folder):
            file_path = os.path.join(person_folder, file)
            img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"⚠️ Failed to load {file_path}")
                continue
            img = cv2.resize(img, image_size)
            images.append(img.flatten())
            labels.append(person)
    return np.array(images), np.array(labels)

# --- Main Process ---
face_db, labels = load_images(dataset_path)
if face_db.size == 0:
    print("❌ No images found.")
    exit()

face_db = face_db / 255.0  # Normalize

# Accuracy vs k graph
accuracies = []
k_values = list(range(10, 101, 10))

for k in k_values:
    print(f"\n🔄 Training with k={k}")
    pca = PCA(n_components=k)
    face_pca = pca.fit_transform(face_db)

    X_train, X_test, y_train, y_test = train_test_split(face_pca, labels, test_size=test_size, random_state=42, stratify=labels)

    ann = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
    ann.fit(X_train, y_train)
    y_pred = ann.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    accuracies.append(acc)
    print(f"✅ Accuracy: {round(acc * 100, 2)}%")

# Save best PCA and ANN with highest accuracy
best_k = k_values[np.argmax(accuracies)]
print(f"\n🏆 Best k = {best_k} with accuracy = {round(max(accuracies) * 100, 2)}%")
pca_final = PCA(n_components=best_k)
face_pca_final = pca_final.fit_transform(face_db)
X_train, X_test, y_train, y_test = train_test_split(face_pca_final, labels, test_size=test_size, random_state=42, stratify=labels)
ann_final = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=42)
ann_final.fit(X_train, y_train)

joblib.dump(pca_final, "pca_model.pkl")
joblib.dump(ann_final, "ann_model.pkl")
print("💾 Saved best PCA and ANN models.")

# Plot graph
plt.figure(figsize=(10, 5))
plt.plot(k_values, [a * 100 for a in accuracies], marker='o')
plt.title("Accuracy vs. PCA Components (k)")
plt.xlabel("Number of PCA Components (k)")
plt.ylabel("Accuracy (%)")
plt.grid(True)
plt.show()

# Show first eigenface
plt.imshow(pca_final.components_[0].reshape(image_size), cmap='gray')
plt.title("First Eigenface (Best PCA)")
plt.axis('off')
plt.show()
