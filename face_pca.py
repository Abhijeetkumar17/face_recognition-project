import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
import pickle

# --- Config ---
dataset_path = "dataset/faces"
image_size = (100, 100)
num_components = 50  # You can change this later

def load_images_and_labels(dataset_path, image_size):
    images = []
    labels = []

    for person_name in os.listdir(dataset_path):
        person_folder = os.path.join(dataset_path, person_name)
        if not os.path.isdir(person_folder):
            continue

        print(f"📥 Loading images for {person_name}...")
        for image_name in os.listdir(person_folder):
            image_path = os.path.join(person_folder, image_name)
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                print(f"⚠️ Failed to load: {image_path}")
                continue

            img_resized = cv2.resize(img, image_size)
            images.append(img_resized)
            labels.append(person_name)

    return images, labels

def main():
    images, labels = load_images_and_labels(dataset_path, image_size)

    if len(images) == 0:
        print("❌ No images found. Check dataset folder.")
        return

    # Flatten and normalize
    face_db = np.array([img.flatten() for img in images]) / 255.0
    labels_array = np.array(labels)

    # PCA
    pca = PCA(n_components=num_components)
    face_pca = pca.fit_transform(face_db)

    print(f"✅ Face DB shape: {face_db.shape}")
    print(f"✅ PCA shape: {face_pca.shape}")
    print(f"✅ Labels shape: {labels_array.shape}")

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(face_pca, labels_array, test_size=0.2, random_state=42)

    # Train KNN
    knn = KNeighborsClassifier(n_neighbors=3)
    knn.fit(X_train, y_train)

    # Evaluate
    y_pred = knn.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print("\n🎯 Classification Report:\n")
    print(classification_report(y_test, y_pred))
    print("✅ Accuracy:", round(accuracy * 100, 2), "%")

    # Save models
    with open("pca_model.pkl", "wb") as f:
        pickle.dump(pca, f)
    with open("knn_model.pkl", "wb") as f:
        pickle.dump(knn, f)

    print("💾 Models saved: pca_model.pkl, knn_model.pkl")

    # Show first eigenface
    plt.imshow(pca.components_[0].reshape(image_size), cmap='gray')
    plt.title("First Eigenface")
    plt.axis('off')
    plt.show()

if __name__ == "__main__":
    main()
