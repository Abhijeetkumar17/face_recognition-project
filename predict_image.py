import cv2
import joblib
import numpy as np
import os

image_size = (100, 100)
test_folder = "test_images"  # Folder where test images are stored

# Classifier choice
print("\nChoose classifier:")
print("1. ANN")
print("2. KNN")
choice = input("Enter choice (1 or 2): ").strip()

if choice == "1":
    model_file = "ann_model.pkl"
elif choice == "2":
    model_file = "knn_model.pkl"
else:
    print("❌ Invalid choice.")
    exit()

# Load PCA and model
pca = joblib.load("pca_model.pkl")
model = joblib.load(model_file)

# Get list of images in the test folder
image_files = [f for f in os.listdir(test_folder) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]

if not image_files:
    print(f"❌ No images found in folder '{test_folder}'.")
    exit()

print(f"\n🔎 Predicting on {len(image_files)} images in '{test_folder}' folder...\n")

for img_name in image_files:
    img_path = os.path.join(test_folder, img_name)
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

    if img is None:
        print(f"⚠ Failed to load image: {img_name}, skipping...")
        continue

    img = cv2.resize(img, image_size)
    img_flat = img.flatten().reshape(1, -1) / 255.0
    img_pca = pca.transform(img_flat)

    pred = model.predict(img_pca)[0]

    print(f"🖼 Image: {img_name} --> Predicted Person: {pred}")

    # Optional imposter warning only for ANN
    if choice == "1" and hasattr(model, "predict_proba"):
        proba = model.predict_proba(img_pca)
        confidence = np.max(proba)
        print(f"   Confidence: {round(confidence * 100, 2)}%")
        if confidence < 0.5:
            print("   ⚠️ This may be an imposter (low confidence).")

print("\n✅ Prediction complete for all images.")
