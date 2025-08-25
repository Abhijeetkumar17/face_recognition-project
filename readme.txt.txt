# Face Recognition using PCA

This project implements facial recognition using Principal Component Analysis (PCA) and supports classification using both ANN and KNN models.

## How to Run:

1. Train the Model
   python face_pca_recognition.py

   - This will train PCA, ANN and KNN models
   - It also saves model files (*.pkl) and generates KNN accuracy graph

2. Test an Image
   python predict_image.py

   - Provide image filename from `test_images/` folder
   - Choose classifier: ANN or KNN
   - Displays predicted person's name

## Requirements:
- Python 3.x
- opencv-python
- numpy
- scikit-learn
- matplotlib

Install via:
pip install opencv-python numpy scikit-learn matplotlib
