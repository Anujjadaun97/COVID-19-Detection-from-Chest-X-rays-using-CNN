📌 **Project Overview**

Goal: Classify chest X-ray images into COVID-19 positive or normal.

Dataset: [COVID-19 Radiography Database](https://www.kaggle.com/datasets/pranavraikokte/covid19-image-dataset) (sourced from Kaggle).

Approach:

Data Loading & Exploration – Inspect dataset, visualize class distribution, show sample images.

Preprocessing – Normalization, label encoding, train/validation/test split.

Modeling

Model 1: Basic CNN

Model 2: Transfer Learning (VGG16, ResNet50)

Model 3: Transfer Learning + Data Augmentation

Evaluation – Accuracy, loss curves, confusion matrix, classification report, ROC-AUC.

Class Imbalance Handling – Class weights and augmentation.

Hyperparameter Tuning – Using Keras Tuner.

Model Comparison – Compare metrics across all models.

Deployment – Streamlit web app for predictions.

📂 **Repository Structure**

bash
Copy
Edit
.

├── [COVID-19 Radiography Database](https://www.kaggle.com/datasets/pranavraikokte/covid19-image-dataset)   # Main notebook

├── [app.py](https://github.com/Anujjadaun97/COVID-19-Detection-from-Chest-X-rays-using-CNN/blob/main/app.py)                                                 # Streamlit app

⚙️ **Installation**

Clone the repository

bash
Copy
Edit
git clone https://github.com/Anujjadaun97/COVID-19-Detection-from-Chest-X-rays-using-CNN
cd COVID19-CNN-Detection
Install dependencies

bash
Copy
Edit
pip install -r requirements.txt
Set up Kaggle API (if downloading dataset automatically)

bash
Copy
Edit
mkdir ~/.kaggle
cp kaggle.json ~/.kaggle/
chmod 600 ~/.kaggle/kaggle.json

📊 **Usage**

Run the Notebook
To train models and generate results:

bash
Copy
Edit
jupyter notebook [COVID-19 Radiography Database](https://www.kaggle.com/datasets/pranavraikokte/covid19-image-dataset)
Run the Streamlit App

For real-time predictions:

bash
Copy
Edit
streamlit run app.py
Then, upload any chest X-ray image to get the model's prediction.

🧠 **Models & Techniques**

Basic CNN – Custom convolutional layers for baseline performance.

Transfer Learning – Pretrained VGG16 and ResNet50 architectures.

Data Augmentation – To improve generalization and handle imbalance.

Hyperparameter Tuning – Optimize filters, dropout rates, optimizers, and learning rates.

📈 **Evaluation Metrics**

Accuracy

Precision, Recall, F1-score

Confusion Matrix

ROC-AUC

🚀 **Deployment**

A Streamlit app is included for interactive predictions. Upload an X-ray image, and the app displays the predicted class with probability.

📌 **Requirements**

Python 3.8+

TensorFlow / Keras

OpenCV

NumPy, Pandas, Matplotlib, Seaborn

Scikit-learn

Streamlit

Keras Tuner

📜 **License**
This project is licensed under the MIT License – see the LICENSE file for details.
