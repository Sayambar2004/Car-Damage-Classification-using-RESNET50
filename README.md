# 🚗 Car Damage Classification using Fine-Tuned ResNet50

This project focuses on **multi-class image classification** for identifying **types and severity of car damage** using a **fine-tuned ResNet50 deep learning model**. The work involves **data preprocessing, handling severe class imbalance, transfer learning, fine-tuning, and evaluation**, implemented entirely in **TensorFlow/Keras**.

> 🔬 This repository currently contains the **training and experimentation notebook (`.ipynb`)**.
> The **deployment (Streamlit app)** and trained model are intentionally **not pushed** due to GitHub file size constraints and best practices.

---

## 📌 Project Overview

Car damage assessment is a practical computer vision problem with applications in:

* Insurance claim automation
* Vehicle inspection
* Damage severity estimation
* Fleet management systems

In this project, we train a **CNN-based classifier** that takes an image of a damaged car and predicts one of **6 damage categories** using **transfer learning on ResNet50**.

---

## 📂 Dataset Description

**Dataset Source (Kaggle):**
👉 [https://www.kaggle.com/datasets/abhisheknishad8988/car-damages](https://www.kaggle.com/datasets/abhisheknishad8988/car-damages)

### Dataset Structure

The dataset contains:

* **Images** of damaged cars
* **CSV file (`train.csv`)** containing image filenames and class labels

### CSV Format (`train.csv`)

| Column Name | Description                    |
| ----------- | ------------------------------ |
| `image_id`  | Unique image identifier        |
| `filename`  | Image filename                 |
| `label`     | Damage class (6 total classes) |

### Image Directory Structure (Used in Training)

```
/content/data/train/train/
├── image_1.jpg
├── image_2.jpg
├── ...
```

> ⚠️ The provided test set on Kaggle is **unlabeled**, so it was **not used**.
> Instead, the labeled training data was split into **train and validation sets**.

---

## 🧠 Model Architecture & Methodology

### 🔹 Base Model

* **ResNet50**
* Pretrained on **ImageNet**
* Input resolution: **224 × 224 × 3**

### 🔹 Transfer Learning Strategy

* All layers initially frozen
* **Only the last convolutional block (`conv5`) was unfrozen**
* Allows learning **damage-specific high-level features**
* Prevents overfitting on limited data

### 🔹 Classification Head

* Global Average Pooling
* Fully connected layer (ReLU)
* Dropout for regularization
* Softmax output layer (6 classes)

---

## ⚖️ Handling Severe Class Imbalance

The dataset showed **significant imbalance** across damage classes.

### Strategy Used:

1. **Train–validation split with stratification**
2. **Oversampling minority classes at the dataframe level**
3. **Heavy data augmentation** to avoid overfitting due to duplication

### Data Augmentation Techniques:

* Rotation
* Width & height shifts
* Zoom
* Shear
* Horizontal flip
* Brightness variation

This ensured:

* Balanced class contribution during training
* Better generalization
* Improved minority class performance

---

## 🏋️ Training Details

* **Optimizer:** Adam
* **Loss Function:** Categorical Crossentropy
* **Metrics:** Accuracy
* **Epochs:** Short runs (e.g., 5–15 epochs)
* **Early Stopping:**

  * Monitored validation loss
  * Prevented overfitting
  * Restored best weights automatically

---

## 📊 Evaluation & Analysis

The following analyses were performed:

* Training vs validation **loss curves**
* Training vs validation **accuracy curves**
* **Confusion matrix** for class-wise error analysis
* **Classification report** (precision, recall, F1-score)
* Visualization of **incorrect predictions** for model interpretability

These steps helped identify:

* Class confusion patterns
* Dataset ambiguity
* Model strengths and weaknesses

---

## 🚀 Deployment (Not Included in Repo)

* The trained model was saved using **TensorFlow SavedModel format**
* A **Streamlit-based web interface** was created locally that:

  * Allows users to upload images
  * Predicts damage class with confidence
  * Displays class probabilities
* The model and app are **not pushed to GitHub** due to:

  * GitHub’s **100 MB file limit**
  * Best practices for ML repositories

> ✔ Recommended deployment approach:
> Upload the model separately (e.g., Hugging Face / Drive / Cloud storage) and load it dynamically in Streamlit.

---

## 📁 Repository Contents

```
.
├── Car_Damage_Classification.ipynb   # Training, experimentation & evaluation
└── README.md
```

---

## 🧪 Technologies Used

* Python
* TensorFlow / Keras
* NumPy
* Pandas
* Scikit-learn
* OpenCV
* Matplotlib / Seaborn
* Jupyter Notebook

---

## 🤝 Contributors

* **Sayambar Roy Chowdhury**
  *(Primary contributor)*

* **Aniket Ganguly**
  GitHub: [https://github.com/Aniket-Ganguly](https://github.com/Aniket-Ganguly)
  *(Project partner and collaborator)*

---

## 📝 Notes

* This repository is focused on **model development and experimentation**
* Deployment artifacts are intentionally excluded
* The project demonstrates **end-to-end applied deep learning workflow**, including:

  * Data handling
  * Imbalance correction
  * Transfer learning
  * Fine-tuning
  * Evaluation
  * Deployment considerations

---

## ⭐ Acknowledgements

* Kaggle dataset author: **Abhishek Nishad**
* TensorFlow & Keras community
* Open-source contributors
