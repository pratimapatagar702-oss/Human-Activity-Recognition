# AI-Based Human Activity Recognition System

## Project Overview

The **AI-Based Human Activity Recognition System** is a deep learning-based application that identifies human activities from images.

The system uses computer vision and MobileNetV2 to classify different human activities. Users can upload an image or capture an image using a webcam through a simple Streamlit interface.

## Objectives

- Automatically recognize human activities from images.
- Reduce manual monitoring.
- Apply deep learning and computer vision techniques.
- Provide an easy-to-use web interface.
- Display predicted activities with confidence scores.

## Activities Supported

The model is designed to recognize 15 activities:

1. Calling
2. Clapping
3. Cycling
4. Dancing
5. Drinking
6. Eating
7. Fighting
8. Hugging
9. Laughing
10. Listening to Music
11. Running
12. Sitting
13. Sleeping
14. Texting
15. Using Laptop

## Technologies Used

- **Programming Language:** Python
- **Deep Learning Framework:** TensorFlow / Keras
- **Deep Learning Model:** MobileNetV2
- **Computer Vision:** Image Processing
- **Frontend / Application:** Streamlit
- **Libraries:** NumPy, Pillow
- **Development Environment:** Visual Studio Code

## Datasets Used

The project uses the following datasets:

1. Human Action Recognition Dataset – 12,600 images.
2. Action-Net Dataset – 15,000 images.

The combined dataset contains approximately **27,600 images across 15 activities**.

An additional Roboflow Human Action Recognition dataset was also explored for combined model training and evaluation.

Roboflow dataset source: https://universe.roboflow.com/jinna/human-action-recognition-amqgh

Note: Dataset files are not included in this GitHub repository.

## Deep Learning Model

The project uses **MobileNetV2**, a pretrained Convolutional Neural Network (CNN), through transfer learning.

The model extracts important visual features from input images and uses a classification layer to predict the activity.

### Main Architecture Components

- Convolutional layers
- Depthwise separable convolutions
- Batch Normalization
- ReLU6 activation
- Inverted Residual Blocks
- Global Average Pooling
- Classification layer
- Softmax output

**Input Image Size:** 160 × 160 pixels

**Number of Output Classes:** 15

## System Features

- Image upload functionality.
- Webcam image capture.
- Automatic activity prediction.
- Confidence score display.
- Top 3 prediction probabilities.
- Simple Streamlit user interface.

## Project Structure

```text
Human_Activity_Recognition/
│
├── app.py
├── check_duplicates.py
├── train_model.py
├── train_combined_model.py
├── evaluate_model.py
├── evaluate_combined_model.py
├── prepare_dataset.py
├── prepare_combined_dataset.py
├── test_drinking.py
├── test_predictions.py
├── fine_tune.py
│
├── models/
│   ├── har_combined_best.keras
│   ├── har_combined_class_names.json
│   └── class_names.json
│
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone https://github.com/pratimapatagar702-oss/Human-Activity-Recognition.git
```

### 2. Open the project folder

```bash
cd Human-Activity-Recognition
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install required libraries

```bash
pip install tensorflow streamlit numpy pillow
```

### 6. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

## Expected Output

The application accepts an image through upload or webcam capture and displays:

- Predicted human activity.
- Prediction confidence.
- Top 3 activity predictions with probabilities.

## Future Enhancements

- Improve webcam prediction accuracy.
- Collect additional webcam images for training.
- Improve model performance across different lighting conditions and backgrounds.
- Explore real-time video-based activity recognition.
- Deploy the application online.

## Conclusion

This project demonstrates the use of deep learning and computer vision for automatic human activity recognition. MobileNetV2 is used to extract image features and classify human activities, while Streamlit provides a simple interface for users to interact with the system.

---

**Project:** AI-Based Human Activity Recognition System  
**Domain:** Deep Learning and Computer Vision  
**Repository:** https://github.com/pratimapatagar702-oss/Human-Activity-Recognition
