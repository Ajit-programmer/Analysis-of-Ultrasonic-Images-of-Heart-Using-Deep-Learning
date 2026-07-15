# 🫀 Analysis of Ultrasonic Images of Heart Using Deep Learning

An automated deep learning pipeline for echocardiographic image analysis that detects Left Ventricular (LV) keypoints and estimates **Ejection Fraction (EF)** — a critical clinical measure of cardiac function — from ultrasound (echocardiography) videos.

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-Keras-orange?logo=tensorflow&logoColor=white">
  <img alt="OpenCV" src="https://img.shields.io/badge/OpenCV-Image%20Processing-green?logo=opencv&logoColor=white">
  <img alt="Flask" src="https://img.shields.io/badge/Flask-Backend-black?logo=flask&logoColor=white">
  <img alt="License" src="https://img.shields.io/badge/License-Academic%20Use-lightgrey">
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Objectives](#-objectives)
- [System Architecture](#-system-architecture)
- [Methodology](#-methodology)
- [Dataset](#-dataset)
- [Model Details](#-model-details)
- [Tech Stack](#-tech-stack)
- [Results](#-results)
- [GUI / Interface](#-gui--interface)
- [Requirements](#-requirements)
- [Future Scope](#-future-scope)
- [Team](#-team)
- [References](#-references)

---

## 🔍 Overview

Heart disease is the leading cause of death globally, and echocardiography is one of the primary non-invasive tools used to assess cardiac function — particularly through **Ejection Fraction (EF)**, which measures how efficiently the heart pumps blood. Traditionally, EF is calculated by manually tracing the left ventricle across End-Diastolic (ED) and End-Systolic (ES) frames, a process that is time-consuming, subjective, and prone to inter-observer variability.

This project automates that workflow using a **MobileNetV2-based Convolutional Neural Network** that predicts **84 keypoints** outlining the left ventricular cavity from 2D ultrasound frames. These keypoints are then used to compute ventricular volumes and Ejection Fraction using the clinically validated **Simpson's biplane method**, enabling faster, more objective, and reproducible cardiac assessment.

**Key Result:** The proposed model achieved an overall accuracy of **83.56%**, with an **R² score of 0.82**, **MAE of 3.95**, and **RMSE of 5.15** — outperforming a baseline CNN and a plain MobileNetV2 backbone.

---

## ❗ Problem Statement

Manual assessment of cardiac performance from echocardiographic images is challenging due to:

- Poor image quality, speckle noise, and constant heart motion
- Labour-intensive manual tracing of LV contours across multiple frames
- High inter- and intra-observer variability in EF estimation
- Slow turnaround in busy clinical environments

There is a clear need for a **fast, automated, and consistent** system that can estimate cardiac function parameters with minimal human intervention.

---

## 🎯 Objectives

- Study and explore deep learning techniques for cardiac ultrasound (echocardiographic) image analysis
- Develop an automated system for detecting left ventricular structures from ultrasound data
- Estimate the left ventricular Ejection Fraction (EF), representing the heart's pumping efficiency
- Evaluate system performance in terms of accuracy and consistency for clinical applicability

---

## 🏗 System Architecture

The system follows a **three-layer, modular architecture**:

### 1. Presentation Layer (Frontend)
- Built with Flask / Streamlit for user interaction
- Allows clinicians to upload echocardiography videos (AVI/MP4/MOV)
- Displays extracted ED/ES frames, predicted LV contours, and EF results with clinical classification (Normal / Mild / Severe Dysfunction)

### 2. Application Layer (Backend)
| Module | Function |
|---|---|
| **Frame Extraction Module** | Reads ultrasound video and detects ED/ES frames using OpenCV |
| **Preprocessing Module** | Resizes frames to 112×112 px, normalizes pixel intensities, reduces noise |
| **Model Prediction Module** | MobileNetV2-based CNN predicts 84 LV boundary keypoints |
| **EF Calculation Module** | Computes EDV, ESV, and EF using Simpson's biplane method |
| **Result Generation Module** | Overlays LV contours, generates EF report, classifies cardiac function |

### 3. Data Layer (Storage)
- Stores uploaded videos, extracted ED/ES frames, processed frames, predicted keypoints, and EF results/reports
- Uses a mix of database (MySQL/SQLite) and file system storage

```
Clinician → Upload Video → Frame Extraction → Preprocessing 
    → LV Keypoint Prediction (MobileNetV2) → EF Calculation → Results Display
```

---

## 🧪 Methodology

1. **Video Acquisition** — Echocardiogram videos sourced from the EchoNet-Dynamic dataset
2. **Frame Extraction** — OpenCV identifies clinically significant ED and ES frames from each video
3. **Preprocessing** — Frames resized to 112×112 pixels, RGB converted, and pixel values normalized to [0,1]
4. **Keypoint Detection** — A MobileNetV2 backbone (pretrained on ImageNet, frozen weights) followed by Global Average Pooling and two fully connected layers (256 and 64 neurons, ReLU + 0.3 dropout) predicts 84 LV boundary keypoints
5. **EF Calculation** — Ventricular volumes (EDV, ESV) are derived from predicted keypoints using Simpson's biplane method:

   ```
   EF = ((EDV − ESV) / EDV) × 100
   ```

6. **Training** — Adam optimizer (lr = 1e-4), MAE loss, trained for 50–200 epochs with batch size 32, using `ModelCheckpoint` and `EarlyStopping` (patience = 15) callbacks
7. **Evaluation** — Performance measured using MAE, RMSE, and R² Score on validation/test splits

---

## 📊 Dataset

**[EchoNet-Dynamic](https://echonet.github.io/dynamic/)** (Stanford University School of Medicine)

- ~10,000 apical four-chamber (A4C) view ultrasound videos
- Expert-annotated LV contour tracings for ED and ES frames
- Includes ground-truth Ejection Fraction (EF) values for supervised training
- Split: **70% Train / 15% Validation / 15% Test**

> ⚠️ **Note:** The dataset is governed by Stanford's Research Use Agreement — it is provided for **non-commercial research purposes only** and must not be redistributed or used for clinical diagnosis.

---

## 🧠 Model Details

| Component | Description |
|---|---|
| **Backbone** | MobileNetV2 (pretrained on ImageNet, frozen base) |
| **Input Size** | 112 × 112 × 3 |
| **Head** | Global Average Pooling → Dense(256, ReLU) → Dropout(0.3) → Dense(64, ReLU) → Dense(84, Sigmoid) |
| **Output** | 84 keypoints (42 coordinate pairs) outlining the LV boundary |
| **Loss Function** | Mean Absolute Error (MAE) |
| **Optimizer** | Adam (learning rate = 1e-4) |

---

## 🛠 Tech Stack

**Frontend:** HTML, CSS, JavaScript, Bootstrap, Chart.js/Canvas
**Backend:** Python, Flask/Django, OpenCV, SimpleITK, TensorFlow/Keras
**Libraries:** NumPy, Pandas, Matplotlib, Scikit-learn
**Database:** MySQL / SQLite / Firebase
**Version Control:** Git / GitHub

---

## 📈 Results

### Performance Comparison

| Model | MAE ↓ | RMSE ↓ | R² Score ↑ |
|---|---|---|---|
| CNN Baseline (Simple ConvNet) | 5.87 | 6.92 | 0.73 |
| MobileNetV2 Backbone (Pretrained) | 4.55 | 5.42 | 0.78 |
| **Proposed Model** (MobileNetV2 + Keypoints + EF) | **3.95** | **5.15** | **0.82** |

The proposed model consistently outperforms both the baseline CNN and the plain pretrained MobileNetV2 backbone, achieving the lowest error and highest R² score — indicating strong agreement between predicted and ground-truth EF values.

**Overall keypoint localization accuracy:** 83.56%

---

## 🖥 GUI / Interface

- Upload interface accepts echocardiography videos in `.AVI` (and other) formats
- Optional manual overrides for ED/ES frame numbers
- Real-time display of:
  - Predicted vs. ground-truth LV contours
  - End-Diastolic Volume (EDV) & End-Systolic Volume (ESV)
  - Predicted EF (%) with clinical classification (Normal / Mild Dysfunction / Severe Dysfunction)
  - Extracted frame previews and downloadable report

---

## 💻 Requirements

### Hardware (Minimum)
- Processor: Intel Core i5 or higher
- RAM: 8 GB (16 GB recommended for training)
- Storage: 256 GB HDD/SSD
- GPU (optional): NVIDIA GPU with CUDA support

### Hardware (Recommended for Training)
- Processor: Intel Core i5 / Ryzen 5 or above
- RAM: 16 GB or more
- GPU: NVIDIA GTX 1650 or higher
- Storage: SSD, 500 GB+

### Software
- OS: Windows 10/11 or Ubuntu 20.04+
- Python 3.8+
- TensorFlow / Keras
- OpenCV, NumPy, Pandas, Matplotlib, Scikit-learn
- MySQL / Firebase (optional, for persistence)

---

## 🚀 Future Scope

- Real-time processing for immediate clinical feedback during patient assessment
- Training on larger, more diverse datasets for improved generalization across patient cohorts
- Direct integration with echocardiography equipment for automated in-exam analysis
- Extension to other cardiac pathologies beyond the left ventricle
- Deployment as a web/mobile application to support telemedicine and remote monitoring
- Multi-modal fusion with MRI/ECG data for a more holistic cardiac assessment
- Continuous learning capability to keep the model updated with new data

---

## 👥 Team

| Name | Roll No. |
|---|---|
| Pruthviraj Ghatul | A-26 |
| Sidhenath Choudhari | A-08 |
| Ajit Gupta | A-29 |

**Guide:** Dr. Shreya Patankar

**Department of Computer Engineering**
K. J. Somaiya Institute of Technology, Mumbai
*An Autonomous Institute affiliated to the University of Mumbai*
2025–2026

This project was presented at the **KJSIT–IET–INTECH 2k26** National Level Project Competition, organized in association with the Institution of Engineering and Technology (IET), Mumbai Local Network.

---

## 📚 References

Key literature reviewed for this project spans deep video object segmentation, YOLO-based LV segmentation, GAN-based data augmentation, transformer-based video regressors, and clinical validation studies for EF estimation. Notable works include:

- Sirjani et al., *Automatic Cardiac Evaluations Using a Deep Video Object Segmentation Network*, Insights into Imaging, 2022
- Balasubramani et al., *Automated Left Ventricle Segmentation in Echocardiography Using YOLO*, Electronics, 2024
- Luong et al., *Validation of Machine Learning Models for Estimation of LV Ejection Fraction on Point-of-Care Ultrasound*, Echo Research and Practice, 2024
- Maani et al., *CoReEcho: Continuous Representation Learning for 2D+time Echocardiography Analysis*, arXiv, 2024
- Akan et al., *ViViEchoformer: Deep Video Regressor Predicting Ejection Fraction*, Journal of Digital Imaging and Informatics in Medicine, 2025

> A full list of 28 reviewed references is available in the complete project report.

---

## 📄 License

This project is developed for **academic and research purposes** as part of the LY Major Project-B requirement for the Bachelor of Technology in Computer Engineering. The EchoNet-Dynamic dataset used is subject to Stanford University's Research Use Agreement and is restricted to non-commercial research use only.

---

<p align="center"><i>Made with dedication for advancing automated, accessible cardiac diagnostics.</i></p>
