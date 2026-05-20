# Enhanced Human Action Recognition from Synthetic UAVs Data Using Landmark Extraction and Mamba-based Model

---

## Overview

HARLEM is a robust, end-to-end Human Action Recognition (HAR) pipeline optimized for in-the-wild video data. This repository contains the official implementation of our research, which introduces a three-stage architecture: automated subject tracking and centralization, spatiotemporal skeletal landmark extraction, and deep sequence classification.

This work was officially accepted and published in the proceedings of the International Symposium on Integrated Uncertainty in Knowledge Modelling and Decision Making (IUKM 2025). You can find it on: https://link.springer.com/chapter/10.1007/978-981-96-4606-7_23

---

## Pipeline Architecture

<p align="center">
  <img width="671" alt="Pipeline Architecture" src="https://github.com/user-attachments/assets/3d28d365-2b31-4f0b-926e-592aa49b92da" />
</p>

The system is modularized into three core components, corresponding to the provided implementation files:

<br>

### 1. Automated Zooming and Centralization (`Auto_zooming.ipynb`)

<p align="center">
  <img width="800" alt="Auto zooming system" src="https://github.com/user-attachments/assets/dfaa828d-fbd5-4acf-b99a-19d397967e70" />
  <br>
  <i>Fig 1. Automated Zooming System using YOLOv5.</i>
</p>

To mitigate background noise, camera jitter, and scale variations, this module utilizes a YOLOv5-based 2-pass processing algorithm.

* **Pass 1:** Scans the entire temporal sequence to determine the maximum global bounding box dimensions occupied by the subject.
* **Pass 2:** Tracks the subject using a custom Moving Average filter (`window_size = 5`) to smooth spatial coordinates. The Region of Interest (RoI) is then dynamically cropped and resized to a fixed `480x800` resolution, ensuring aspect ratio consistency without mechanical viewport jitter.

<p align="center">
  <img width="600" alt="Before & After Zooming" src="https://github.com/user-attachments/assets/9c8a0764-710d-4978-b4f5-66c4f34282b7" />
  <br>
  <i>Fig 2. Before & After Zooming process.</i>
</p>

<br>

### 2. Skeletal Landmark Extraction (`landmarks_extraction.ipynb`)

Operating on the stabilized, centralized video output from the previous stage, this module extracts structural human pose data. By converting raw RGB pixel data into structured sequences of spatiotemporal skeletal joints and angles, the system drastically reduces computational dimensionality while preserving critical motion dynamics required for action modeling.

<p align="center">
  <img width="600" alt="Skeleton-based human keypoints" src="https://github.com/user-attachments/assets/504b4faf-ecc9-46b6-9d2d-693b854bd766" />
  <br>
  <i>Fig 3. Skeleton-based human keypoints.</i>
</p>

<br>

### 3. Action Recognition Modeling (`HAR-LEM.ipynb`)

<p align="center">
  <img width="720" alt="4-Head Mamba Classification Model" src="https://github.com/user-attachments/assets/e9a6299d-2a61-4973-bc5e-f4f5bb66e19c" />
  <br>
  <i>Fig 4. The 4-Head Mamba Classification Model categorizes sequences into 7 base classes of the RoCoG-v2 dataset, plus an 'Unrecognized' class.</i>
</p>

The final classification is performed using a PyTorch-based deep learning architecture trained entirely on the extracted skeletal sequences.

* Integrated with **Weights & Biases (WandB)** for real-time tracking of training metrics (loss, accuracy).
* Implements dynamic checkpointing to automatically preserve optimal model weights based on validation accuracy thresholds.

---

## Repository Structure
```text
.
├── config/
│   └── default.yaml         # Configuration file for model, zooming, landmarks & training
├── harlem/
│   ├── zooming/
│   │   └── zoomer.py        # 2-pass YOLOv5 tracking and cropping
│   ├── landmarks/
│   │   └── extractor.py     # MediaPipe pose joint angle extractor
│   ├── models/
│   │   ├── pscan.py         # PyTorch parallel scan implementation
│   │   ├── mamba.py         # Pure PyTorch Mamba layers & block
│   │   └── classifier.py    # Cosine classifier & model definition
│   ├── dataset.py           # RoCog Dataset and DataLoader definition
│   ├── trainer.py           # Training loops, evaluations, and checkpointing
│   ├── pipeline.py          # Unified processing pipeline (zoom + extract)
│   └── utils.py             # Config, seed, and logging helpers
├── tests/
│   ├── test_landmarks.py    # Unit tests for geometry/angles calculation
│   └── test_models.py       # Unit tests for Mamba layers and dimensions
├── main.py                  # CLI Entrypoint script
├── requirements.txt         # Dependencies list
├── setup.py                 # Installable package setup
└── README.md
```

## Installation & Setup

1. **Clone the repository and enter the directory**:
   ```bash
   git clone <repository_url>
   cd Enhanced-Human-Action-Recognition
   ```

2. **Create and activate a virtual environment**:
   * **Windows (PowerShell)**:
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   * **Linux / macOS**:
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   # Optionally install package in editable mode
   pip install -e .
   ```

## Usage Guide

All operations are controlled via the CLI entrypoint `main.py`.

### 1. Run Auto-Zooming & Centralization
Crops the target person from raw videos and resizes them using YOLOv5 tracking:
```bash
python main.py zoom --input path/to/raw_videos --output path/to/zoomed_videos
```

### 2. Extract Skeletal Landmark Joint Angles
Extracts the 14 joint angles from cropped videos using MediaPipe Pose:
```bash
python main.py extract --input path/to/zoomed_videos --output path/to/extracted_sequences
```

### 3. Run End-to-End Pipeline
Executes both zooming and joint angle extraction in sequence:
```bash
python main.py pipeline --input path/to/raw_videos --output path/to/extracted_sequences
```

### 4. Train Action Recognition Model
Trains the 4-Head Mamba Classification model:
* **Option A: Train from folders** (scans directory recursively for extracted `.txt` files):
  ```bash
  python main.py train --train-dir path/to/train_extracted --test-dir path/to/test_extracted
  ```
* **Option B: Train using annotation files** (specifying annotation text files containing path lists):
  ```bash
  python main.py train \
    --train-annotations syn_ground_train.txt syn_air_train.txt \
    --train-dirs path/to/syn_ground/ path/to/syn_air/ \
    --test-annotations real_ground_test.txt \
    --test-dirs path/to/real_ground/
  ```

All hyperparameters (epochs, learning rate, batch size, threshold, model dimensions) can be configured directly inside `config/default.yaml`.


## Experimental Results

<p align="center">
  <img width="800" alt="Table Comparison" src="https://github.com/user-attachments/assets/3e94e30a-7ab1-43d6-a357-13537baba0b2" />
  <br>
  <i>Table 1. Comparison of our method and baselines on the RoCoG-v2 dataset.</i>
</p>

<p align="center">
  <img width="600" alt="Accuracy curve" src="https://github.com/user-attachments/assets/a277a04f-4953-4e6d-b452-9cb2d76b3e5a" />
  <br>
  <i>Fig 5. Accuracy curve over training steps (Peak test accuracy: 57.59%).</i>
</p>

## Citation
If you find this codebase or our research methodology helpful in your work, please consider citing our paper:

```bibtex
@inproceedings{harlem2025,
  title={Enhanced Human Action Recognition from Synthetic UAVs Data Using Landmark Extraction and Mamba-based Model},
  author={Tri, N. Q. and Anh, L. H. and Vu, L. Q. and Khoa, T. Q. and Hung, P. D.},
  booktitle={Integrated Uncertainty in Knowledge Modelling and Decision Making: 11th International Symposium, IUKM 2025, Ho Chi Minh City, Vietnam, March 17--19, 2025, Proceedings, Part I},
  year={2025},
  publisher={Springer Nature Singapore},
  doi={10.1007/978-981-96-4606-7}
}
```
