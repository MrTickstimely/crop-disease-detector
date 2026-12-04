# Crop Disease Detector

A computer vision tool that detects crop diseases from leaf photos, built to run locally and offline. It uses a fine-tuned MobileNetV3-small model trained on PlantVillage and PlantDoc images, with a Gradio web interface and Grad-CAM heatmaps that show what the model focused on.

## Features
- Classifies leaf diseases across 38 classes
- Grad-CAM visualization of the model's attention
- Fast inference on GPU and CPU
- Simple Gradio interface (`app.py`)

## Setup
1. Install PyTorch for your system: https://pytorch.org/get-started/locally/
2. Install the other dependencies:
   pip install -r requirements.txt
3. Run the app:
   python app.py

## Training
Download the PlantVillage (New Plant Diseases) dataset from Kaggle and the PlantDoc dataset, put them in `train/` and `valid/`, then run `python train.py`.

## Files
- `app.py`: Gradio interface
- `train.py`: training script
- `benchmark.py`: inference speed benchmark
- `merge_plantdoc.py`: merges PlantDoc images into the training set
- `best_model.pth`: trained weights