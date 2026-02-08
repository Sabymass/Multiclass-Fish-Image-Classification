# Multiclass Fish Image Classification

This project implements a Deep Learning pipeline to classify fish species from images using a multiclass dataset. It explores multiple architectures, including a custom CNN and Transfer Learning models.

## Project Structure

- `dataset/`: Contains the fish image dataset.
- `src/`: Source code for data loading, training, evaluation, and deployment.
  - `data_loader.py`: Data extraction and preprocessing.
  - `train_models.py`: Training script for multiple models.
  - `evaluate.py`: Evaluation script (Classification Report, Confusion Matrix).
  - `streamlit_app.py`: Web application for inference.
- `models/`: Saved model checkpoints.
- `history/`: Training history logs.
- `requirements.txt`: Python dependencies.

## Usage

### 1. Setup
Install dependencies:
```bash
pip install -r requirements.txt
```

### 2. Data Preparation
The dataset is automatically extracted and processed when running the scripts.

### 3. Training
Train the models (Custom CNN + Transfer Learning):
```bash
python src/train_models.py
```
This will save the best model as `best_fish_model.h5`.

### 4. Evaluation
Generate evaluation reports and plots:
```bash
python src/evaluate.py
```

### 5. Deployment
Run the Streamlit app:
```bash
streamlit run src/streamlit_app.py
```

## Results
(Results will be populated after training and evaluation)
