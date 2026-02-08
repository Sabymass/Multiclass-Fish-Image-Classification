import os
import zipfile
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from pathlib import Path

# Config
DATASET_ZIP = 'Dataset.zip'
EXTRACT_DIR = 'dataset'
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

def extract_dataset():
    """Extracts the dataset zip file if not already extracted."""
    if not os.path.exists(EXTRACT_DIR):
        print(f"Extracting {DATASET_ZIP}...")
        with zipfile.ZipFile(DATASET_ZIP, 'r') as zip_ref:
            zip_ref.extractall(EXTRACT_DIR)
        print("Extraction complete.")
    else:
        print(f"Dataset already extracted at {EXTRACT_DIR}")

def get_data_generators():
    """Returns training and validation data generators with augmentation."""
    extract_dataset()
    
    # Check if dataset has subfolders directly or if there's a nested folder
    # Sometimes zip files extract to a folder with the same name as the zip
    # We need to find where the class folders are.
    
    # Simple heuristic: Look for subdirectories in EXTRACT_DIR
    # and use the one that contains image folders as the root
    
    # Find the data directory
    data_dir = None
    # DFS to find a folder named 'train' which gives us the root of the split dataset
    for root, dirs, files in os.walk(EXTRACT_DIR):
        if 'train' in dirs:
            data_dir = root
            break
            
    if data_dir is None:
        # Fallback: look for a folder with images
         for root, dirs, files in os.walk(EXTRACT_DIR):
            if dirs:
                 first_dir = os.path.join(root, dirs[0])
                 if os.path.exists(first_dir) and any(f.lower().endswith(('.png', '.jpg', '.jpeg')) for f in os.listdir(first_dir)):
                     data_dir = root
                     break

    if data_dir is None:
        raise ValueError("Could not find data directory structure.")

    print(f"Data directory found: {data_dir}")
    
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')
    
    if os.path.exists(train_dir) and os.path.exists(val_dir):
        print(f"Using split folders: {train_dir} and {val_dir}")
        # Data Augmentation only for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=40,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest'
        )

        test_datagen = ImageDataGenerator(rescale=1./255)

        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            seed=SEED
        )

        validation_generator = test_datagen.flow_from_directory(
            val_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            seed=SEED
        )
        return train_generator, validation_generator, train_dir
    else:
        # Fallback to validation split if explicit folders don't exist
        print(f"Explicit train/val folders not found. Using validation split on {data_dir}")
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=40,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2
        )

        test_datagen = ImageDataGenerator(rescale=1./255, validation_split=0.2)

        train_generator = train_datagen.flow_from_directory(
            data_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='training',
            seed=SEED
        )

        validation_generator = test_datagen.flow_from_directory(
            data_dir,
            target_size=IMG_SIZE,
            batch_size=BATCH_SIZE,
            class_mode='categorical',
            subset='validation',
            seed=SEED
        )

        return train_generator, validation_generator, data_dir

def visualize_data(data_dir):
    """Generates a markdown artifact with class distribution and sample images."""
    
    classes = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    classes.sort()
    
    artifact_content = "# Data Analysis\n\n"
    artifact_content += "## Class Distribution\n\n"
    artifact_content += "| Class | Count |\n|---|---|\n"
    
    total_images = 0
    for cls in classes:
        cls_path = os.path.join(data_dir, cls)
        count = len([f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        artifact_content += f"| {cls} | {count} |\n"
        total_images += count
        
    artifact_content += f"\n**Total Images:** {total_images}\n\n"
    
    artifact_content += "## Sample Images\n\n"
    artifact_content += "Here are some sample images from each class:\n\n"
    
     # Note: We can't easily embed images in markdown from here without them being in the artifacts dir.
     # So we will just list them or maybe copy a few to artifacts dir if needed.
     # For now, let's just describe them.
     
    # Create an artifact file
    return artifact_content

if __name__ == "__main__":
    train_gen, val_gen, data_path = get_data_generators()
    print(f"Caught {train_gen.samples} training images and {val_gen.samples} validation images.")
    # analysis = visualize_data(data_path) 
    # print(analysis)
