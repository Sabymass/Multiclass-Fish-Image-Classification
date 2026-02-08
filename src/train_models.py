import os
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import VGG16, ResNet50, MobileNet, InceptionV3, EfficientNetB0
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from data_loader import get_data_generators
import pandas as pd
import pickle

# Config
IMG_SIZE = (224, 224)
EPOCHS = 3  # Reduced for faster turnaround
MODELS_DIR = 'models'
HISTORY_DIR = 'history'
BEST_MODEL_PATH = 'best_fish_model.h5'

if not os.path.exists(MODELS_DIR):
    os.makedirs(MODELS_DIR)
if not os.path.exists(HISTORY_DIR):
    os.makedirs(HISTORY_DIR)

def build_custom_cnn(num_classes):
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Conv2D(128, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(512, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])
    return model

def build_transfer_model(base_model_name, num_classes):
    if base_model_name == 'VGG16':
        base_model = VGG16(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    elif base_model_name == 'ResNet50':
        base_model = ResNet50(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    elif base_model_name == 'MobileNet':
        base_model = MobileNet(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    elif base_model_name == 'InceptionV3':
        base_model = InceptionV3(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    elif base_model_name == 'EfficientNetB0':
        base_model = EfficientNetB0(weights='imagenet', include_top=False, input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3))
    else:
        raise ValueError(f"Unknown model: {base_model_name}")

    base_model.trainable = False  # Freeze base layers given limited data/time
    
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(1024, activation='relu')(x)
    x = Dropout(0.5)(x)
    predictions = Dense(num_classes, activation='softmax')(x)
    
    model = Model(inputs=base_model.input, outputs=predictions)
    return model

def train_all_models():
    train_gen, val_gen, _ = get_data_generators()
    num_classes = train_gen.num_classes
    
    model_names = ['CustomCNN', 'VGG16', 'ResNet50', 'MobileNet', 'InceptionV3', 'EfficientNetB0']
    
    best_val_acc = 0.0
    best_model_name = ""
    
    results = []

    for name in model_names:
        print(f"\nTraining {name}...")
        
        if name == 'CustomCNN':
            model = build_custom_cnn(num_classes)
        else:
            model = build_transfer_model(name, num_classes)
            
        model.compile(optimizer=Adam(learning_rate=0.0001),
                      loss='categorical_crossentropy',
                      metrics=['accuracy'])
        
        # Callbacks
        checkpoint_path = os.path.join(MODELS_DIR, f"{name}_best.keras")
        checkpoint = ModelCheckpoint(checkpoint_path, monitor='val_accuracy', save_best_only=True, verbose=1)
        early_stop = EarlyStopping(monitor='val_accuracy', patience=3, restore_best_weights=True)
        
        history = model.fit(
            train_gen,
            validation_data=val_gen,
            epochs=EPOCHS,
            callbacks=[checkpoint, early_stop],
            verbose=1
        )
        
        # Save history
        with open(os.path.join(HISTORY_DIR, f"{name}_history.pkl"), 'wb') as f:
            pickle.dump(history.history, f)
            
        val_acc = max(history.history['val_accuracy'])
        print(f"{name} Best Val Accuracy: {val_acc:.4f}")
        
        results.append({'Model': name, 'Val Accuracy': val_acc})
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_name = name
            print(f"New Best Model: {name}")
            # Save as the global best model
            model.save(BEST_MODEL_PATH)

    # Save results to CSV
    df = pd.DataFrame(results)
    df.to_csv('model_comparison_results.csv', index=False)
    print("\nTraining Complete.")
    print(f"Best Model: {best_model_name} with Accuracy: {best_val_acc:.4f}")

if __name__ == "__main__":
    train_all_models()
