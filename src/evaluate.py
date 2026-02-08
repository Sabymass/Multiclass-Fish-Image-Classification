import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import tensorflow as tf
from data_loader import get_data_generators
import pandas as pd
import pickle

# Config
BEST_MODEL_PATH = 'best_fish_model.h5'
HISTORY_DIR = 'history'
ARTIFACT_DIR = 'evaluation_results'
IMAGES_DIR = os.path.join(ARTIFACT_DIR, 'images')

if not os.path.exists(IMAGES_DIR):
    os.makedirs(IMAGES_DIR)

def evaluate_best_model():
    print("Loading best model...")
    if not os.path.exists(BEST_MODEL_PATH):
        print(f"Error: {BEST_MODEL_PATH} not found.")
        return

    model = tf.keras.models.load_model(BEST_MODEL_PATH)
    
    # Get test generator (using validation set for now if test not separate, strictly we should use test)
    # data_loader uses val_gen for validation.
    # Let's see if we can get a test set. 
    # The data_loader returns train, val, data_dir.
    # If using split folders, we might interpret 'val' as validation during training and use it for final report too
    # or use 'test' folder if available.
    
    _, val_gen, data_dir = get_data_generators()
    
    # Reset generator
    val_gen.reset()
    val_gen.shuffle = False # Important for evaluation
    
    print("Predicting on validation/test set...")
    y_pred_probs = model.predict(val_gen, verbose=1)
    y_pred = np.argmax(y_pred_probs, axis=1)
    y_true = val_gen.classes
    class_labels = list(val_gen.class_indices.keys())
    
    # Classification Report
    print("Generating Classification Report...")
    report = classification_report(y_true, y_pred, target_names=class_labels, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    
    # Confusion Matrix
    print("Generating Confusion Matrix...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_labels, yticklabels=class_labels)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    cm_path = os.path.join(IMAGES_DIR, 'confusion_matrix.png')
    plt.savefig(cm_path)
    plt.close()
    
    # Plot Training History of the best model (we need to find which one it was)
    # We can infer from the filename in history dir?
    # Or we can just plot all of them comparison?
    
    # Let's plot best model history if we know its name. 
    # We don't easily know the name of the 'best' model here without loading the CSV.
    
    # Plot Training History comparison
    # If CSV exists, use it. If not, scan history folder.
    
    if os.path.exists('model_comparison_results.csv'):
        comparison_df = pd.read_csv('model_comparison_results.csv')
        best_model_name = comparison_df.loc[comparison_df['Val Accuracy'].idxmax()]['Model']
    else:
        print("Comparison CSV not found. Scanning history files...")
        best_val_acc = -1
        best_model_name = "Unknown"
        results = []
        
        for f in os.listdir(HISTORY_DIR):
            if f.endswith('_history.pkl'):
                model_name = f.replace('_history.pkl', '')
                with open(os.path.join(HISTORY_DIR, f), 'rb') as hf:
                    h = pickle.load(hf)
                    val_acc = max(h['val_accuracy'])
                    results.append({'Model': model_name, 'Val Accuracy': val_acc})
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_model_name = model_name
        
        comparison_df = pd.DataFrame(results)
        print(f"Inferred best model from history: {best_model_name}")

    print(f"Best model identified as: {best_model_name}")
    
    history_path = os.path.join(HISTORY_DIR, f"{best_model_name}_history.pkl")
    if os.path.exists(history_path):
        with open(history_path, 'rb') as f:
            history = pickle.load(f)
            
        plt.figure(figsize=(12, 5))
        plt.subplot(1, 2, 1)
        plt.plot(history['accuracy'], label='Train Acc')
        plt.plot(history['val_accuracy'], label='Val Acc')
        plt.title(f'{best_model_name} Accuracy')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.plot(history['loss'], label='Train Loss')
        plt.plot(history['val_loss'], label='Val Loss')
        plt.title(f'{best_model_name} Loss')
        plt.legend()
        
        history_plot_path = os.path.join(IMAGES_DIR, 'training_history.png')
        plt.savefig(history_plot_path)
        plt.close()
    else:
        history_plot_path = None
        
    # Generate Markdown Report
    content = "# Model Evaluation Report\n\n"
    content += f"## Best Model: {best_model_name}\n\n"
    
    content += "### Classification Report\n"
    content += report_df.to_markdown() + "\n\n"
    
    content += "### Confusion Matrix\n"
    content += f"![Confusion Matrix]({cm_path})\n\n"
    
    if history_plot_path:
        content += "### Training History\n"
        content += f"![Training History]({history_plot_path})\n\n"
        
    content += "## Model Comparison\n"
    content += comparison_df.to_markdown(index=False) + "\n"
    
    report_path = os.path.join(ARTIFACT_DIR, 'evaluation_report.md')
    with open(report_path, 'w') as f:
        f.write(content)
        
    print(f"Evaluation report generated at {report_path}")

if __name__ == "__main__":
    evaluate_best_model()
