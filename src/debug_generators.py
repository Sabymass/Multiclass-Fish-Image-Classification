from data_loader import get_data_generators
import numpy as np

def debug():
    train_gen, val_gen, data_dir = get_data_generators()
    print(f"Number of classes: {train_gen.num_classes}")
    print(f"Class indices: {train_gen.class_indices}")
    
    batch_x, batch_y = next(train_gen)
    print(f"Batch X shape: {batch_x.shape}")
    print(f"Batch Y shape: {batch_y.shape}")
    print(f"Sample Y: {batch_y[0]}")

if __name__ == "__main__":
    debug()
