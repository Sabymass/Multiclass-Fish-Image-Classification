import os
import sys
import subprocess
import time

# Add src to sys.path
sys.path.append(os.path.join(os.getcwd(), 'src'))

if __name__ == "__main__":
    print("=========================================")
    print("      Fish Classification Pipeline       ")
    print("=========================================")

    # 1. Data Loading & Extraction
    print("\n[Stage 1/4] Data Setup...")
    try:
        from data_loader import get_data_generators, visualize_data
        train_gen, val_gen, data_dir = get_data_generators()
        print(f"Data ready at: {data_dir}")
        print(f"Found {train_gen.samples} training and {val_gen.samples} validation samples.")
        
        # Optional: Generate analysis (it just returns string, so we'd need to print or save it)
        # analysis = visualize_data(data_dir)
        # print("Data analysis generated.")
    except Exception as e:
        print(f"Error in Stage 1: {e}")
        sys.exit(1)

    # 2. Model Training
    print("\n[Stage 2/4] Model Training...")
    try:
        from train_models import train_all_models
        # This will take a while depending on EPOCHS in train_models.py
        train_all_models()
    except Exception as e:
        print(f"Error in Stage 2: {e}")
        sys.exit(1)

    # 3. Evaluation
    print("\n[Stage 3/4] Evaluation...")
    try:
        from evaluate import evaluate_best_model
        evaluate_best_model()
    except Exception as e:
        print(f"Error in Stage 3: {e}")
        sys.exit(1)

    # 4. Streamlit App
    print("\n[Stage 4/4] Launching Streamlit App...")
    try:
        # Launch streamlit as a subprocess
        streamlit_path = os.path.join('src', 'streamlit_app.py')
        print(f"Running: streamlit run {streamlit_path}")
        
        # We use subprocess.run to block, or Popen to run in background. 
        # Since this is "run.py", blocking is usually expected for a server run, 
        # but user might want to exit the script.
        # Let's run it and wait.
        subprocess.run(["streamlit", "run", streamlit_path], check=True)
        
    except KeyboardInterrupt:
        print("\nStopping Streamlit app...")
    except Exception as e:
        print(f"Error in Stage 4: {e}")
        sys.exit(1)

    print("\nPipeline Complete.")
