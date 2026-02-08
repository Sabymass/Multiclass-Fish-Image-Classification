import os
import matplotlib.pyplot as plt
import seaborn as sns
from data_loader import get_data_generators, extract_dataset
import pandas as pd
import shutil

# Config
ARTIFACT_PATH = r'C:\Users\Tuf\.gemini\antigravity\brain\5b75056a-324a-4544-8444-451f04fbc0e2\data_analysis.md'
IMAGES_DIR = r'C:\Users\Tuf\.gemini\antigravity\brain\5b75056a-324a-4544-8444-451f04fbc0e2\images'

def generate_analysis():
    # Ensure dataset is extracted
    extract_dataset()
    
    # Locate data directory (aligned with data_loader)
    data_dir = None
    extract_dir = 'dataset'
    for root, dirs, files in os.walk(extract_dir):
        if 'train' in dirs:
            data_dir = os.path.join(root, 'train')
            break
            
    if data_dir is None:
        # Fallback
        for root, dirs, files in os.walk(extract_dir):
            if dirs:
                 first_dir = os.path.join(root, dirs[0])
                 if os.path.exists(first_dir) and any(f.lower().endswith(('.png', '.jpg', '.jpeg')) for f in os.listdir(first_dir)):
                     data_dir = root
                     break
    
    if data_dir is None:
        raise ValueError("Could not find data directory structure.")

    classes = [d for d in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, d))]
    classes.sort()
    
    # Class Distribution
    data = []
    for cls in classes:
        cls_path = os.path.join(data_dir, cls)
        count = len([f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        data.append({'Class': cls, 'Count': count})
    
    df = pd.DataFrame(data)
    
    # Plot Distribution
    plt.figure(figsize=(10, 6))
    sns.barplot(x='Class', y='Count', data=df)
    plt.title('Class Distribution')
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    if not os.path.exists(IMAGES_DIR):
        os.makedirs(IMAGES_DIR)
        
    dist_plot_path = os.path.join(IMAGES_DIR, 'class_distribution.png')
    plt.savefig(dist_plot_path)
    plt.close()
    
    # Generate Markdown
    content = "# Data Analysis Report\n\n"
    content += "## Class Distribution\n\n"
    content += df.to_markdown(index=False) + "\n\n"
    content += f"![Class Distribution]({dist_plot_path})\n\n"
    content += "**Total Images:** " + str(df['Count'].sum()) + "\n\n"
    
    content += "## Sample Images\n\n"
    content += "Here are samples from each class:\n\n"
    content += "````carousel\n"
    
    for i, cls in enumerate(classes):
        cls_path = os.path.join(data_dir, cls)
        images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if images:
            sample_img = images[0]
            src_path = os.path.join(cls_path, sample_img)
            dst_path = os.path.join(IMAGES_DIR, f'{cls}_sample.jpg')
            shutil.copy(src_path, dst_path)
            
            content += f"![{cls}]({dst_path})\n"
            content += f"**{cls}**\n"
            if i < len(classes) - 1:
                content += "<!-- slide -->\n"
    
    content += "````\n"
    
    with open(ARTIFACT_PATH, 'w') as f:
        f.write(content)
    
    print(f"Artifact generated at {ARTIFACT_PATH}")

if __name__ == "__main__":
    generate_analysis()
