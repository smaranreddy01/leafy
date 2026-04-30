import kagglehub
import shutil
import os

print("📥 Downloading the original 5MB Chili dataset from Kaggle...")
try:
    path = kagglehub.dataset_download("dhenyd/chili-plant-disease")
    print(f"✅ Downloaded to: {path}")
    
    target_dir = "./data"
    
    # If the dataset is nested inside another folder in the download, find the actual class folders
    # Usually it downloads directly, but we want to make sure we get the folders like "healthy", "leaf curl", etc.
    source_dir = path
    
    # Check if there is a single top-level folder inside the download
    items = os.listdir(path)
    if len(items) == 1 and os.path.isdir(os.path.join(path, items[0])):
        source_dir = os.path.join(path, items[0])
        
    print(f"📦 Copying images to {target_dir}...")
    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)
        
    shutil.copytree(source_dir, target_dir)
    print("🎉 All done! The images are now in your ./data folder.")
except Exception as e:
    print(f"❌ Error downloading dataset: {e}")
