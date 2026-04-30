import os
import shutil
import kagglehub

# The specific Chili classes we want
CHILI_CLASSES = [
    "Chili___healthy",
    "Chili___leaf curl",
    "Chili___leaf spot",
    "Chili___whitefly",
    "Chili___yellowish"
]

DATASET_HANDLE = "ayyappaswamythati/plant-disease-classification-training-dataset"
TARGET_DIR = "./data"

def download_chili_classes():
    print(f"Ensuring target directory exists: {TARGET_DIR}")
    os.makedirs(TARGET_DIR, exist_ok=True)
    
    print(f"Downloading dataset files from Kaggle...")
    
    for cls_name in CHILI_CLASSES:
        print(f"\n--- Fetching {cls_name} ---")
        try:
            # We attempt to download just the specific class folder.
            # Kagglehub will download just this path if it exists in the dataset.
            downloaded_path = kagglehub.dataset_download(
                DATASET_HANDLE,
                path=cls_name
            )
            
            # The downloaded_path will be the path to the downloaded folder in the cache
            target_cls_dir = os.path.join(TARGET_DIR, cls_name)
            
            # If the target directory already exists, we might want to clear it or skip
            if os.path.exists(target_cls_dir):
                print(f"Directory {target_cls_dir} already exists. Skipping copy.")
                continue
                
            print(f"Copying {downloaded_path} to {target_cls_dir}")
            shutil.copytree(downloaded_path, target_cls_dir)
            print(f"Successfully prepared {cls_name}")
            
        except Exception as e:
            print(f"Failed to fetch {cls_name}. It might not exist in this dataset or path might be different.")
            print(f"Error: {e}")
            
    print("\n✅ Download process finished. Check the ./data directory.")

if __name__ == "__main__":
    download_chili_classes()
