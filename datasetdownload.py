import os
import requests
import zipfile
from pathlib import Path
from tqdm import tqdm

def download_eurosat():
    """Download and extract EuroSAT dataset using Python"""
    
    # Create directories
    data_dir = Path("data/eurosat")
    data_dir.mkdir(parents=True, exist_ok=True)
    
    # EuroSAT download URL
    url = "http://madm.dfki.de/files/sentinel/EuroSATallBands.zip"
    zip_path = data_dir / "EuroSATallBands.zip"
    
    # Check if already exists
    if (data_dir / "AnnualCrop").exists():
        print("✅ EuroSAT dataset already exists!")
        return
    
    print("📥 Downloading EuroSAT dataset...")
    print(f"📍 URL: {url}")
    print(f"💾 Destination: {data_dir}")
    
    try:
        # Download with progress bar
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(zip_path, 'wb') as file, tqdm(
            desc="Downloading",
            total=total_size,
            unit='B',
            unit_scale=True,
            unit_divisor=1024,
        ) as pbar:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    size = file.write(chunk)
                    pbar.update(size)
        
        print("📦 Extracting dataset...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        
        # Clean up zip file
        zip_path.unlink()
        
        print("✅ EuroSAT dataset downloaded and extracted successfully!")
        
        # Verify extraction
        class_folders = [d for d in data_dir.iterdir() if d.is_dir()]
        print(f"📁 Found {len(class_folders)} class folders:")
        for folder in class_folders:
            sample_count = len(list(folder.glob("*.tif")))
            print(f"   {folder.name}: {sample_count} samples")
            
    except Exception as e:
        print(f"❌ Error downloading dataset: {e}")
        print("💡 Try downloading manually from: http://madm.dfki.de/files/sentinel/EuroSATallBands.zip")

if __name__ == "__main__":
    download_eurosat()
