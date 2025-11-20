import sys
from pathlib import Path
import os

# Disable all caching
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
import rasterio
import cv2
from config import get_config
import gc
import psutil
import weakref

class MemoryEfficientEuroSATDataset(Dataset):
    """Zero-caching, memory-efficient dataset for RTX 4060 + 16GB RAM"""
    
    def __init__(self, image_paths, labels, class_names, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.class_names = class_names
        self.transform = transform
        
        # NO CACHING - Everything loaded on demand
        print(f"📊 Dataset created: {len(image_paths)} samples (NO CACHING)")
        
    def __len__(self):
        return len(self.image_paths)
    
    def _load_image_memory_efficient(self, img_path):
        """Ultra memory-efficient image loading"""
        try:
            # Use context manager to ensure file closure
            with rasterio.open(img_path) as src:
                # Read directly as float32 to avoid extra copies
                image = src.read().astype(np.float32)
                
                # Immediate normalization in-place
                np.clip(image, 0, 10000, out=image)  # In-place clipping
                image *= 0.0001  # In-place scaling (equivalent to /10000)
                
                # Direct transpose to HWC
                image = np.moveaxis(image, 0, -1)  # More memory efficient than transpose
                
            return image
            
        except Exception as e:
            print(f"❌ Error loading {img_path}: {e}")
            # Return minimal memory footprint error image
            return np.zeros((64, 64, 13), dtype=np.float32)
    
    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        class_name = self.class_names[idx]
        
        # Load image with immediate memory cleanup
        image = self._load_image_memory_efficient(img_path)
        
        # Apply transforms immediately
        if self.transform:
            try:
                transformed = self.transform(image=image)
                image_tensor = transformed['image']
            except Exception as e:
                print(f"⚠️ Transform error for {img_path}: {e}")
                # Fallback: direct tensor conversion
                image_tensor = torch.FloatTensor(image.transpose(2, 0, 1))
        else:
            image_tensor = torch.FloatTensor(image.transpose(2, 0, 1))
        
        # Explicit cleanup
        del image
        
        return {
            'image': image_tensor,
            'label': torch.LongTensor([label]),
            'class_name': class_name,
            'image_id': Path(img_path).stem
        }

def get_memory_efficient_transforms(phase='train'):
    """Memory-efficient transforms with reduced complexity"""
    config = get_config()
    aug_config = config['augmentation']
    
    if phase == 'train':
        return A.Compose([
            # Essential geometric augmentations only
            A.HorizontalFlip(p=aug_config['horizontal_flip']),
            A.VerticalFlip(p=aug_config['vertical_flip']),
            A.RandomRotate90(p=0.5),
            
            # Reduced complexity transforms
            A.Affine(
                translate_percent=0.05,  # Reduced for memory
                scale=(0.95, 1.05),      # Reduced range
                rotate=(-30, 30),        # Reduced range
                p=0.4,                   # Reduced probability
                mode=cv2.BORDER_REFLECT
            ),
            
            # Essential photometric augmentations
            A.RandomBrightnessContrast(
                brightness_limit=0.15,
                contrast_limit=0.15,
                p=0.3  # Reduced probability
            ),
            
            # Minimal noise
            A.GaussNoise(
                var_limit=(5.0, 10.0),  # Reduced variance
                p=0.2
            ),
            
            # Single advanced augmentation
            A.CoarseDropout(
                max_holes=4,    # Reduced
                max_height=6,   # Reduced
                max_width=6,    # Reduced
                min_holes=1,
                min_height=3,
                min_width=3,
                fill_value=0,
                p=0.2  # Reduced probability
            ),
            
            ToTensorV2()
        ])
    else:
        # Validation/test: no augmentation
        return A.Compose([ToTensorV2()])

def monitor_memory():
    """Monitor current memory usage"""
    ram = psutil.virtual_memory()
    ram_used_gb = (ram.total - ram.available) / 1e9
    ram_percent = ram.percent
    
    gpu_memory = 0
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.memory_allocated() / 1e9
    
    return ram_used_gb, ram_percent, gpu_memory

def cleanup_memory():
    """Aggressive memory cleanup"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def create_memory_efficient_eurosat_loaders():
    """Create ultra memory-efficient data loaders"""
    config = get_config()
    dataset_path = Path(config['data']['dataset_path'])
    
    if not dataset_path.exists():
        print("❌ EuroSAT dataset not found!")
        return None, None, None, None
    
    print("🔧 Creating memory-efficient EuroSAT data loaders...")
    print("🚫 NO CACHING - All data loaded on-demand")
    
    # Monitor initial memory
    ram_used, ram_percent, gpu_memory = monitor_memory()
    print(f"💾 Initial memory: RAM {ram_used:.1f}GB ({ram_percent:.1f}%), GPU {gpu_memory:.1f}GB")
    
    # Collect all samples efficiently
    all_paths = []
    all_labels = []
    all_class_names = []
    
    class_to_idx = config['classes']['class_to_idx']
    
    for class_name in config['classes']['names']:
        class_folder = dataset_path / class_name
        if class_folder.exists():
            # Use generator for memory efficiency
            tif_files = list(class_folder.glob("*.tif"))
            print(f"📁 {class_name}: {len(tif_files)} images")
            
            # Add to lists
            all_paths.extend(str(f) for f in tif_files)
            all_labels.extend([class_to_idx[class_name]] * len(tif_files))
            all_class_names.extend([class_name] * len(tif_files))
            
            # Cleanup
            del tif_files
    
    print(f"📊 Total samples: {len(all_paths)}")
    
    # Stratified split with memory monitoring
    print("🔄 Creating train/val/test splits...")
    
    train_paths, temp_paths, train_labels, temp_labels, train_names, temp_names = train_test_split(
        all_paths, all_labels, all_class_names,
        test_size=0.3, stratify=all_labels, random_state=42
    )
    
    val_paths, test_paths, val_labels, test_labels, val_names, test_names = train_test_split(
        temp_paths, temp_labels, temp_names,
        test_size=0.5, stratify=temp_labels, random_state=42
    )
    
    # Cleanup intermediate variables
    del all_paths, all_labels, all_class_names
    del temp_paths, temp_labels, temp_names
    cleanup_memory()
    
    print(f"📚 Train: {len(train_paths)} | 📝 Val: {len(val_paths)} | 🧪 Test: {len(test_paths)}")
    
    # Create datasets - NO CACHING
    train_dataset = MemoryEfficientEuroSATDataset(
        train_paths, train_labels, train_names,
        transform=get_memory_efficient_transforms('train')
    )
    
    val_dataset = MemoryEfficientEuroSATDataset(
        val_paths, val_labels, val_names,
        transform=get_memory_efficient_transforms('val')
    )
    
    test_dataset = MemoryEfficientEuroSATDataset(
        test_paths, test_labels, test_names,
        transform=get_memory_efficient_transforms('test')
    )
    
    # Create memory-efficient data loaders
    batch_size = config['training']['batch_size']
    num_workers = config['data']['num_workers']
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,  # Disabled to save RAM
        drop_last=True,
        persistent_workers=False,  # Disabled to save RAM
        prefetch_factor=2  # Minimal prefetching
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=False,
        prefetch_factor=2
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        prefetch_factor=2
    )
    
    # Final memory cleanup
    cleanup_memory()
    
    # Monitor final memory
    ram_used, ram_percent, gpu_memory = monitor_memory()
    print(f"💾 Final memory: RAM {ram_used:.1f}GB ({ram_percent:.1f}%), GPU {gpu_memory:.1f}GB")
    
    if ram_percent > 75:
        print("⚠️ WARNING: High RAM usage detected!")
    
    return train_loader, val_loader, test_loader, config['classes']['names']

# Alias for compatibility
create_eurosat_loaders = create_memory_efficient_eurosat_loaders

if __name__ == "__main__":
    # Test data loading with memory monitoring
    print("🧪 Testing memory-efficient data loading...")
    
    train_loader, val_loader, test_loader, class_names = create_eurosat_loaders()
    
    if train_loader:
        print("✅ Data loaders created successfully!")
        
        # Test one batch
        print("📦 Testing batch loading...")
        batch = next(iter(train_loader))
        print(f"   Image batch shape: {batch['image'].shape}")
        print(f"   Label batch shape: {batch['label'].shape}")
        
        # Memory check after batch
        ram_used, ram_percent, gpu_memory = monitor_memory()
        print(f"💾 After batch: RAM {ram_used:.1f}GB ({ram_percent:.1f}%), GPU {gpu_memory:.1f}GB")
        
        # Cleanup
        del batch
        cleanup_memory()
        print("🧹 Memory cleaned after test")
