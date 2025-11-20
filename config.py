"""
Configuration optimized for RTX 4060 8GB VRAM + 16GB RAM - NO CACHE FILES
"""
import os
from pathlib import Path


os.environ['PYTHONDONTWRITEBYTECODE'] = '1'  
os.environ['TOKENIZERS_PARALLELISM'] = 'false'  
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'  
os.environ['TRANSFORMERS_CACHE'] = str(Path.cwd() / '.temp_cache')  


BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"


DATASET_PATH = Path(r"data\eurosat\ds\images\remote_sensing\otherDatasets\sentinel_2\tif")


for dir_path in [DATA_DIR, MODEL_DIR, OUTPUT_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

CONFIG = {
    
    'data': {
        'dataset_path': str(DATASET_PATH),
        'image_size': 64,
        'num_workers': 4,  
        'pin_memory': False,  
        'prefetch_factor': 2,  
        'persistent_workers': False, 
        'use_all_bands': True,
        'cache_images': False,  
        'preload_data': False,  
    },
    
    
    'model': {
        'backbone': 'vit_small_patch16_224',
        'num_classes': 10,
        'num_channels': 13,
        'pretrained': False,
        'dropout_rate': 0.2,
        'attention_dropout': 0.15,
        'path_drop_rate': 0.1,
        'spectral_attention': True,
        'vegetation_indices': True,
        'hidden_dim': 384,  
        'mlp_ratio': 3,
        'save_dir': str(MODEL_DIR / "checkpoints"),
        'checkpoint_memory_efficient': True, 
    },
    
    
    'training': {
        'batch_size': 8,    
        'gradient_accumulation': 4,  
        'epochs': 60,
        'learning_rate': 2e-4,
        'min_lr': 1e-6,
        'weight_decay': 0.05,
        'warmup_epochs': 8,
        'use_mixed_precision': True,  
        'gradient_clipping': 1.0,
        'save_every': 10,   
        'patience': 20,
        'label_smoothing': 0.1,
        'focal_loss_weight': 0.3,
        'early_stopping': True,
        'reduce_lr_patience': 8,
        'cosine_restart_epochs': 15,
        'memory_cleanup_frequency': 20,  
        'checkpoint_cleanup': True, 
    },
    
    
    'memory': {
        'max_ram_usage_gb': 12,  
        'enable_memory_monitoring': True,
        'auto_cleanup': True,
        'clear_cache_frequency': 50,  
        'gc_frequency': 100,  
    },
    
    
    'augmentation': {
        'horizontal_flip': 0.5,
        'vertical_flip': 0.5,
        'rotation': 45,
        'brightness_contrast': 0.2,
        'gamma_adjustment': 0.1,
        'gaussian_noise': 0.1,
        'elastic_transform': 0.2,  
        'grid_distortion': 0.15,   
        'coarse_dropout': 0.2,    
        'atmospheric_variation': 0.15,
        'spectral_shift': 0.1,
        'mixup_alpha': 0.2,        
    },
    
    
    'classes': {
        'names': [
            'AnnualCrop', 'Forest', 'HerbaceousVegetation', 
            'Highway', 'Industrial', 'Pasture', 
            'PermanentCrop', 'Residential', 'River', 'SeaLake'
        ],
        'class_to_idx': {
            'AnnualCrop': 0, 'Forest': 1, 'HerbaceousVegetation': 2,
            'Highway': 3, 'Industrial': 4, 'Pasture': 5,
            'PermanentCrop': 6, 'Residential': 7, 'River': 8, 'SeaLake': 9
        }
    },
    
    # Paths
    'paths': {
        'models': str(MODEL_DIR),
        'outputs': str(OUTPUT_DIR),
        'explanations': str(OUTPUT_DIR / "explanations"),
        'predictions': str(OUTPUT_DIR / "predictions"),
        'deployment': str(MODEL_DIR / "deployment"),
        'temp_cache': str(Path.cwd() / '.temp_cache'),  # Temporary only
    }
}

def cleanup_cache_files():
    """Clean up any existing cache files"""
    import shutil
    import glob
    
    # Patterns to clean
    cache_patterns = [
        '**/__pycache__',
        '**/*.pyc',
        '**/*.pyo',
        '**/.pytest_cache',
        '**/wandb',
        '**/.cache',
        '.temp_cache'
    ]
    
    for pattern in cache_patterns:
        for cache_path in Path('.').rglob(pattern):
            if cache_path.exists():
                try:
                    if cache_path.is_file():
                        cache_path.unlink()
                    else:
                        shutil.rmtree(cache_path)
                    print(f"🧹 Cleaned: {cache_path}")
                except:
                    pass  # Ignore permission errors

def get_config():
    return CONFIG.copy()

def validate_config():
    """Validate configuration and clean cache"""
    import psutil
    import torch
    
    # Clean existing cache files
    cleanup_cache_files()
    
    config = get_config()
    dataset_path = Path(config['data']['dataset_path'])
    
    print(f"🔍 Checking dataset path: {dataset_path}")
    
    if not dataset_path.exists():
        print(f"❌ Dataset path does not exist: {dataset_path}")
        return None
    
    # Check for class folders
    class_folders = [d for d in dataset_path.iterdir() if d.is_dir()]
    
    if class_folders:
        print(f"✅ Dataset path exists with {len(class_folders)} folders:")
        total_images = 0
        
        for folder in class_folders:
            tif_count = len(list(folder.glob("*.tif")))
            total_images += tif_count
            print(f"   📁 {folder.name}: {tif_count} images")
        
        print(f"🎯 Total images: {total_images}")
    else:
        print("❌ No class folders found")
    
    # Check system resources
    ram = psutil.virtual_memory()
    print(f"🧠 RAM: {ram.total/1e9:.1f} GB total, {ram.available/1e9:.1f} GB available")
    
    if torch.cuda.is_available():
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🖥️ GPU Memory: {gpu_memory:.1f} GB")
        if gpu_memory < 7.5:
            print("⚠️ Warning: Less than 8GB GPU memory detected")
    
    # Memory warnings
    if ram.available < 8e9:  # Less than 8GB available
        print("⚠️ Warning: Low available RAM - consider closing other applications")
    
    print("✅ Configuration validated - NO CACHE FILES ENABLED")
    return config

if __name__ == "__main__":
    validate_config()
