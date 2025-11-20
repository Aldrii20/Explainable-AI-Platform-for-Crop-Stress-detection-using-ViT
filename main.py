"""
EuroSAT Crop Stress Detection using Vision Transformer
Enhanced main script with zero cache and memory optimization for RTX 4060
"""


import os
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

import torch
import argparse
import json
import time
import gc
import psutil
from datetime import datetime
from pathlib import Path

from config import get_config, validate_config, cleanup_cache_files
from dataset import create_eurosat_loaders
from vit import create_model, count_parameters, model_size_mb
from trainer import EuroSATTrainer
from explainability import EnhancedEuroSATExplainer, create_explainer
from model_utils import ModelSaver, ModelLoader
from web_utils import WebInferenceEngine, create_flask_app

def cleanup_memory():
    """Aggressive memory cleanup"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def setup_device():
    """Setup and display device information"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n🖥️  Device: {device}")
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name()
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"🚀 GPU: {gpu_name}")
        print(f"💾 VRAM: {gpu_memory:.1f} GB")
        print(f"🔧 CUDA Version: {torch.version.cuda}")
        
        
        if "4060" in gpu_name:
            print(f"✅ RTX 4060 detected - optimizations enabled")
        elif gpu_memory < 9:
            print(f"⚠️  8GB GPU detected - memory optimizations active")
    else:
        print("⚠️  Using CPU - training will be slower")
    
    # RAM info
    ram = psutil.virtual_memory()
    print(f"🧠 RAM: {ram.total/1e9:.1f} GB total, {ram.available/1e9:.1f} GB available")
    
    if ram.available < 8e9:
        print("⚠️  Low available RAM - close other applications for optimal performance")
    
    return device

def train_mode(config, device, args):
    """Enhanced training mode with memory monitoring"""
    print("\n🚀 ENHANCED TRAINING MODE")
    print("=" * 60)
    print("🚫 ZERO CACHE - MAXIMUM MEMORY EFFICIENCY")
    print("🎯 TARGET: 85%+ ACCURACY FROM 70% BASELINE")
    print("=" * 60)
    
    
    cleanup_cache_files()
    cleanup_memory()
    
    # Create model
    print("🏗️  Creating optimized Vision Transformer model...")
    model = create_model()
    model.to(device)
    
    param_count = count_parameters(model)
    model_size = model_size_mb(model)
    estimated_vram = model_size * 4  # With gradients and optimizer
    
    print(f"📊 Model parameters: {param_count:,}")
    print(f"💾 Model size: {model_size:.1f} MB")
    print(f"🖥️ Estimated VRAM usage: {estimated_vram:.0f} MB")
    print(f"🌈 Input channels: {config['model']['num_channels']} (Sentinel-2 bands)")
    print(f"🎯 Output classes: {config['model']['num_classes']}")
    
    if estimated_vram > 6500:
        print("⚠️  High VRAM usage expected - monitoring enabled")
    
    # Create data loaders
    print("\n📚 Loading EuroSAT dataset with zero caching...")
    train_loader, val_loader, test_loader, class_names = create_eurosat_loaders()
    
    if not train_loader:
        print("❌ Failed to create data loaders")
        return False
    
    print(f"🎯 Classes: {class_names}")
    print(f"📊 Dataset splits:")
    print(f"   📚 Train: {len(train_loader.dataset)} samples ({len(train_loader)} batches)")
    print(f"   📝 Validation: {len(val_loader.dataset)} samples ({len(val_loader)} batches)")
    print(f"   🧪 Test: {len(test_loader.dataset)} samples ({len(test_loader)} batches)")
    
    # Training configuration
    print(f"\n⚙️  Enhanced Training Configuration:")
    print(f"   🔄 Epochs: {config['training']['epochs']}")
    print(f"   📦 Batch size: {config['training']['batch_size']} (effective: {config['training']['batch_size'] * config['training']['gradient_accumulation']})")
    print(f"   📈 Learning rate: {config['training']['learning_rate']}")
    print(f"   🎯 Patience: {config['training']['patience']}")
    print(f"   💾 Mixed precision: {config['training']['use_mixed_precision']}")
    print(f"   🔄 Gradient accumulation: {config['training']['gradient_accumulation']}")
    print(f"   🧹 Memory cleanup freq: {config['training']['memory_cleanup_frequency']}")
    
    # Memory check before training
    cleanup_memory()
    current_memory = torch.cuda.memory_allocated() / 1e9 if torch.cuda.is_available() else 0
    print(f"   💾 Pre-training GPU memory: {current_memory:.1f} GB")
    
    # Start training
    print(f"\n🔥 Starting enhanced training...")
    start_time = time.time()
    
    try:
        trainer = EuroSATTrainer(model, device)
        best_accuracy, deployment_dir = trainer.train(train_loader, val_loader, class_names)
        
        training_time = time.time() - start_time
        hours = int(training_time // 3600)
        minutes = int((training_time % 3600) // 60)
        
        print(f"\n🎉 Training completed successfully!")
        print(f"⏱️  Total time: {hours}h {minutes}m")
        print(f"🏆 Best validation accuracy: {best_accuracy:.4f} ({best_accuracy*100:.1f}%)")
        
        # Calculate improvement
        baseline_acc = 0.70
        improvement = (best_accuracy - baseline_acc) * 100
        print(f"📈 Improvement: +{improvement:.1f}% from {baseline_acc*100:.0f}% baseline")
        
        # Success evaluation
        if best_accuracy >= 0.85:
            print(f"🎯 SUCCESS: Target accuracy achieved! ({best_accuracy*100:.1f}% ≥ 85%)")
        elif best_accuracy >= 0.80:
            print(f"🟡 GOOD: Strong improvement achieved! ({best_accuracy*100:.1f}%)")
        else:
            print(f"🔄 PROGRESS: Improvement made, consider longer training ({best_accuracy*100:.1f}%)")
        
        print(f"💾 Model saved to: {config['model']['save_dir']}")
        print(f"📦 Deployment package: {deployment_dir}")
        print(f"🌐 Ready for web integration and sharing!")
        
        return True
        
    except Exception as e:
        print(f"❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    finally:
        # Final cleanup
        cleanup_cache_files()
        cleanup_memory()

def test_mode(config, device, args):
    """Enhanced testing mode with visualization"""
    print("\n🧪 ENHANCED TESTING MODE")
    print("=" * 40)
    
    # Check for saved model
    model_path = Path(config['model']['save_dir']) / 'best_model.pth'
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("💡 Please train the model first using: python main.py --mode train")
        return False
    
    # Load model
    print("🏗️  Loading trained model...")
    model = create_model()
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✅ Model loaded from: {model_path}")
    print(f"📊 Training epoch: {checkpoint.get('epoch', 'Unknown')}")
    print(f"🏆 Best accuracy: {checkpoint.get('val_accuracy', checkpoint.get('best_val_acc', 'Unknown')):.4f}")
    
    # Load test data
    print("\n📚 Loading test dataset...")
    _, _, test_loader, class_names = create_eurosat_loaders()
    
    if not test_loader:
        print("❌ Failed to create test data loader")
        return False
    
    print(f"🧪 Test samples: {len(test_loader.dataset)}")
    print(f"🎯 Classes: {len(class_names)}")
    
    # Run evaluation
    print("\n🔬 Running comprehensive evaluation...")
    trainer = EuroSATTrainer(model, device)
    
    start_time = time.time()
    test_loss, test_acc, test_preds, test_labels = trainer.validate(test_loader)
    eval_time = time.time() - start_time
    
    print(f"\n📊 Test Results:")
    print(f"   🎯 Overall Accuracy: {test_acc:.4f} ({test_acc*100:.1f}%)")
    print(f"   📉 Test Loss: {test_loss:.4f}")
    print(f"   ⏱️ Evaluation time: {eval_time:.1f}s")
    
    # Per-class analysis
    from sklearn.metrics import classification_report
    report = classification_report(test_labels, test_preds, target_names=class_names, output_dict=True)
    
    print(f"\n📈 Per-Class Performance:")
    for class_name in class_names:
        if class_name in report:
            precision = report[class_name]['precision']
            recall = report[class_name]['recall']
            f1 = report[class_name]['f1-score']
            print(f"   {class_name:<20}: P={precision:.3f} R={recall:.3f} F1={f1:.3f}")
    
    # Save detailed results
    results_dir = Path(config['paths']['outputs']) / 'test_results'
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save classification report
    with open(results_dir / 'test_classification_report.json', 'w') as f:
        json.dump(report, f, indent=2)
    
    print(f"💾 Detailed results saved to: {results_dir}")
    
    return True

def explain_mode(config, device, args):
    """Enhanced explainability mode with comprehensive analysis"""
    print("\n🔍 ENHANCED EXPLAINABILITY MODE")
    print("=" * 50)
    
    # Check for saved model
    model_path = Path(config['model']['save_dir']) / 'best_model.pth'
    if not model_path.exists():
        print(f"❌ Model not found: {model_path}")
        print("💡 Please train the model first using: python main.py --mode train")
        return False
    
    # Load model
    print("🏗️  Loading trained model...")
    model = create_model()
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    print(f"✅ Model loaded successfully")
    print(f"🏆 Model accuracy: {checkpoint.get('val_accuracy', checkpoint.get('best_val_acc', 'Unknown')):.4f}")
    
    # Load test data
    print("📚 Loading test dataset...")
    _, _, test_loader, class_names = create_eurosat_loaders()
    
    if not test_loader:
        print("❌ Failed to create test data loader")
        return False
    
    # Create enhanced explainer
    print("🧠 Initializing enhanced explainability engine...")
    explainer = EnhancedEuroSATExplainer(model, class_names, device)
    
    # Create explanation directory
    explanation_dir = Path(config['paths']['explanations'])
    explanation_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"🔍 Generating {args.num_samples} comprehensive explanations...")
    print(f"💾 Saving to: {explanation_dir}")
    print(f"📊 Features: Attention maps, Grad-CAM, vegetation indices, agricultural insights")
    
    sample_count = 0
    successful_explanations = 0
    
    for batch_idx, batch in enumerate(test_loader):
        if sample_count >= args.num_samples:
            break
            
        images = batch['image']
        labels = batch['label']
        image_ids = batch['image_id']
        class_names_batch = batch['class_name']
        
        for i in range(min(len(images), args.num_samples - sample_count)):
            image = images[i]
            true_label = labels[i].item()
            image_id = image_ids[i]
            true_class = class_names_batch[i]
            
            print(f"\n📊 Analyzing sample {sample_count + 1}/{args.num_samples}: {image_id}")
            print(f"   🏷️ True class: {true_class}")
            
            try:
                # Generate comprehensive explanation
                explanation_path = explanation_dir / f"explanation_{image_id}.png"
                
                print(f"   🔍 Generating comprehensive analysis...")
                fig = explainer.create_comprehensive_explanation(
                    image, 
                    save_path=explanation_path
                )
                
                # Generate detailed report
                report = explainer.generate_report(image, image_id)
                report_path = explanation_dir / f"report_{image_id}.json"
                
                with open(report_path, 'w') as f:
                    json.dump(report, f, indent=2)
                
                print(f"   💾 Explanation saved: {explanation_path.name}")
                print(f"   📄 Report saved: {report_path.name}")
                
                # Show prediction info
                pred_class = report['prediction']['class']
                confidence = report['prediction']['confidence']
                is_correct = pred_class == true_class
                
                print(f"   🎯 Predicted: {pred_class} ({confidence:.3f})")
                print(f"   ✅ Correct: {'YES' if is_correct else 'NO'}")
                
                successful_explanations += 1
                
            except Exception as e:
                print(f"   ❌ Error generating explanation: {e}")
            
            sample_count += 1
            
            # Memory cleanup after each explanation
            if sample_count % 2 == 0:
                cleanup_memory()
            
            if sample_count >= args.num_samples:
                break
    
    print(f"\n✅ Generated {successful_explanations}/{sample_count} successful explanations")
    print(f"📁 All files saved to: {explanation_dir}")
    print(f"🔬 Analysis includes: RGB/False-color composites, attention maps, vegetation indices, agricultural recommendations")
    
    return True

def deploy_mode(config, device, args):
    """Enhanced deployment mode"""
    print("\n🌐 DEPLOYMENT MODE")
    print("=" * 40)
    
    deployment_dir = Path(config['model']['save_dir']) / 'deployment'
    if not deployment_dir.exists():
        print(f"❌ Deployment package not found: {deployment_dir}")
        print("💡 Please train the model first to create deployment package")
        return False
    
    print(f"📦 Using deployment package: {deployment_dir}")
    
    # Check deployment package contents
    required_files = ['model_weights.pth', 'metadata.json']
    missing_files = []
    
    for file in required_files:
        if not (deployment_dir / file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"❌ Missing deployment files: {missing_files}")
        return False
    
    # Load metadata
    with open(deployment_dir / 'metadata.json', 'r') as f:
        metadata = json.load(f)
    
    print(f"📊 Model accuracy: {metadata.get('val_accuracy', 'Unknown'):.4f}")
    print(f"🎯 Classes: {len(metadata.get('class_names', []))}")
    print(f"📅 Created: {metadata.get('timestamp', 'Unknown')}")
    
    try:
        # Create Flask app
        print(f"\n🚀 Starting web service...")
        app = create_flask_app(deployment_dir)
        
        print(f"🌐 Server starting at: http://localhost:5000")
        print(f"\n📋 Available API endpoints:")
        print(f"   GET  /health         - Health check")
        print(f"   GET  /info           - Model information")
        print(f"   POST /predict        - Single image prediction")
        print(f"   POST /batch_predict  - Batch predictions")
        print(f"   POST /explain        - Explainable predictions")
        
        print(f"\n🔥 Starting Flask server...")
        print(f"💡 Press Ctrl+C to stop the server")
        
        app.run(host='0.0.0.0', port=5000, debug=False)
        
    except Exception as e:
        print(f"❌ Error starting deployment: {e}")
        return False
    
    return True

def main():
    """Enhanced main entry point"""
    print("🛰️  EuroSAT Vision Transformer for Crop Stress Detection")
    print("🚀 Enhanced version with zero cache and memory optimization")
    print("🖥️  Optimized for RTX 4060 8GB + 16GB RAM")
    print("=" * 70)
    
    # Parse arguments
    parser = argparse.ArgumentParser(
        description='EuroSAT Crop Stress Detection using Vision Transformer',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --mode train --epochs 60 --batch_size 8
  python main.py --mode test
  python main.py --mode explain --num_samples 10
  python main.py --mode deploy
        """
    )
    
    parser.add_argument(
        '--mode', 
        type=str, 
        choices=['train', 'test', 'explain', 'deploy'], 
        default='train',
        help='Operation mode (default: train)'
    )
    parser.add_argument(
        '--epochs', 
        type=int, 
        default=None,
        help='Number of training epochs (default: from config)'
    )
    parser.add_argument(
        '--batch_size', 
        type=int, 
        default=None,
        help='Batch size for training (default: from config)'
    )
    parser.add_argument(
        '--num_samples', 
        type=int, 
        default=5,
        help='Number of samples to explain (default: 5)'
    )
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=None,
        help='Override learning rate'
    )
    
    args = parser.parse_args()
    
    # Initial cleanup
    cleanup_cache_files()
    
    # Validate configuration
    print("🔧 Validating configuration...")
    config = validate_config()
    if not config:
        print("❌ Configuration validation failed")
        return 1
    
    # Override config with command line arguments
    if args.epochs:
        config['training']['epochs'] = args.epochs
        print(f"⚙️  Epochs overridden: {args.epochs}")
    
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
        print(f"⚙️  Batch size overridden: {args.batch_size}")
    
    if args.learning_rate:
        config['training']['learning_rate'] = args.learning_rate
        print(f"⚙️  Learning rate overridden: {args.learning_rate}")
    
    # Setup device
    device = setup_device()
    
    # Run selected mode
    success = False
    start_time = time.time()
    
    try:
        if args.mode == 'train':
            success = train_mode(config, device, args)
        elif args.mode == 'test':
            success = test_mode(config, device, args)
        elif args.mode == 'explain':
            success = explain_mode(config, device, args)
        elif args.mode == 'deploy':
            success = deploy_mode(config, device, args)
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Operation interrupted by user")
        return 1
    except Exception as e:
        print(f"\n❌ Error during {args.mode} mode: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    finally:
        # Final cleanup
        cleanup_cache_files()
        cleanup_memory()
    
    # Print completion message
    elapsed_time = time.time() - start_time
    hours = int(elapsed_time // 3600)
    minutes = int((elapsed_time % 3600) // 60)
    seconds = int(elapsed_time % 60)
    
    if success:
        print(f"\n🎉 {args.mode.upper()} mode completed successfully!")
        print(f"⏱️  Total time: {hours}h {minutes}m {seconds}s")
        print("🌾🛰️ EuroSAT Vision Transformer ready for Sentinel-2 crop stress detection!")
        print("📦 Model ready for sharing with deployment package!")
        return 0
    else:
        print(f"\n❌ {args.mode.upper()} mode failed")
        return 1

if __name__ == "__main__":
    exit(main())
