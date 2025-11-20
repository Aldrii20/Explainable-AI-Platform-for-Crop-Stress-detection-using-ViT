import torch
import json
import pickle
from pathlib import Path
from datetime import datetime
import shutil
from config import get_config

class ModelSaver:
    def __init__(self, save_dir):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
    def save_checkpoint(self, model, optimizer, scheduler, epoch, metrics, is_best=False):
        """Save complete training checkpoint"""
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
            'metrics': metrics,
            'timestamp': datetime.now().isoformat(),
            'config': get_config()
        }
        
        # Save regular checkpoint
        checkpoint_path = self.save_dir / f'checkpoint_epoch_{epoch}.pth'
        torch.save(checkpoint, checkpoint_path)
        
        # Save best model
        if is_best:
            best_path = self.save_dir / 'best_model.pth'
            torch.save(checkpoint, best_path)
            print(f"💾 Best model saved: {best_path}")
            
            # Save deployment-ready model
            self.save_for_deployment(model, metrics)
            
        return checkpoint_path
    
    def save_for_deployment(self, model, metrics):
        """Save model optimized for deployment"""
        
        # Create deployment directory
        deploy_dir = self.save_dir / 'deployment'
        deploy_dir.mkdir(exist_ok=True)
        
        # Save model weights only (smaller file)
        model_path = deploy_dir / 'model_weights.pth'
        torch.save(model.state_dict(), model_path)
        
        # Save model metadata
        metadata = {
            'model_class': model.__class__.__name__,
            'model_config': get_config()['model'],
            'training_metrics': metrics,
            'input_shape': [13, 64, 64],  # [channels, height, width]
            'num_classes': get_config()['model']['num_classes'],
            'class_names': get_config()['classes']['names'],
            'deployment_ready': True,
            'timestamp': datetime.now().isoformat()
        }
        
        with open(deploy_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save preprocessing info
        preprocessing = {
            'normalization': {
                'method': 'eurosat_standard',
                'range': [0, 1],
                'formula': 'pixel_value / 10000.0'
            },
            'input_bands': [
                'Coastal', 'Blue', 'Green', 'Red', 'RedEdge1',
                'RedEdge2', 'RedEdge3', 'NIR', 'NarrowNIR', 
                'WaterVapor', 'Cirrus', 'SWIR1', 'SWIR2'
            ]
        }
        
        with open(deploy_dir / 'preprocessing.json', 'w') as f:
            json.dump(preprocessing, f, indent=2)
            
        print(f"🚀 Deployment package created: {deploy_dir}")
        return deploy_dir
    
    def save_onnx_model(self, model, example_input, model_name="eurosat_vit"):
        """Export model to ONNX format for web deployment"""
        try:
            import onnx
            import onnxruntime
            
            model.eval()
            onnx_path = self.save_dir / f'{model_name}.onnx'
            
            torch.onnx.export(
                model,
                example_input,
                onnx_path,
                export_params=True,
                opset_version=11,
                do_constant_folding=True,
                input_names=['multispectral_image'],
                output_names=['class_probabilities'],
                dynamic_axes={
                    'multispectral_image': {0: 'batch_size'},
                    'class_probabilities': {0: 'batch_size'}
                }
            )
            
            # Verify ONNX model
            onnx_model = onnx.load(onnx_path)
            onnx.checker.check_model(onnx_model)
            
            print(f"📤 ONNX model exported: {onnx_path}")
            return onnx_path
            
        except ImportError:
            print("⚠️ ONNX not installed. Install with: pip install onnx onnxruntime")
            return None

class ModelLoader:
    def __init__(self, model_class):
        self.model_class = model_class
        
    def load_checkpoint(self, checkpoint_path, device='cpu'):
        """Load complete training checkpoint"""
        
        checkpoint = torch.load(checkpoint_path, map_location=device)
        
        model = self.model_class()
        model.load_state_dict(checkpoint['model_state_dict'])
        model.to(device)
        model.eval()
        
        print(f"✅ Model loaded from: {checkpoint_path}")
        print(f"📊 Training epoch: {checkpoint['epoch']}")
        print(f"🎯 Best accuracy: {checkpoint['metrics'].get('val_accuracy', 'N/A')}")
        
        return model, checkpoint
    
    def load_for_inference(self, weights_path, device='cpu'):
        """Load model weights only for inference"""
        
        model = self.model_class()
        model.load_state_dict(torch.load(weights_path, map_location=device))
        model.to(device)
        model.eval()
        
        print(f"🚀 Model ready for inference: {weights_path}")
        return model
    
    def load_deployment_package(self, deploy_dir, device='cpu'):
        """Load complete deployment package"""
        
        deploy_dir = Path(deploy_dir)
        
        # Load metadata
        with open(deploy_dir / 'metadata.json', 'r') as f:
            metadata = json.load(f)
            
        # Load preprocessing info
        with open(deploy_dir / 'preprocessing.json', 'r') as f:
            preprocessing = json.load(f)
        
        # Load model
        model = self.load_for_inference(deploy_dir / 'model_weights.pth', device)
        
        return model, metadata, preprocessing
