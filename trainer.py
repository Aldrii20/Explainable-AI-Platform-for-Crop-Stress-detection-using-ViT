import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm
import time
from pathlib import Path
from config import get_config
import gc
import pickle
from datetime import datetime
import os

# Disable cache files
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

class FocalLoss(nn.Module):
    def __init__(self, alpha=1, gamma=2):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        ce_loss = nn.functional.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1-pt)**self.gamma * ce_loss
        return focal_loss.mean()

class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        
    def forward(self, x, target):
        confidence = 1. - self.smoothing
        logprobs = nn.functional.log_softmax(x, dim=-1)
        nll_loss = -logprobs.gather(dim=-1, index=target.unsqueeze(1))
        nll_loss = nll_loss.squeeze(1)
        smooth_loss = -logprobs.mean(dim=-1)
        loss = confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()

def diagnose_cuda():
    """Diagnose CUDA issues"""
    print("🔍 CUDA Diagnostics:")
    print("=" * 40)
    
    import torch
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA compiled version: {torch.version.cuda}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"GPU count: {torch.cuda.device_count()}")
        print(f"Current GPU: {torch.cuda.current_device()}")
        print(f"GPU name: {torch.cuda.get_device_name()}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        return True
    else:
        print("❌ CUDA Issues Detected:")
        print("🔧 Fix: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121")
        return False

class EuroSATTrainer:
    """RTX 4060 trainer - NO intermediate saves, ONLY final pickle"""
    
    def __init__(self, model, device='cuda'):
        self.config = get_config()
        
        # Diagnose CUDA first
        if not diagnose_cuda():
            raise RuntimeError("❌ CUDA setup required for RTX 4060")
        
        self.device = torch.device('cuda:0')
        
        # RTX 4060 optimizations
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        
        self.model = model.to(self.device)
        
        print(f"🚀 RTX 4060 Mode: GPU-Only Training")
        print(f"🖥️ GPU: {torch.cuda.get_device_name()}")
        print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        print(f"🚫 NO INTERMEDIATE SAVES - Final pickle only")
        
        # Loss functions
        self.ce_criterion = LabelSmoothingCrossEntropy(smoothing=0.1)
        self.focal_criterion = FocalLoss(alpha=1, gamma=2)
        
        # Optimizer
        self.optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config['training']['learning_rate'],
            weight_decay=self.config['training']['weight_decay'],
            eps=1e-8,
            betas=(0.9, 0.999)
        )
        
        # FIXED: Simple epoch-based scheduler (no step counting issues)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=self.config['training']['epochs'],
            eta_min=1e-6
        )
        
        # Mixed precision for RTX 4060
        self.scaler = torch.cuda.amp.GradScaler()
        
        # Create save directory
        self.save_dir = Path(self.config['model']['save_dir'])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # Training tracking - MINIMAL
        self.best_val_acc = 0
        self.best_epoch = 0
        self.best_model_state = None  # Only store the best model in memory
        self.patience_counter = 0
        self.start_time = time.time()
        
        # Only track essential metrics for final report
        self.training_log = []
        
        print(f"⚡ RTX 4060 optimizations active")
        print(f"🔥 Mixed precision enabled")
        print(f"💾 Zero intermediate saves")
        print(f"📊 Simple cosine annealing scheduler")
    
    def gpu_cleanup(self):
        """RTX 4060 cache management"""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        gc.collect()
    
    def train_epoch(self, train_loader, epoch):
        """RTX 4060 optimized training epoch"""
        self.model.train()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        gradient_accumulation = self.config['training']['gradient_accumulation']
        
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        
        for batch_idx, batch in enumerate(progress_bar):
            images = batch['image'].to(self.device, non_blocking=True)
            labels = batch['label'].squeeze().to(self.device, non_blocking=True)
            
            # Mixed precision forward
            with torch.cuda.amp.autocast():
                outputs = self.model(images)
                ce_loss = self.ce_criterion(outputs, labels)
                focal_loss = self.focal_criterion(outputs, labels)
                loss = 0.7 * ce_loss + 0.3 * focal_loss
                loss = loss / gradient_accumulation
            
            # Scaled backward
            self.scaler.scale(loss).backward()
            
            if (batch_idx + 1) % gradient_accumulation == 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                # REMOVED: self.scheduler.step() - this was causing the error
            
            total_loss += loss.item() * gradient_accumulation
            
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
            # Progress with GPU memory
            gpu_memory = torch.cuda.memory_allocated() / 1e9
            progress_bar.set_postfix({
                'loss': f'{loss.item() * gradient_accumulation:.4f}',
                'GPU': f'{gpu_memory:.1f}GB',
                'lr': f'{self.optimizer.param_groups[0]["lr"]:.2e}'
            })
            
            del images, labels, outputs, loss, ce_loss, focal_loss
            
            # Periodic cleanup
            if batch_idx % 50 == 0:
                self.gpu_cleanup()
        
        accuracy = accuracy_score(all_labels, all_preds)
        avg_loss = total_loss / len(train_loader)
        
        del all_preds, all_labels
        self.gpu_cleanup()
        
        return avg_loss, accuracy
    
    def validate(self, val_loader):
        """RTX 4060 optimized validation"""
        self.model.eval()
        total_loss = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                images = batch['image'].to(self.device, non_blocking=True)
                labels = batch['label'].squeeze().to(self.device, non_blocking=True)
                
                with torch.cuda.amp.autocast():
                    outputs = self.model(images)
                    loss = self.ce_criterion(outputs, labels)
                
                total_loss += loss.item()
                _, preds = torch.max(outputs, 1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                del images, labels, outputs, loss
        
        accuracy = accuracy_score(all_labels, all_preds)
        avg_loss = total_loss / len(val_loader)
        
        return avg_loss, accuracy, all_preds, all_labels
    
    def save_final_pickle_only(self, final_metrics):
        """Save ONLY the final model as comprehensive pickle"""
        
        print(f"\n💾 Saving final model as pickle...")
        
        # Complete model package
        final_model_package = {
            # Model essentials
            'model_state_dict': self.best_model_state,
            'model_config': self.config['model'],
            'training_config': self.config['training'],
            
            # Performance metrics
            'best_accuracy': self.best_val_acc,
            'best_epoch': self.best_epoch,
            'final_metrics': final_metrics,
            'training_log': self.training_log,
            
            # Training info
            'total_training_time_hours': (time.time() - self.start_time) / 3600,
            'improvement_from_baseline': (self.best_val_acc - 0.7) * 100,
            'target_achieved': self.best_val_acc >= 0.85,
            
            # Model info
            'class_names': self.config['classes']['names'],
            'input_channels': self.config['model']['num_channels'],
            'num_classes': self.config['model']['num_classes'],
            
            # System info
            'gpu_name': torch.cuda.get_device_name(),
            'cuda_version': torch.version.cuda,
            'pytorch_version': torch.__version__,
            
            # Timestamp
            'training_completed': datetime.now().isoformat(),
            'trained_on': 'RTX_4060'
        }
        
        # Save as pickle - ONLY final save
        final_pickle_path = self.save_dir / 'eurosat_vit_final_rtx4060.pkl'
        
        with open(final_pickle_path, 'wb') as f:
            pickle.dump(final_model_package, f, protocol=pickle.HIGHEST_PROTOCOL)
        
        print(f"✅ Final model saved: {final_pickle_path}")
        print(f"📦 File size: {final_pickle_path.stat().st_size / 1e6:.1f} MB")
        print(f"🎯 Best accuracy: {self.best_val_acc:.4f} ({self.best_val_acc*100:.1f}%)")
        
        return final_pickle_path
    
    def train(self, train_loader, val_loader, class_names):
        """Main training loop - NO intermediate saves"""
        epochs = self.config['training']['epochs']
        patience = self.config['training']['patience']
        
        print(f"\n🚀 Starting RTX 4060 training - {epochs} epochs")
        print(f"🎯 Target: 85%+ accuracy (from 70% baseline)")
        print(f"🚫 NO intermediate saves - training in memory only")
        print(f"💾 Final pickle save at completion")
        print("=" * 60)
        
        for epoch in range(epochs):
            epoch_start = time.time()
            
            # Training
            train_loss, train_acc = self.train_epoch(train_loader, epoch)
            
            # Validation
            val_loss, val_acc, val_preds, val_labels = self.validate(val_loader)
            
            # FIXED: Update learning rate once per epoch
            self.scheduler.step()
            
            epoch_time = time.time() - epoch_start
            
            # Log essential metrics only
            self.training_log.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'epoch_time_min': epoch_time / 60,
                'learning_rate': self.optimizer.param_groups[0]['lr']
            })
            
            # Print results
            print(f"Epoch {epoch+1}/{epochs} ({epoch_time/60:.1f}min):")
            print(f"  Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}")
            print(f"  Val:   Loss={val_loss:.4f}, Acc={val_acc:.4f}")
            print(f"  GPU:   Peak={torch.cuda.max_memory_allocated()/1e9:.1f}GB")
            print(f"  LR:    {self.optimizer.param_groups[0]['lr']:.2e}")
            
            # Track best model IN MEMORY ONLY (no disk save)
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                self.best_model_state = self.model.state_dict().copy()  # Store in memory
                self.patience_counter = 0
                improvement = (val_acc - 0.7) * 100
                print(f"  🏆 NEW BEST: {val_acc:.4f} (+{improvement:.1f}% from baseline)")
            else:
                self.patience_counter += 1
                print(f"  ⏳ Patience: {self.patience_counter}/{patience}")
            
            # Early stopping
            if self.patience_counter >= patience:
                print(f"\n⏹️ Early stopping at epoch {epoch+1}")
                break
            
            # Cleanup
            del val_preds, val_labels
            torch.cuda.reset_peak_memory_stats()
            self.gpu_cleanup()
        
        # Training completed
        total_time = time.time() - self.start_time
        
        final_metrics = {
            'total_epochs': len(self.training_log),
            'total_training_time_hours': total_time / 3600,
            'best_val_accuracy': self.best_val_acc,
            'best_epoch': self.best_epoch + 1,
            'improvement_from_baseline': (self.best_val_acc - 0.7) * 100,
            'target_achieved': self.best_val_acc >= 0.85,
            'final_gpu_memory_gb': torch.cuda.max_memory_allocated() / 1e9
        }
        
        print(f"\n🎉 RTX 4060 Training Completed!")
        print(f"⏱️ Total time: {total_time/3600:.1f} hours")
        print(f"🏆 Best accuracy: {self.best_val_acc:.4f} ({self.best_val_acc*100:.1f}%)")
        print(f"📈 Improvement: +{final_metrics['improvement_from_baseline']:.1f}%")
        
        if self.best_val_acc >= 0.85:
            print(f"🎯 SUCCESS: Target achieved! ({self.best_val_acc*100:.1f}% ≥ 85%)")
        elif self.best_val_acc >= 0.80:
            print(f"🟡 GOOD: Strong performance! ({self.best_val_acc*100:.1f}%)")
        else:
            print(f"🔄 Good progress: {self.best_val_acc*100:.1f}%")
        
        # ONLY NOW save the final model as pickle
        final_pickle_path = self.save_final_pickle_only(final_metrics)
        
        return self.best_val_acc, final_pickle_path

if __name__ == "__main__":
    print("✅ RTX 4060 EuroSAT trainer ready!")
    print("🚫 Zero intermediate saves")
    print("💾 Final pickle save only")
    print("📊 Fixed scheduler - no step counting issues")
