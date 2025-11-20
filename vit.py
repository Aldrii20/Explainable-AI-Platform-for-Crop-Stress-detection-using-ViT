import torch
import torch.nn as nn
import timm
from config import get_config


class EuroSATViT(nn.Module):
    def __init__(self):
        super(EuroSATViT, self).__init__()
        
        self.config = get_config()
        model_config = self.config['model']
        
        # Vision Transformer for 13-band Sentinel-2 input
        self.backbone = timm.create_model(
            model_config['backbone'],
            pretrained=False,  # No ImageNet pretraining for multispectral
            num_classes=0,     # Remove head
            in_chans=model_config['num_channels'],  # 13 Sentinel-2 bands
            img_size=self.config['data']['image_size']  # 64x64
        )
        
        self.feature_dim = self.backbone.num_features
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Dropout(model_config['dropout_rate']),
            nn.Linear(self.feature_dim, 256),
            nn.GELU(),
            nn.Dropout(model_config['dropout_rate'] * 0.5),
            nn.Linear(256, model_config['num_classes'])
        )
        
    def forward(self, x):
        # Extract ViT features
        features = self.backbone(x)
        
        # Classification
        logits = self.classifier(features)
        
        return logits


def create_model():
    return EuroSATViT()


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(model):
    """Calculate model size in MB"""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()
    
    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb


if __name__ == "__main__":
    # Test model creation and memory usage
    model = create_model()
    params = count_parameters(model)
    size = model_size_mb(model)
    
    print(f"✅ Model created successfully")
    print(f"📊 Parameters: {params:,}")
    print(f"💾 Model size: {size:.2f} MB")
    print(f"🖥️ Estimated VRAM usage: ~{size * 4:.0f} MB (with gradients)")
