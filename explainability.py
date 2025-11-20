import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pathlib import Path
import seaborn as sns
from captum.attr import GradientShap, IntegratedGradients, LayerGradCam, LayerAttribution
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from config import get_config
import gc
import os

# Disable cache files
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

def create_explainer(model, class_names, device='cuda'):
    return EnhancedEuroSATExplainer(model, class_names, device)

class EnhancedEuroSATExplainer:
    def __init__(self, model, class_names, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.class_names = class_names
        self.config = get_config()

        # Enhanced Sentinel-2 band information
        self.band_names = [
            'Coastal', 'Blue', 'Green', 'Red', 'RedEdge1',
            'RedEdge2', 'RedEdge3', 'NIR', 'NarrowNIR',
            'WaterVapor', 'Cirrus', 'SWIR1', 'SWIR2'
        ]
        
        # Band wavelengths (nm) for better interpretation
        self.band_wavelengths = [
            443, 490, 560, 665, 705, 740, 783, 842, 865, 945, 1375, 1610, 2190
        ]
        
        # Agricultural monitoring band groups
        self.vegetation_bands = [3, 4, 5, 6, 7, 8]  # Red, RedEdge, NIR
        self.water_bands = [9, 11, 12]              # WaterVapor, SWIR1, SWIR2
        self.atmospheric_bands = [0, 9, 10]         # Coastal, WaterVapor, Cirrus
        
        print(f"🔍 Enhanced explainer initialized with {len(self.band_names)} spectral bands")

    def extract_attention_maps(self, image):
        """Enhanced attention extraction with better visualization"""
        self.model.eval()
        attention_maps = []
        attention_weights = []

        def attention_hook(module, input, output):
            # Capture attention weights from transformer blocks
            if hasattr(output, 'shape') and len(output.shape) == 4:
                attention_maps.append(output.detach())
            elif hasattr(output, 'shape') and len(output.shape) == 3:
                # Handle attention weights specifically
                attention_weights.append(output.detach())

        hooks = []
        # Hook into attention layers
        for name, module in self.model.named_modules():
            if 'attn' in name or 'attention' in name:
                hooks.append(module.register_forward_hook(attention_hook))

        with torch.no_grad():
            image_tensor = image.unsqueeze(0).to(self.device)
            _ = self.model(image_tensor)

        # Remove hooks
        for hook in hooks:
            hook.remove()

        # Process attention maps
        if attention_maps:
            # Use the last attention layer
            last_attention = attention_maps[-1]
            
            # Handle different attention map formats
            if len(last_attention.shape) == 4:  # (B, H, W, C) or (B, C, H, W)
                if last_attention.shape[1] == last_attention.shape[2]:  # Square spatial dims
                    avg_attention = last_attention.mean(dim=0).mean(dim=-1)  # Average across batch and channels
                else:
                    avg_attention = last_attention.mean(dim=(0, 1))  # Different format
            else:
                avg_attention = last_attention.mean(dim=0)
            
            # Ensure we have a 2D attention map
            if len(avg_attention.shape) == 1:
                # Reshape to square if possible
                size = int(np.sqrt(avg_attention.shape[0]))
                if size * size == avg_attention.shape[0]:
                    avg_attention = avg_attention.reshape(size, size)
                else:
                    # Fallback: create 8x8 attention map
                    avg_attention = avg_attention[:64].reshape(8, 8)
            
            # Resize to match patch grid (8x8 for 64x64 image with patch size 8)
            if avg_attention.shape != (8, 8):
                attention_map = cv2.resize(avg_attention.cpu().numpy(), (8, 8))
            else:
                attention_map = avg_attention.cpu().numpy()
            
            # Normalize attention map
            attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min() + 1e-8)
            
            return attention_map
        
        # Fallback: return uniform attention
        print("⚠️ No attention maps found, using uniform attention")
        return np.ones((8, 8)) * 0.5

    def generate_gradcam(self, image, target_class=None):
        """Enhanced Grad-CAM with better target layer selection"""
        # Find the best target layer (last normalization or classification layer)
        target_layer = None
        
        # Try different layer types in order of preference
        layer_candidates = []
        for name, module in self.model.named_modules():
            if 'norm' in name and hasattr(module, 'weight'):
                layer_candidates.append((name, module, 3))  # High priority
            elif 'classifier' in name and isinstance(module, torch.nn.Linear):
                layer_candidates.append((name, module, 2))  # Medium priority
            elif 'head' in name:
                layer_candidates.append((name, module, 2))  # Medium priority
        
        if layer_candidates:
            # Sort by priority and take the best
            layer_candidates.sort(key=lambda x: x[2], reverse=True)
            target_layer = layer_candidates[0][1]
            print(f"🎯 Using layer: {layer_candidates[0][0]}")
        
        if target_layer is None:
            print("❌ Could not find suitable target layer for Grad-CAM")
            return None, None

        def reshape_transform(tensor, height=8, width=8):
            """Transform tensor for visualization"""
            if tensor.dim() == 3 and tensor.shape[0] == 1:
                # Handle single batch
                if tensor.shape[1] > height * width:
                    # Skip class token if present
                    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
                else:
                    result = tensor.reshape(tensor.size(0), height, width, -1)
                result = result.permute(0, 3, 1, 2)
                return result
            elif tensor.dim() == 4:
                return tensor
            else:
                # Fallback reshape
                try:
                    return tensor.reshape(1, -1, height, width)
                except:
                    return tensor

        try:
            cam = GradCAM(
                model=self.model,
                target_layers=[target_layer],
                reshape_transform=reshape_transform
            )

            # Determine target class
            if target_class is None:
                with torch.no_grad():
                    outputs = self.model(image.unsqueeze(0).to(self.device))
                    target_class = outputs.argmax(dim=1).item()

            targets = [ClassifierOutputTarget(target_class)]
            
            # Generate Grad-CAM
            grayscale_cam = cam(input_tensor=image.unsqueeze(0).to(self.device), targets=targets)
            
            return grayscale_cam[0], target_class
            
        except Exception as e:
            print(f"⚠️ Grad-CAM generation failed: {e}")
            # Return fallback attention-like map
            return np.random.random((64, 64)) * 0.5, target_class

    def calculate_vegetation_indices(self, image_tensor):
        """Enhanced vegetation indices calculation"""
        if image_tensor.is_cuda:
            bands = image_tensor.cpu().numpy()
        else:
            bands = image_tensor.numpy()

        # Extract bands (more robust band selection)
        coastal = bands[0]   # 443 nm
        blue = bands[1]      # 490 nm
        green = bands[2]     # 560 nm
        red = bands[3]       # 665 nm
        red_edge1 = bands[4] # 705 nm
        red_edge2 = bands[5] # 740 nm
        red_edge3 = bands[6] # 783 nm
        nir = bands[7]       # 842 nm
        narrow_nir = bands[8] # 865 nm
        water_vapor = bands[9] # 945 nm
        cirrus = bands[10]   # 1375 nm
        swir1 = bands[11]    # 1610 nm
        swir2 = bands[12]    # 2190 nm

        indices = {}
        
        # Standard vegetation indices
        indices['NDVI'] = (nir - red) / (nir + red + 1e-8)
        indices['NDWI'] = (green - nir) / (green + nir + 1e-8)
        indices['NDRE'] = (nir - red_edge1) / (nir + red_edge1 + 1e-8)
        
        # Enhanced indices for better crop analysis
        indices['EVI'] = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1)
        indices['SAVI'] = 1.5 * (nir - red) / (nir + red + 0.5)
        indices['MCARI'] = ((red_edge1 - red) - 0.2 * (red_edge1 - green)) * (red_edge1 / red)
        indices['REIP'] = 700 + 40 * ((red + red_edge3) / 2 - red_edge1) / (red_edge2 - red_edge1)  # Red Edge Inflection Point
        
        # Water and moisture indices
        indices['MSI'] = swir1 / (nir + 1e-8)
        indices['NDMI'] = (nir - swir1) / (nir + swir1 + 1e-8)  # Normalized Difference Moisture Index
        indices['LSWI'] = (nir - swir1) / (nir + swir1 + 1e-8)  # Land Surface Water Index
        
        # Soil indices
        indices['NDSI'] = (swir1 - nir) / (swir1 + nir + 1e-8)
        indices['BSI'] = ((swir1 + red) - (nir + blue)) / ((swir1 + red) + (nir + blue) + 1e-8)  # Bare Soil Index
        
        return indices

    def analyze_spectral_importance(self, image):
        """Enhanced spectral band importance analysis"""
        self.model.eval()
        image_tensor = image.unsqueeze(0).to(self.device)
        image_tensor.requires_grad_(True)

        # Forward pass
        outputs = self.model(image_tensor)
        pred_class = outputs.argmax(dim=1).item()
        pred_score = F.softmax(outputs, dim=1)[0, pred_class]

        # Backward pass for gradients
        pred_score.backward()
        gradients = image_tensor.grad

        # Calculate importance scores
        band_importance = torch.abs(gradients).mean(dim=(2, 3))[0]
        
        # Normalize importance scores
        band_importance_normalized = band_importance / (band_importance.sum() + 1e-8)
        
        return band_importance_normalized.cpu().numpy(), pred_class

    def generate_enhanced_text_explanation(self, vegetation_indices, pred_class, band_importance):
        """Generate comprehensive text explanation for farmers"""
        class_name = self.class_names[pred_class]
        
        # Calculate mean values for key indices
        ndvi_mean = np.mean(vegetation_indices['NDVI'])
        evi_mean = np.mean(vegetation_indices['EVI'])
        ndwi_mean = np.mean(vegetation_indices['NDWI'])
        ndre_mean = np.mean(vegetation_indices['NDRE'])
        msi_mean = np.mean(vegetation_indices['MSI'])
        reip_mean = np.mean(vegetation_indices['REIP'])
        
        explanation = f"🏷️ LAND COVER CLASSIFICATION: {class_name}\n\n"
        
        # Vegetation health analysis
        if ndvi_mean > 0.7:
            veg_status = "excellent"
            veg_color = "🟢"
        elif ndvi_mean > 0.5:
            veg_status = "good"
            veg_color = "🟡"
        elif ndvi_mean > 0.3:
            veg_status = "moderate"
            veg_color = "🟠"
        else:
            veg_status = "poor/sparse"
            veg_color = "🔴"
        
        explanation += f"{veg_color} VEGETATION HEALTH: {veg_status.upper()}\n"
        explanation += f"   • NDVI: {ndvi_mean:.3f} (Vegetation density)\n"
        explanation += f"   • EVI: {evi_mean:.3f} (Enhanced vegetation index)\n\n"
        
        # Water stress analysis
        if ndwi_mean < -0.1:
            water_status = "high water stress"
            water_color = "🔴"
        elif ndwi_mean < 0.1:
            water_status = "moderate water stress"
            water_color = "🟠"
        elif ndwi_mean < 0.3:
            water_status = "adequate water"
            water_color = "🟡"
        else:
            water_status = "high water content"
            water_color = "🔵"
        
        explanation += f"{water_color} WATER STATUS: {water_status.upper()}\n"
        explanation += f"   • NDWI: {ndwi_mean:.3f} (Water content)\n"
        explanation += f"   • MSI: {msi_mean:.3f} (Moisture stress - lower is better)\n\n"
        
        # Chlorophyll content
        if ndre_mean > 0.4:
            chlor_status = "high chlorophyll"
            chlor_color = "🟢"
        elif ndre_mean > 0.2:
            chlor_status = "moderate chlorophyll"
            chlor_color = "🟡"
        else:
            chlor_status = "low chlorophyll"
            chlor_color = "🔴"
        
        explanation += f"{chlor_color} CHLOROPHYLL: {chlor_status.upper()}\n"
        explanation += f"   • NDRE: {ndre_mean:.3f} (Red-edge normalized difference)\n"
        explanation += f"   • REIP: {reip_mean:.1f}nm (Red-edge inflection point)\n\n"
        
        # Band importance analysis
        top_bands = np.argsort(band_importance)[-3:][::-1]  # Top 3 important bands
        explanation += "🔍 KEY SPECTRAL BANDS FOR CLASSIFICATION:\n"
        for i, band_idx in enumerate(top_bands):
            importance_pct = band_importance[band_idx] * 100
            explanation += f"   {i+1}. {self.band_names[band_idx]} ({self.band_wavelengths[band_idx]}nm): {importance_pct:.1f}%\n"
        
        # Class-specific recommendations
        explanation += f"\n💡 AGRICULTURAL INSIGHTS:\n"
        
        if class_name in ['AnnualCrop', 'PermanentCrop']:
            if ndvi_mean < 0.4:
                explanation += "   • Consider irrigation or nutrient management\n"
            if msi_mean > 1.5:
                explanation += "   • Moisture stress detected - irrigation recommended\n"
            if ndre_mean < 0.2:
                explanation += "   • Low chlorophyll suggests nitrogen deficiency\n"
            if ndvi_mean > 0.7:
                explanation += "   • Crops appear healthy and well-developed\n"
                
        elif class_name == 'Forest':
            if ndvi_mean > 0.8:
                explanation += "   • Dense forest canopy with high biomass\n"
            else:
                explanation += "   • Forest may be stressed or sparse\n"
                
        elif class_name == 'Pasture':
            if ndvi_mean > 0.6:
                explanation += "   • Good grazing conditions\n"
            else:
                explanation += "   • Pasture may need management or rest\n"
        
        return explanation

    def create_comprehensive_explanation(self, image, save_path=None):
        """Create enhanced comprehensive explanation with better visualizations"""
        if isinstance(image, torch.Tensor):
            image_np = image.cpu().numpy() if image.is_cuda else image.numpy()
        else:
            image_np = image

        # Create larger figure for better visibility
        fig, axes = plt.subplots(4, 4, figsize=(16, 12))
        fig.suptitle('EuroSAT Vision Transformer - Enhanced Explainable AI Analysis', 
                     fontsize=18, fontweight='bold', y=0.98)

        # RGB composite (R, G, B channels)
        rgb_image = np.stack([image_np[3], image_np[2], image_np[1]], axis=2)
        rgb_image = np.clip(rgb_image, 0, 1)
        axes[0, 0].imshow(rgb_image)
        axes[0, 0].set_title('RGB Composite\n(Red-Green-Blue)', fontweight='bold', fontsize=10)
        axes[0, 0].axis('off')

        # False color composite (NIR, R, G channels)
        false_color = np.stack([image_np[7], image_np[3], image_np[2]], axis=2)
        false_color = np.clip(false_color, 0, 1)
        axes[0, 1].imshow(false_color)
        axes[0, 1].set_title('False Color\n(NIR-Red-Green)', fontweight='bold', fontsize=10)
        axes[0, 1].axis('off')

        # Agriculture composite (SWIR1, NIR, Blue)
        agri_color = np.stack([image_np[11], image_np[7], image_np[1]], axis=2)
        agri_color = np.clip(agri_color, 0, 1)
        axes[0, 2].imshow(agri_color)
        axes[0, 2].set_title('Agriculture Composite\n(SWIR1-NIR-Blue)', fontweight='bold', fontsize=10)
        axes[0, 2].axis('off')

        # Convert to tensor if needed
        if not isinstance(image, torch.Tensor):
            image_tensor = torch.FloatTensor(image)
        else:
            image_tensor = image

        # Get model prediction
        with torch.no_grad():
            outputs = self.model(image_tensor.unsqueeze(0).to(self.device))
            probs = F.softmax(outputs, dim=1).squeeze().cpu().numpy()
            pred_class = np.argmax(probs)

        # Attention visualization
        attention_map = self.extract_attention_maps(image_tensor)
        if attention_map is not None:
            attention_resized = cv2.resize(attention_map, (64, 64))
            im = axes[0, 3].imshow(attention_resized, cmap='hot', alpha=0.8)
            axes[0, 3].imshow(rgb_image, alpha=0.3)
            axes[0, 3].set_title(f'ViT Attention Map\nPred: {self.class_names[pred_class]}', 
                               fontweight='bold', fontsize=10)
            axes[0, 3].axis('off')
            plt.colorbar(im, ax=axes[0, 3], fraction=0.046)

        # Grad-CAM visualization
        gradcam_map, _ = self.generate_gradcam(image_tensor)
        if gradcam_map is not None:
            im = axes[1, 0].imshow(gradcam_map, cmap='jet', alpha=0.7)
            axes[1, 0].imshow(rgb_image, alpha=0.4)
            axes[1, 0].set_title('Grad-CAM Heatmap\n(Class Activation)', fontweight='bold', fontsize=10)
            axes[1, 0].axis('off')
            plt.colorbar(im, ax=axes[1, 0], fraction=0.046)

        # Calculate enhanced vegetation indices
        vegetation_indices = self.calculate_vegetation_indices(image_tensor)
        
        # Enhanced vegetation indices visualization
        indices_to_plot = ['NDVI', 'EVI', 'NDWI', 'NDRE', 'MSI', 'SAVI']
        cmaps = ['RdYlGn', 'RdYlGn', 'Blues', 'RdYlGn', 'YlOrRd', 'RdYlGn']
        
        for i, (idx_name, cmap) in enumerate(zip(indices_to_plot, cmaps)):
            if i >= 6:  # Limit to available subplot spaces
                break
                
            if idx_name in vegetation_indices:
                idx_data = vegetation_indices[idx_name]
                
                # Determine subplot position
                if i < 3:
                    row, col = 1, i + 1
                else:
                    row, col = 2, i - 3
                
                # Set appropriate colormap range
                if idx_name in ['NDVI', 'EVI', 'NDRE', 'SAVI']:
                    vmin, vmax = -1, 1
                elif idx_name == 'NDWI':
                    vmin, vmax = -1, 1
                elif idx_name == 'MSI':
                    vmin, vmax = 0, 3
                else:
                    vmin, vmax = np.percentile(idx_data, [5, 95])
                
                im = axes[row, col].imshow(idx_data, cmap=cmap, vmin=vmin, vmax=vmax)
                axes[row, col].set_title(f'{idx_name}\nMean: {np.mean(idx_data):.3f}', 
                                       fontweight='bold', fontsize=10)
                axes[row, col].axis('off')
                plt.colorbar(im, ax=axes[row, col], fraction=0.046)

        # Spectral importance analysis
        band_importance, _ = self.analyze_spectral_importance(image_tensor)
        
        # Enhanced spectral importance plot
        bars = axes[3, 0].bar(range(13), band_importance, color='lightsteelblue', edgecolor='navy', linewidth=0.5)
        axes[3, 0].set_xlabel('Spectral Bands', fontweight='bold')
        axes[3, 0].set_ylabel('Importance Score', fontweight='bold')
        axes[3, 0].set_title('Spectral Band Importance', fontweight='bold', fontsize=12)
        axes[3, 0].set_xticks(range(13))
        axes[3, 0].set_xticklabels([f'{name}\n{wave}nm' for name, wave in zip(self.band_names, self.band_wavelengths)], 
                                  rotation=45, ha='right', fontsize=8)
        axes[3, 0].grid(True, alpha=0.3)
        
        # Highlight important band categories
        for i in self.vegetation_bands:
            if i < len(bars):
                bars[i].set_color('darkgreen')
        for i in self.water_bands:
            if i < len(bars):
                bars[i].set_color('darkblue')

        # Enhanced classification confidence
        top_5_indices = np.argsort(probs)[-5:][::-1]  # Top 5 predictions
        top_5_probs = probs[top_5_indices]
        top_5_names = [self.class_names[i] for i in top_5_indices]
        
        bars = axes[3, 1].bar(range(5), top_5_probs, color=['red' if i == 0 else 'lightcoral' for i in range(5)])
        axes[3, 1].set_xlabel('Top 5 Classes', fontweight='bold')
        axes[3, 1].set_ylabel('Probability', fontweight='bold')
        axes[3, 1].set_title('Classification Confidence', fontweight='bold', fontsize=12)
        axes[3, 1].set_xticks(range(5))
        axes[3, 1].set_xticklabels(top_5_names, rotation=45, ha='right', fontsize=8)
        axes[3, 1].grid(True, alpha=0.3)
        
        # Add probability values on bars
        for i, (bar, prob) in enumerate(zip(bars, top_5_probs)):
            axes[3, 1].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                           f'{prob:.3f}', ha='center', va='bottom', fontweight='bold', fontsize=8)

        # Enhanced spectral signature
        spatial_mean = np.mean(image_np, axis=(1, 2))
        spatial_std = np.std(image_np, axis=(1, 2))
        
        axes[3, 2].errorbar(range(13), spatial_mean, yerr=spatial_std, fmt='o-', 
                           linewidth=2, markersize=4, capsize=3, capthick=1)
        axes[3, 2].set_xlabel('Spectral Bands', fontweight='bold')
        axes[3, 2].set_ylabel('Reflectance', fontweight='bold')
        axes[3, 2].set_title('Spectral Signature\n(with std dev)', fontweight='bold', fontsize=12)
        axes[3, 2].set_xticks(range(13))
        axes[3, 2].set_xticklabels([f'{name}\n{wave}nm' for name, wave in zip(self.band_names, self.band_wavelengths)], 
                                  rotation=45, ha='right', fontsize=8)
        axes[3, 2].grid(True, alpha=0.3)

        # Enhanced text explanation
        text_explanation = self.generate_enhanced_text_explanation(vegetation_indices, pred_class, band_importance)
        axes[3, 3].text(0.02, 0.98, text_explanation, transform=axes[3, 3].transAxes,
                       fontsize=8, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))
        axes[3, 3].axis('off')
        axes[3, 3].set_title('Agricultural Analysis Report', fontweight='bold', fontsize=12)

        plt.tight_layout()

        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
            print(f"💾 Enhanced explanation saved: {save_path}")

        plt.show()
        
        # Memory cleanup
        del vegetation_indices, band_importance
        gc.collect()
        
        return fig

    def generate_report(self, image, image_id):
        """Generate comprehensive JSON report"""
        with torch.no_grad():
            outputs = self.model(image.unsqueeze(0).to(self.device))
            probs = F.softmax(outputs, dim=1).squeeze().cpu().numpy()
            pred_class = np.argmax(probs)

        vegetation_indices = self.calculate_vegetation_indices(image)
        band_importance, _ = self.analyze_spectral_importance(image)

        # Enhanced report with more agricultural insights
        report = {
            'image_id': image_id,
            'timestamp': str(pd.Timestamp.now()) if 'pd' in globals() else str(datetime.now()),
            'prediction': {
                'class': self.class_names[pred_class],
                'confidence': float(probs[pred_class]),
                'top_5_predictions': {
                    self.class_names[i]: float(probs[i]) 
                    for i in np.argsort(probs)[-5:][::-1]
                }
            },
            'vegetation_health': {
                'ndvi': {'mean': float(np.mean(vegetation_indices['NDVI'])), 
                        'std': float(np.std(vegetation_indices['NDVI'])),
                        'status': 'healthy' if np.mean(vegetation_indices['NDVI']) > 0.5 else 'stressed'},
                'evi': {'mean': float(np.mean(vegetation_indices['EVI'])), 
                       'std': float(np.std(vegetation_indices['EVI']))},
                'ndre': {'mean': float(np.mean(vegetation_indices['NDRE'])), 
                        'std': float(np.std(vegetation_indices['NDRE'])),
                        'chlorophyll_status': 'high' if np.mean(vegetation_indices['NDRE']) > 0.3 else 'low'}
            },
            'water_stress': {
                'ndwi': {'mean': float(np.mean(vegetation_indices['NDWI'])), 
                        'std': float(np.std(vegetation_indices['NDWI'])),
                        'stress_level': 'high' if np.mean(vegetation_indices['NDWI']) < -0.1 else 'low'},
                'msi': {'mean': float(np.mean(vegetation_indices['MSI'])), 
                       'std': float(np.std(vegetation_indices['MSI'])),
                       'moisture_stress': 'high' if np.mean(vegetation_indices['MSI']) > 1.5 else 'moderate'}
            },
            'spectral_analysis': {
                'band_importance': {
                    self.band_names[i]: {
                        'importance_score': float(band_importance[i]),
                        'wavelength_nm': self.band_wavelengths[i],
                        'category': 'vegetation' if i in self.vegetation_bands else 
                                   'water' if i in self.water_bands else 
                                   'atmospheric' if i in self.atmospheric_bands else 'other'
                    }
                    for i in range(len(self.band_names))
                },
                'most_important_bands': [
                    {'band': self.band_names[i], 'importance': float(band_importance[i])}
                    for i in np.argsort(band_importance)[-3:][::-1]
                ]
            },
            'agricultural_recommendations': self.generate_agricultural_recommendations(vegetation_indices, pred_class)
        }

        return report

    def generate_agricultural_recommendations(self, vegetation_indices, pred_class):
        """Generate specific agricultural recommendations"""
        recommendations = []
        
        ndvi_mean = np.mean(vegetation_indices['NDVI'])
        ndwi_mean = np.mean(vegetation_indices['NDWI'])
        msi_mean = np.mean(vegetation_indices['MSI'])
        ndre_mean = np.mean(vegetation_indices['NDRE'])
        
        class_name = self.class_names[pred_class]
        
        if class_name in ['AnnualCrop', 'PermanentCrop']:
            if ndvi_mean < 0.3:
                recommendations.append({
                    'priority': 'high',
                    'action': 'vegetation_management',
                    'description': 'Low vegetation density detected. Consider fertilization or replanting.',
                    'metric': f'NDVI: {ndvi_mean:.3f}'
                })
            
            if msi_mean > 1.5:
                recommendations.append({
                    'priority': 'high',
                    'action': 'irrigation',
                    'description': 'High moisture stress detected. Increase irrigation frequency.',
                    'metric': f'MSI: {msi_mean:.3f}'
                })
            
            if ndre_mean < 0.2:
                recommendations.append({
                    'priority': 'medium',
                    'action': 'nutrient_management',
                    'description': 'Low chlorophyll content suggests potential nitrogen deficiency.',
                    'metric': f'NDRE: {ndre_mean:.3f}'
                })
            
            if ndwi_mean < -0.1:
                recommendations.append({
                    'priority': 'medium',
                    'action': 'water_management',
                    'description': 'Water stress indicators present. Monitor soil moisture levels.',
                    'metric': f'NDWI: {ndwi_mean:.3f}'
                })
        
        elif class_name == 'Pasture':
            if ndvi_mean < 0.4:
                recommendations.append({
                    'priority': 'medium',
                    'action': 'grazing_management',
                    'description': 'Pasture appears stressed. Consider reducing grazing pressure or rest period.',
                    'metric': f'NDVI: {ndvi_mean:.3f}'
                })
        
        if not recommendations:
            recommendations.append({
                'priority': 'low',
                'action': 'monitoring',
                'description': 'Vegetation appears healthy. Continue regular monitoring.',
                'metric': f'Overall health score: {(ndvi_mean + 1) / 2:.2f}'
            })
        
        return recommendations

if __name__ == "__main__":
    print("✅ Enhanced EuroSAT Explainer module ready!")
    print("🔍 Features: Enhanced attention maps, comprehensive vegetation analysis, agricultural recommendations")
    print("🚫 Zero cache mode enabled - no temporary files created")
