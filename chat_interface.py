import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import rasterio
import matplotlib.pyplot as plt
import pickle
import joblib
from pathlib import Path
from collections import OrderedDict
import timm
import cv2
import seaborn as sns
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import gc
import warnings
warnings.filterwarnings('ignore')

# Set device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# EuroSAT class names
CLASS_NAMES = [
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake"
]

# Custom ViT Model Definition
class CustomViTModel(nn.Module):
    def __init__(self, num_classes=10, num_channels=13, dropout_rate=0.2):
        super(CustomViTModel, self).__init__()
        self.vit = timm.create_model('vit_small_patch16_224', pretrained=False, num_classes=num_classes)
        
        # Replace patch embedding to accept 13 channels
        original_proj = self.vit.patch_embed.proj
        self.vit.patch_embed.proj = nn.Conv2d(
            in_channels=num_channels,
            out_channels=original_proj.out_channels,
            kernel_size=original_proj.kernel_size,
            stride=original_proj.stride,
            padding=original_proj.padding,
            bias=original_proj.bias is not None
        )
        
        # Initialize new conv layer
        nn.init.kaiming_normal_(self.vit.patch_embed.proj.weight, mode='fan_out', nonlinearity='relu')
        if self.vit.patch_embed.proj.bias is not None:
            nn.init.zeros_(self.vit.patch_embed.proj.bias)
    
    def forward(self, x):
        return self.vit(x)

# Enhanced EuroSAT Explainer Class
class EnhancedEuroSATExplainer:
    def __init__(self, model, class_names, device='cuda'):
        self.model = model.to(device)
        self.device = device
        self.class_names = class_names
        
        # Sentinel-2 band information
        self.band_names = [
            'Coastal', 'Blue', 'Green', 'Red', 'RedEdge1',
            'RedEdge2', 'RedEdge3', 'NIR', 'NarrowNIR',
            'WaterVapor', 'Cirrus', 'SWIR1', 'SWIR2'
        ]
        
        self.band_wavelengths = [
            443, 490, 560, 665, 705, 740, 783, 842, 865, 945, 1375, 1610, 2190
        ]
        
        self.vegetation_bands = [3, 4, 5, 6, 7, 8]
        self.water_bands = [9, 11, 12]
        self.atmospheric_bands = [0, 9, 10]

    def generate_gradcam(self, image, target_class=None):
        """Generate Grad-CAM visualization"""
        target_layer = None
        
        # Find suitable target layer
        for name, module in self.model.named_modules():
            if 'norm' in name and hasattr(module, 'weight'):
                target_layer = module
                break
        
        if target_layer is None:
            return None, None
        
        def reshape_transform(tensor, height=14, width=14):
            if tensor.dim() == 3 and tensor.shape[0] == 1:
                if tensor.shape[1] > height * width:
                    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))
                else:
                    result = tensor.reshape(tensor.size(0), height, width, -1)
                result = result.permute(0, 3, 1, 2)
                return result
            return tensor
        
        try:
            cam = GradCAM(
                model=self.model,
                target_layers=[target_layer],
                reshape_transform=reshape_transform
            )
            
            if target_class is None:
                with torch.no_grad():
                    outputs = self.model(image.unsqueeze(0).to(self.device))
                    target_class = outputs.argmax(dim=1).item()
            
            targets = [ClassifierOutputTarget(target_class)]
            grayscale_cam = cam(input_tensor=image.unsqueeze(0).to(self.device), targets=targets)
            
            return grayscale_cam[0], target_class
            
        except Exception as e:
            return None, target_class

    def calculate_vegetation_indices(self, image_tensor):
        """Calculate vegetation indices"""
        if image_tensor.is_cuda:
            bands = image_tensor.cpu().numpy()
        else:
            bands = image_tensor.numpy()
        
        # Extract bands
        coastal, blue, green, red = bands[0], bands[1], bands[2], bands[3]
        red_edge1, red_edge2, red_edge3 = bands[4], bands[5], bands[6]
        nir, narrow_nir = bands[7], bands[8]
        water_vapor, cirrus = bands[9], bands[10]
        swir1, swir2 = bands[11], bands[12]
        
        indices = {}
        indices['NDVI'] = (nir - red) / (nir + red + 1e-8)
        indices['NDWI'] = (green - nir) / (green + nir + 1e-8)
        indices['NDRE'] = (nir - red_edge1) / (nir + red_edge1 + 1e-8)
        indices['EVI'] = 2.5 * (nir - red) / (nir + 6 * red - 7.5 * blue + 1)
        indices['SAVI'] = 1.5 * (nir - red) / (nir + red + 0.5)
        indices['MSI'] = swir1 / (nir + 1e-8)
        
        return indices

    def analyze_spectral_importance(self, image):
        """Analyze spectral band importance"""
        self.model.eval()
        image_tensor = image.unsqueeze(0).to(self.device)
        image_tensor.requires_grad_(True)
        
        outputs = self.model(image_tensor)
        pred_class = outputs.argmax(dim=1).item()
        pred_score = F.softmax(outputs, dim=1)[0, pred_class]
        
        pred_score.backward()
        gradients = image_tensor.grad
        
        band_importance = torch.abs(gradients).mean(dim=(2, 3))[0]
        band_importance_normalized = band_importance / (band_importance.sum() + 1e-8)
        
        return band_importance_normalized.cpu().numpy(), pred_class

    def generate_enhanced_text_explanation(self, vegetation_indices, pred_class, band_importance):
        """Generate comprehensive text explanation"""
        class_name = self.class_names[pred_class]
        
        ndvi_mean = np.mean(vegetation_indices['NDVI'])
        evi_mean = np.mean(vegetation_indices['EVI'])
        ndwi_mean = np.mean(vegetation_indices['NDWI'])
        ndre_mean = np.mean(vegetation_indices['NDRE'])
        msi_mean = np.mean(vegetation_indices['MSI'])
        
        explanation = f"🏷️ LAND COVER CLASSIFICATION: {class_name}\n\n"
        
        # Vegetation health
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
        
        # Water status
        if ndwi_mean < -0.1:
            water_status = "high water stress"
            water_color = "🔴"
        elif ndwi_mean < 0.1:
            water_status = "moderate water stress"
            water_color = "🟠"
        else:
            water_status = "adequate water"
            water_color = "🟡"
        
        explanation += f"{water_color} WATER STATUS: {water_status.upper()}\n"
        explanation += f"   • NDWI: {ndwi_mean:.3f} (Water content)\n"
        explanation += f"   • MSI: {msi_mean:.3f} (Moisture stress)\n\n"
        
        # Chlorophyll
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
        explanation += f"   • NDRE: {ndre_mean:.3f} (Red-edge normalized difference)\n\n"
        
        # Band importance
        top_bands = np.argsort(band_importance)[-3:][::-1]
        explanation += "🔍 KEY SPECTRAL BANDS:\n"
        for i, band_idx in enumerate(top_bands):
            importance_pct = band_importance[band_idx] * 100
            explanation += f"   {i+1}. {self.band_names[band_idx]} ({self.band_wavelengths[band_idx]}nm): {importance_pct:.1f}%\n"
        
        return explanation

    def create_comprehensive_explanation(self, image):
        """Create comprehensive visualization"""
        if isinstance(image, torch.Tensor):
            image_np = image.cpu().numpy() if image.is_cuda else image.numpy()
        else:
            image_np = image
        
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        fig.suptitle('EuroSAT ViT - Enhanced Explainable AI Analysis', fontsize=16, fontweight='bold')
        
        # RGB composite (properly clipped)
        rgb_image = np.stack([image_np[3], image_np[2], image_np[1]], axis=2)
        rgb_image = np.clip(rgb_image, 0, 1)
        axes[0, 0].imshow(rgb_image)
        axes[0, 0].set_title('RGB Composite', fontweight='bold')
        axes[0, 0].axis('off')
        
        # False color (properly clipped)
        false_color = np.stack([image_np[7], image_np[3], image_np[2]], axis=2)
        false_color = np.clip(false_color, 0, 1)
        axes[0, 1].imshow(false_color)
        axes[0, 1].set_title('False Color (NIR-Red-Green)', fontweight='bold')
        axes[0, 1].axis('off')
        
        # Convert to tensor if needed
        if not isinstance(image, torch.Tensor):
            image_tensor = torch.FloatTensor(image)
        else:
            image_tensor = image
        
        # Get prediction
        with torch.no_grad():
            outputs = self.model(image_tensor.unsqueeze(0).to(self.device))
            probs = F.softmax(outputs, dim=1).squeeze().cpu().numpy()
            pred_class = np.argmax(probs)
        
        # Grad-CAM
        gradcam_map, _ = self.generate_gradcam(image_tensor)
        if gradcam_map is not None:
            axes[0, 2].imshow(rgb_image, alpha=0.6)
            im = axes[0, 2].imshow(gradcam_map, cmap='jet', alpha=0.4)
            axes[0, 2].set_title(f'Grad-CAM\nPred: {self.class_names[pred_class]}', fontweight='bold')
            axes[0, 2].axis('off')
            plt.colorbar(im, ax=axes[0, 2], fraction=0.046)
        
        # Vegetation indices
        vegetation_indices = self.calculate_vegetation_indices(image_tensor)
        indices_to_plot = ['NDVI', 'EVI', 'NDWI', 'NDRE', 'MSI', 'SAVI']
        cmaps = ['RdYlGn', 'RdYlGn', 'Blues', 'RdYlGn', 'YlOrRd', 'RdYlGn']
        
        positions = [(0,3), (1,0), (1,1), (1,2), (1,3), (2,0)]
        
        for i, (idx_name, cmap, pos) in enumerate(zip(indices_to_plot, cmaps, positions)):
            if idx_name in vegetation_indices and i < len(positions):
                idx_data = vegetation_indices[idx_name]
                row, col = pos
                
                if idx_name in ['NDVI', 'EVI', 'NDRE', 'SAVI', 'NDWI']:
                    vmin, vmax = -1, 1
                elif idx_name == 'MSI':
                    vmin, vmax = 0, 3
                else:
                    vmin, vmax = np.percentile(idx_data, [5, 95])
                
                im = axes[row, col].imshow(idx_data, cmap=cmap, vmin=vmin, vmax=vmax)
                axes[row, col].set_title(f'{idx_name}\nMean: {np.mean(idx_data):.3f}', fontweight='bold')
                axes[row, col].axis('off')
                plt.colorbar(im, ax=axes[row, col], fraction=0.046)
        
        # Spectral analysis
        band_importance, _ = self.analyze_spectral_importance(image_tensor)
        
        # Band importance
        bars = axes[2, 1].bar(range(13), band_importance, color='lightsteelblue')
        axes[2, 1].set_xlabel('Spectral Bands')
        axes[2, 1].set_ylabel('Importance')
        axes[2, 1].set_title('Band Importance', fontweight='bold')
        axes[2, 1].set_xticks(range(13))
        axes[2, 1].set_xticklabels(self.band_names, rotation=45, ha='right', fontsize=8)
        
        # Top 5 predictions (NO CONFIDENCE VALUES SHOWN)
        top_5_indices = np.argsort(probs)[-5:][::-1]
        top_5_names = [self.class_names[i] for i in top_5_indices]
        
        bars = axes[2, 2].bar(range(5), [1]*5, color=['darkgreen', 'green', 'lightgreen', 'yellow', 'orange'])
        axes[2, 2].set_xlabel('Top 5 Predictions')
        axes[2, 2].set_ylabel('Rank')
        axes[2, 2].set_title('Classification Ranking', fontweight='bold')
        axes[2, 2].set_xticks(range(5))
        axes[2, 2].set_xticklabels(top_5_names, rotation=45, ha='right', fontsize=8)
        axes[2, 2].set_ylim(0, 1.2)
        
        # Add rank numbers on bars
        for i, (bar, name) in enumerate(zip(bars, top_5_names)):
            axes[2, 2].text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.05,
                           f'#{i+1}', ha='center', va='bottom', fontweight='bold', fontsize=10)
        
        # Text explanation
        text_explanation = self.generate_enhanced_text_explanation(vegetation_indices, pred_class, band_importance)
        axes[2, 3].text(0.02, 0.98, text_explanation, transform=axes[2, 3].transAxes,
                       fontsize=8, verticalalignment='top', fontfamily='monospace',
                       bbox=dict(boxstyle='round,pad=0.5', facecolor='lightyellow', alpha=0.9))
        axes[2, 3].axis('off')
        axes[2, 3].set_title('Agricultural Analysis', fontweight='bold')
        
        plt.tight_layout()
        return fig

def safe_normalize_for_display(img_array):
    """Safely normalize image array for Streamlit display (0-1 range)"""
    # Handle NaN and infinite values
    img_array = np.nan_to_num(img_array, nan=0.0, posinf=1.0, neginf=0.0)
    
    # Normalize to 0-1 range
    img_min = np.min(img_array)
    img_max = np.max(img_array)
    
    if img_max - img_min > 1e-8:
        img_array = (img_array - img_min) / (img_max - img_min)
    else:
        img_array = np.zeros_like(img_array)
    
    # Ensure values are exactly in [0, 1] range
    img_array = np.clip(img_array, 0.0, 1.0)
    
    return img_array

def check_image_bands(image_file):
    """Check the number of bands in the uploaded image"""
    with rasterio.open(image_file) as src:
        num_bands = src.count
        img_shape = (src.count, src.height, src.width)
        profile = src.profile
    
    return num_bands, img_shape, profile

def extend_to_13_bands(img):
    """Extend different band counts to 13 bands using interpolation"""
    if img.shape[0] == 13:
        return img
    
    if img.shape[0] == 12:
        # Handle 12-band Sentinel-2 (missing B10 Cirrus)
        st.info("🔄 **12-band image detected.** Adding missing Cirrus band (B10)...")
        
        extended_img = np.zeros((13, img.shape[1], img.shape[2]), dtype=img.dtype)
        
        # Copy existing 12 bands to correct positions
        # Assuming order: B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12
        extended_img[0] = img[0]   # B01 - Coastal
        extended_img[1] = img[1]   # B02 - Blue
        extended_img[2] = img[2]   # B03 - Green
        extended_img[3] = img[3]   # B04 - Red
        extended_img[4] = img[4]   # B05 - RedEdge1
        extended_img[5] = img[5]   # B06 - RedEdge2
        extended_img[6] = img[6]   # B07 - RedEdge3
        extended_img[7] = img[7]   # B08 - NIR
        extended_img[8] = img[8]   # B8A - NarrowNIR
        extended_img[9] = img[9]   # B09 - Water vapor
        # B10 (Cirrus) - missing, will be estimated
        extended_img[11] = img[10]  # B11 - SWIR1
        extended_img[12] = img[11]  # B12 - SWIR2
        
        # Estimate missing B10 (Cirrus) from B02 (Blue)
        extended_img[10] = img[1] * 0.3  # B10 = B02 * 0.3 (typical relationship)
        
        return extended_img
    
    elif img.shape[0] == 3:
        # RGB to 13-band conversion using spectral interpolation
        st.info("🔄 **3-band RGB image detected.** Extending to 13 bands...")
        extended_img = np.zeros((13, img.shape[1], img.shape[2]), dtype=img.dtype)
        
        # Map RGB bands to closest Sentinel-2 bands
        extended_img[1] = img[2]   # Blue -> Blue
        extended_img[2] = img[1]   # Green -> Green  
        extended_img[3] = img[0]   # Red -> Red
        
        # Interpolate other bands
        # Red-edge bands (interpolate between red and NIR estimate)
        nir_estimate = img[0] * 1.3  # Rough NIR estimation from red
        extended_img[4] = (img[0] + nir_estimate) / 2  # RedEdge1
        extended_img[5] = (img[0] + nir_estimate) / 2  # RedEdge2
        extended_img[6] = (img[0] + nir_estimate) / 2  # RedEdge3
        
        # NIR bands
        extended_img[7] = nir_estimate  # NIR
        extended_img[8] = nir_estimate * 0.9  # NarrowNIR
        
        # Atmospheric bands (estimated)
        extended_img[0] = img[2] * 0.8   # Coastal (from blue)
        extended_img[9] = img[0] * 0.5   # Water vapor
        extended_img[10] = img[2] * 0.3  # Cirrus (from blue)
        
        # SWIR bands (estimated from red)
        extended_img[11] = img[0] * 0.7  # SWIR1
        extended_img[12] = img[0] * 0.5  # SWIR2
        
        return extended_img
    
    elif img.shape[0] == 4:
        st.info("🔄 **4-band RGBN image detected.** Extending to 13 bands...")
        # Assume RGBN (Red, Green, Blue, NIR)
        extended_img = np.zeros((13, img.shape[1], img.shape[2]), dtype=img.dtype)
        extended_img[1] = img[2]   # Blue
        extended_img[2] = img[1]   # Green
        extended_img[3] = img[0]   # Red
        extended_img[7] = img[3]   # NIR
        
        # Fill other bands with interpolated values
        for i in [0, 4, 5, 6, 8, 9, 10, 11, 12]:
            if i < 7:
                extended_img[i] = (img[0] + img[3]) / 2  # Red-edge interpolation
            else:
                extended_img[i] = img[3] * (0.9 - i*0.1)  # SWIR estimation
        
        return extended_img
    
    else:
        st.error(f"❌ **Unsupported band count: {img.shape[0]}**")
        st.markdown("""
        **Supported formats:**
        - 3-band RGB (will be extended to 13 bands)
        - 4-band RGBN (Red, Green, Blue, NIR)
        - 12-band Sentinel-2 (missing Cirrus, will be extended)
        - 13-band Sentinel-2 multispectral
        """)
        return None

def enhanced_preprocessing_with_band_check(image_file):
    """Enhanced preprocessing with band count validation"""
    num_bands, img_shape, profile = check_image_bands(image_file)
    
    st.write(f"📊 **Image Information:**")
    st.write(f"- Number of bands: {num_bands}")
    st.write(f"- Image shape: {img_shape}")
    st.write(f"- Data type: {profile.get('dtype', 'Unknown')}")
    st.write(f"- Coordinate system: {profile.get('crs', 'Unknown')}")
    
    with rasterio.open(image_file) as src:
        img = src.read()
    
    img = img.astype(np.float32)
    
    # Handle different band counts
    if num_bands == 12:
        st.warning("⚠️ **12-band image detected.** Adding missing Cirrus band (B10)...")
        img = extend_to_13_bands(img)
        if img is None:
            return None
        st.success("✅ **Successfully extended to 13 bands!**")
        
    elif num_bands == 13:
        st.success("✅ **13-band multispectral image detected.** Perfect for this model!")
        
    elif num_bands == 3:
        st.warning("⚠️ **3-band RGB image detected.** This model works best with 13-band Sentinel-2 data.")
        st.info("🔄 **Extending RGB to 13 bands using spectral interpolation...**")
        img = extend_to_13_bands(img)
        if img is None:
            return None
        
    elif num_bands == 4:
        st.warning("⚠️ **4-band image detected.** Extending to 13 bands...")
        img = extend_to_13_bands(img)
        if img is None:
            return None
        
    else:
        st.error(f"❌ **Unsupported band count: {num_bands}**")
        st.markdown("""
        **Supported formats:**
        - 3-band RGB (will be extended to 13 bands)
        - 4-band RGBN (Red, Green, Blue, NIR)
        - 12-band Sentinel-2 (will add missing Cirrus band)
        - 13-band Sentinel-2 multispectral
        """)
        return None
    
    # Apply preprocessing methods
    preprocessing_methods = {}
    
    # Method 1: Standard normalization
    img1 = img.copy()
    for i in range(img1.shape[0]):
        min_val, max_val = img1[i].min(), img1[i].max()
        if max_val - min_val > 1e-8:
            img1[i] = (img1[i] - min_val) / (max_val - min_val)
        else:
            img1[i] = 0
    preprocessing_methods['standard_normalization'] = img1
    
    # Method 2: Percentile-based normalization
    img2 = img.copy()
    for i in range(img2.shape[0]):
        p2, p98 = np.percentile(img2[i], [2, 98])
        img2[i] = np.clip(img2[i], p2, p98)
        if p98 - p2 > 1e-8:
            img2[i] = (img2[i] - p2) / (p98 - p2)
        else:
            img2[i] = 0
    preprocessing_methods['percentile_normalization'] = img2
    
    return preprocessing_methods

def resize_image_advanced(img, target_size=224):
    """Advanced image resizing with quality preservation"""
    _, h, w = img.shape
    
    if h == target_size and w == target_size:
        return img
    
    img_resized = []
    for band in img:
        if h >= target_size and w >= target_size:
            # Center crop for larger images
            startx = (w - target_size) // 2
            starty = (h - target_size) // 2
            resized_band = band[starty:starty+target_size, startx:startx+target_size]
        else:
            # Use cubic interpolation for resizing
            resized_band = cv2.resize(band, (target_size, target_size), interpolation=cv2.INTER_CUBIC)
        
        img_resized.append(resized_band)
    
    return np.array(img_resized)

def test_preprocessing_methods(model, preprocessing_methods, class_names):
    """Test different preprocessing methods and find the best one"""
    results = {}
    
    for method_name, img in preprocessing_methods.items():
        try:
            # Resize image
            img_resized = resize_image_advanced(img, target_size=224)
            input_tensor = torch.from_numpy(img_resized).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                
                # Calculate prediction stability
                entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1)
                max_prob = torch.max(probs, dim=1)[0]
                
                top_3_probs, top_3_indices = torch.topk(probs, 3)
                
            results[method_name] = {
                'predicted_class': class_names[top_3_indices[0][0].item()],
                'max_probability': max_prob.item(),
                'entropy': entropy.item(),
                'stability_score': max_prob.item() / (entropy.item() + 1e-8),
                'top_3_classes': [class_names[idx.item()] for idx in top_3_indices[0]],
            }
            
        except Exception as e:
            st.warning(f"Method {method_name} failed: {e}")
            results[method_name] = {
                'predicted_class': 'Error',
                'max_probability': 0.0,
                'entropy': 10.0,
                'stability_score': 0.0,
                'top_3_classes': ['Error', 'Error', 'Error'],
            }
    
    return results

@st.cache_resource
def load_model_and_explainer(model_path, class_names):
    model = CustomViTModel(num_classes=len(class_names), num_channels=13)
    
    if not Path(model_path).exists():
        st.error(f"❌ Model file not found: {model_path}")
        st.stop()
    
    try:
        checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
        loading_method = "torch.load"
    except Exception as e1:
        try:
            with open(model_path, 'rb') as f:
                checkpoint = pickle.load(f)
            loading_method = "pickle.load"
        except Exception as e2:
            try:
                checkpoint = joblib.load(model_path)
                loading_method = "joblib.load"
            except Exception as e3:
                st.error("❌ All loading methods failed")
                st.stop()
    
    st.success(f"✅ Model loaded using: {loading_method}")
    
    # Handle different checkpoint structures
    if isinstance(checkpoint, dict):
        possible_keys = ['model', 'model_state_dict', 'state_dict', 'net']
        state_dict = None
        
        for key in possible_keys:
            if key in checkpoint:
                state_dict = checkpoint[key]
                break
        
        if state_dict is None:
            st.error(f"Could not find model state dict")
            st.stop()
    else:
        if hasattr(checkpoint, 'state_dict'):
            state_dict = checkpoint.state_dict()
        else:
            state_dict = checkpoint
    
    # Clean state dict keys
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k
        if name.startswith("module."):
            name = name[7:]
        new_state_dict[name] = v
    
    try:
        model.load_state_dict(new_state_dict, strict=False)
    except Exception as e:
        st.error(f"Failed to load state dict: {e}")
        st.stop()
    
    model.to(DEVICE)
    model.eval()
    
    explainer = EnhancedEuroSATExplainer(model, class_names=class_names, device=DEVICE)
    return model, explainer

def main():
    st.set_page_config(page_title="EuroSAT ViT Enhanced", layout="wide")
    
    st.title("🛰️ EuroSAT Vision Transformer - Multi-Band Land Cover Classification")
    st.markdown("Upload a satellite image (.tif) for land cover classification. Supports 3-band RGB, 4-band RGBN, or 13-band multispectral images.")
    
    # Model path
    MODEL_PATH = "models/checkpoints/eurosat_vit_final_rtx4060.pkl"
    
    # Load model and explainer
    try:
        model, explainer = load_model_and_explainer(MODEL_PATH, CLASS_NAMES)
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        st.stop()
    
    st.markdown("---")
    
    # File uploader
    uploaded_file = st.file_uploader(
        "📁 Upload satellite image (.tif format)",
        type=["tif", "tiff"],
        help="Supports: 3-band RGB, 4-band RGBN, or 13-band Sentinel-2 multispectral images"
    )
    
    if uploaded_file is not None:
        try:
            st.markdown("---")
            
            # Check bands and preprocess
            st.subheader("🔍 Image Analysis and Preprocessing")
            
            with st.spinner("Analyzing image bands and preprocessing..."):
                preprocessing_methods = enhanced_preprocessing_with_band_check(uploaded_file)
                
                if preprocessing_methods is None:
                    st.stop()
                
                # Test preprocessing methods
                method_results = test_preprocessing_methods(model, preprocessing_methods, CLASS_NAMES)
            
            # Find the best method
            valid_methods = {k: v for k, v in method_results.items() if v['predicted_class'] != 'Error'}
            
            if not valid_methods:
                st.error("❌ All preprocessing methods failed.")
                st.stop()
            
            # Rank methods by stability score
            ranked_methods = sorted(valid_methods.items(), key=lambda x: x[1]['stability_score'], reverse=True)
            best_method = ranked_methods[0][0]
            
            st.markdown("**🧪 Preprocessing Results:**")
            
            for i, (method, result) in enumerate(ranked_methods):
                rank_icon = "🥇" if i == 0 else "🥈" if i == 1 else f"{i+1}️⃣"
                
                with st.expander(f"{rank_icon} {method.replace('_', ' ').title()} - {result['predicted_class']}"):
                    col1, col2 = st.columns([1, 1])
                    
                    with col1:
                        st.write(f"**🏆 Prediction:** {result['predicted_class']}")
                        st.write(f"**📊 Stability Score:** {result['stability_score']:.3f}")
                        st.write(f"**📈 Top 3 Classes:**")
                        for j, cls in enumerate(result['top_3_classes']):
                            st.write(f"   {j+1}. {cls}")
                    
                    with col2:
                        # Show RGB preview
                        img_resized = resize_image_advanced(preprocessing_methods[method], 224)
                        rgb_preview = np.stack([img_resized[3], img_resized[2], img_resized[1]], axis=2)
                        rgb_preview = safe_normalize_for_display(rgb_preview)
                        st.image(rgb_preview, caption=f"RGB Preview - {method}", use_column_width=True)
            
            st.success(f"🎯 **Best Method:** {best_method.replace('_', ' ').title()} (Stability: {method_results[best_method]['stability_score']:.3f})")
            
            # Use best method for analysis
            img = resize_image_advanced(preprocessing_methods[best_method], 224)
            
            st.markdown("---")
            
            # Display image composites
            st.subheader("🖼️ Image Visualization")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                rgb_display = np.stack([img[3], img[2], img[1]], axis=2)
                rgb_display = safe_normalize_for_display(rgb_display)
                st.image(rgb_display, caption="🌈 RGB Composite", use_column_width=True)
            
            with col2:
                false_color = np.stack([img[7], img[3], img[2]], axis=2)
                false_color = safe_normalize_for_display(false_color)
                st.image(false_color, caption="🍃 False Color (NIR-R-G)", use_column_width=True)
            
            with col3:
                agri_composite = np.stack([img[11], img[7], img[1]], axis=2)
                agri_composite = safe_normalize_for_display(agri_composite)
                st.image(agri_composite, caption="🚜 Agriculture (SWIR1-NIR-B)", use_column_width=True)
            
            # Final prediction
            input_tensor = torch.from_numpy(img).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                outputs = model(input_tensor)
                probs = torch.nn.functional.softmax(outputs, dim=1)
                top_5_probs, top_5_indices = torch.topk(probs, 5)
                pred = top_5_indices[0][0].item()
            
            st.markdown("---")
            
            # Display results (NO CONFIDENCE)
            st.subheader("🎯 Classification Results")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("🏷️ Predicted Land Cover", CLASS_NAMES[pred])
            with col2:
                st.metric("⚙️ Processing Method", best_method.replace('_', ' ').title())
            with col3:
                st.metric("🔧 Device", "GPU" if torch.cuda.is_available() else "CPU")
            
            # Show ranking
            st.markdown("**🏆 Classification Ranking:**")
            for i, idx in enumerate(top_5_indices[0]):
                rank_icons = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]
                st.write(f"{rank_icons[i]} **{CLASS_NAMES[idx.item()]}**")
            
            st.markdown("---")
            
            # Grad-CAM visualization
            st.subheader("🔥 Grad-CAM Analysis")
            
            with st.spinner("Generating Grad-CAM..."):
                gradcam_map, _ = explainer.generate_gradcam(input_tensor.squeeze(0), target_class=pred)
            
            if gradcam_map is not None:
                fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 5))
                
                ax1.imshow(rgb_display)
                ax1.set_title('Original RGB', fontweight='bold', fontsize=14)
                ax1.axis('off')
                
                im2 = ax2.imshow(gradcam_map, cmap='jet')
                ax2.set_title('Class Activation', fontweight='bold', fontsize=14)
                ax2.axis('off')
                plt.colorbar(im2, ax=ax2, fraction=0.046)
                
                ax3.imshow(rgb_display, alpha=0.7)
                im3 = ax3.imshow(gradcam_map, cmap='jet', alpha=0.3)
                ax3.set_title(f'Overlay\n{CLASS_NAMES[pred]}', fontweight='bold', fontsize=14)
                ax3.axis('off')
                plt.colorbar(im3, ax=ax3, fraction=0.046)
                
                st.pyplot(fig)
                plt.close()
            
            st.markdown("---")
            
            # Comprehensive analysis
            st.subheader("📊 Comprehensive Analysis")
            
            with st.spinner("Generating detailed analysis..."):
                explanation_fig = explainer.create_comprehensive_explanation(input_tensor.squeeze(0))
                st.pyplot(explanation_fig)
                plt.close()
            
            st.markdown("---")
            
            # Agricultural analysis
            st.subheader("📝 Agricultural Analysis")
            
            veg_indices = explainer.calculate_vegetation_indices(input_tensor.squeeze(0))
            band_importance, _ = explainer.analyze_spectral_importance(input_tensor.squeeze(0))
            text_exp = explainer.generate_enhanced_text_explanation(veg_indices, pred, band_importance)
            
            st.text_area("Analysis Report", text_exp, height=400)
            
            # Key insights
            st.markdown("---")
            st.subheader("💡 Key Insights")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**🌱 Vegetation Health:**")
                ndvi_mean = np.mean(veg_indices['NDVI'])
                if ndvi_mean > 0.6:
                    st.success(f"🟢 Healthy (NDVI: {ndvi_mean:.3f})")
                elif ndvi_mean > 0.3:
                    st.warning(f"🟡 Moderate (NDVI: {ndvi_mean:.3f})")
                else:
                    st.error(f"🔴 Poor (NDVI: {ndvi_mean:.3f})")
            
            with col2:
                st.markdown("**💧 Water Content:**")
                ndwi_mean = np.mean(veg_indices['NDWI'])
                if ndwi_mean > 0.1:
                    st.success(f"🔵 Adequate (NDWI: {ndwi_mean:.3f})")
                elif ndwi_mean > -0.1:
                    st.warning(f"🟡 Moderate stress (NDWI: {ndwi_mean:.3f})")
                else:
                    st.error(f"🔴 High stress (NDWI: {ndwi_mean:.3f})")
            
            st.markdown("---")
            st.info(f"🖥️ **Processing:** Device: {DEVICE} | Method: {best_method.replace('_', ' ').title()} | Model: ViT-Small")
            
        except Exception as e:
            st.error(f"❌ Error: {e}")
            st.exception(e)
    else:
        # Instructions
        st.markdown("---")
        st.info("""
       
        📊 **Supported Image Types:**
        - ✅ 13-band Sentinel-2 multispectral (best results)
        - ✅ 3-band RGB (will be extended to 13 bands)
        - ✅ 4-band RGBN (Red, Green, Blue, NIR)
        
        🏷️ **Land Cover Classes:**
        Annual Crop, Forest, Herbaceous Vegetation, Highway, Industrial, 
        Pasture, Permanent Crop, Residential, River, Sea/Lake
        """)

if __name__ == "__main__":
    main()
