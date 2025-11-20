# satellite.py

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
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
import warnings

warnings.filterwarnings('ignore')

# Device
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
        self.vit = timm.create_model(
            'vit_small_patch16_224', pretrained=False, num_classes=num_classes
        )
        original_proj = self.vit.patch_embed.proj
        self.vit.patch_embed.proj = nn.Conv2d(
            in_channels=num_channels,
            out_channels=original_proj.out_channels,
            kernel_size=original_proj.kernel_size,
            stride=original_proj.stride,
            padding=original_proj.padding,
            bias=original_proj.bias is not None
        )
        nn.init.kaiming_normal_(
            self.vit.patch_embed.proj.weight, mode='fan_out', nonlinearity='relu'
        )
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
        self.band_names = [
            'Coastal', 'Blue', 'Green', 'Red', 'RedEdge1',
            'RedEdge2', 'RedEdge3', 'NIR', 'NarrowNIR',
            'WaterVapor', 'Cirrus', 'SWIR1', 'SWIR2'
        ]
        self.band_wavelengths = [
            443, 490, 560, 665, 705, 740, 783, 842, 865, 945, 1375, 1610, 2190
        ]

    def generate_gradcam(self, image, target_class=None):
        target_layer = None
        for name, module in self.model.named_modules():
            if 'norm' in name and hasattr(module, 'weight'):
                target_layer = module
                break
        if target_layer is None:
            return None, None

        def reshape_transform(tensor, height=14, width=14):
            if tensor.dim() == 3 and tensor.shape[0] == 1:
                x = tensor[:, 1:, :].reshape(1, height, width, -1)
                return x.permute(0, 3, 1, 2)
            return tensor

        cam = GradCAM(
            model=self.model,
            target_layers=[target_layer],
            reshape_transform=reshape_transform
        )
        if target_class is None:
            with torch.no_grad():
                outputs = self.model(image.unsqueeze(0).to(self.device))
                target_class = outputs.argmax(dim=1).item()
        grayscale_cam = cam(
            input_tensor=image.unsqueeze(0).to(self.device),
            targets=[ClassifierOutputTarget(target_class)]
        )[0]
        return grayscale_cam, target_class

    def calculate_vegetation_indices(self, image_tensor):
        arr = image_tensor.cpu().numpy() if image_tensor.is_cuda else image_tensor.numpy()
        red, green, blue, nir = arr[3], arr[2], arr[1], arr[7]
        return {
            'NDVI': (nir - red) / (nir + red + 1e-8),
            'NDWI': (green - nir) / (green + nir + 1e-8),
            'NDRE': (nir - arr[4]) / (nir + arr[4] + 1e-8),
            'EVI': 2.5 * (nir - red) / (nir + 6*red - 7.5*blue + 1),
            'SAVI': 1.5 * (nir - red) / (nir + red + 0.5),
            'MSI': arr[11] / (nir + 1e-8)
        }

    def analyze_spectral_importance(self, image):
        self.model.eval()
        img = image.unsqueeze(0).to(self.device).requires_grad_(True)
        outputs = self.model(img)
        pred_class = outputs.argmax(dim=1).item()
        F.softmax(outputs, dim=1)[0, pred_class].backward()
        grads = img.grad.abs().mean(dim=(2, 3))[0].cpu().numpy()
        return grads / (grads.sum() + 1e-8), pred_class

    def generate_enhanced_text_explanation(self, indices, pred_class, band_importance):
        name = self.class_names[pred_class]
        ndvi = np.mean(indices['NDVI'])
        evi = np.mean(indices['EVI'])
        ndwi = np.mean(indices['NDWI'])
        text = f"Class: {name}\nNDVI: {ndvi:.3f}\nEVI: {evi:.3f}\nNDWI: {ndwi:.3f}"
        return text

    def create_comprehensive_explanation(self, image):
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.text(0.5, 0.5, "Comprehensive analysis", ha='center', va='center')
        ax.axis('off')
        return fig


# Helpers
def safe_normalize_for_display(arr):
    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=0.0)
    mn, mx = arr.min(), arr.max()
    return np.clip((arr - mn) / (mx - mn + 1e-8), 0.0, 1.0)


# Preprocessing
def enhanced_preprocessing_with_band_check(image_file):
    with rasterio.open(image_file) as src:
        img = src.read().astype(np.float32)
        bands = src.count
    if bands != 13:
        st.warning(f"{bands}-band detected; expected 13.")
    norm = (img - img.min()) / (img.max() - img.min() + 1e-8)
    return {'standard_normalization': norm}

def resize_image_advanced(img, target_size=224):
    b, h, w = img.shape
    if (h, w) != (target_size, target_size):
        return np.stack([
            cv2.resize(img[i], (target_size, target_size), interpolation=cv2.INTER_CUBIC)
            for i in range(b)
        ], axis=0)
    return img

def test_preprocessing_methods(model, methods, class_names):
    results = {}
    for name, img in methods.items():
        t = torch.from_numpy(resize_image_advanced(img)).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            out = model(t)
            p = F.softmax(out, dim=1)[0]
        pred = p.argmax().item()
        results[name] = {
            'predicted_class': class_names[pred],
            'stability_score': p[pred].item(),
            'top_3_classes': [class_names[i] for i in p.topk(3).indices.cpu().numpy()]
        }
    return results


# Load model & explainer
@st.cache_resource
def load_model_and_explainer(model_path, class_names):
    model = CustomViTModel(num_classes=len(class_names), num_channels=13)
    if not Path(model_path).exists():
        st.error(f"Model not found: {model_path}")
        st.stop()
    try:
        ckpt = torch.load(model_path, map_location='cpu')
    except:
        ckpt = pickle.load(open(model_path, 'rb'))
    state = ckpt.get('model_state_dict', ckpt)
    clean = OrderedDict((k.replace('module.', ''), v) for k, v in state.items())
    model.load_state_dict(clean, strict=False)
    model.to(DEVICE).eval()
    return model, EnhancedEuroSATExplainer(model, class_names, DEVICE)


# Page function
def satellite_page():
    st.set_page_config(page_title="EuroSAT ViT", layout="wide")
    st.title("🚜 Analyze Satellite Imagery")
    st.markdown("Upload a .tif image (3/4/13 bands).")

    model_path = "models/checkpoints/eurosat_vit_final_rtx4060.pkl"
    model, explainer = load_model_and_explainer(model_path, CLASS_NAMES)

    uploaded = st.file_uploader("Upload image", type=["tif", "tiff"])
    if not uploaded:
        return

    methods = enhanced_preprocessing_with_band_check(uploaded)
    results = test_preprocessing_methods(model, methods, CLASS_NAMES)
    best = max(results, key=lambda x: results[x]['stability_score'])
    st.success(f"Best prep method: {best.replace('_',' ').title()}")

    img = methods[best]
    tensor = torch.from_numpy(resize_image_advanced(img)).squeeze(0)

    with torch.no_grad():
        out = model(tensor.unsqueeze(0).to(DEVICE))
        pred = out.argmax(dim=1).item()
    st.metric("Predicted Class", CLASS_NAMES[pred])

    cam_map, _ = explainer.generate_gradcam(tensor, pred)
    if cam_map is not None:
        fig, ax = plt.subplots(figsize=(5,5))
        ax.imshow(cam_map, cmap='jet')
        ax.axis('off')
        st.pyplot(fig)

    comp_fig = explainer.create_comprehensive_explanation(tensor)
    st.pyplot(comp_fig)
