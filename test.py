import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
import json
from pathlib import Path
import rasterio
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import time
import os

# Disable cache files
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'

# Import your modules
from config import get_config
from vit import create_model
from dataset import create_eurosat_loaders
from explainability import EnhancedEuroSATExplainer

class ComprehensiveModelTester:
    def __init__(self, model_path, device='cuda'):
        self.config = get_config()
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.model_path = Path(model_path)
        
        # Load model
        self.model = self._load_model()
        
        # Load dataset
        _, _, self.test_loader, self.class_names = create_eurosat_loaders()
        
        # Initialize explainer
        self.explainer = EnhancedEuroSATExplainer(self.model, self.class_names, self.device)
        
        print(f"✅ Model loaded from: {self.model_path}")
        print(f"🖥️  Device: {self.device}")
        print(f"🎯 Classes: {self.class_names}")
        print(f"📊 Test samples: {len(self.test_loader.dataset)}")
        
    def _load_model(self):
        """Load the trained model from checkpoint"""
        
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")
        
        # Create model architecture
        model = create_model()
        
        # Load checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Move to device and set to eval mode
        model.to(self.device)
        model.eval()
        
        # Print model info
        print(f"📊 Training epoch: {checkpoint.get('epoch', 'Unknown')}")
        val_acc = checkpoint.get('val_accuracy', checkpoint.get('best_val_acc', 'Unknown'))
        print(f"📈 Validation accuracy: {val_acc:.4f}" if isinstance(val_acc, float) else f"📈 Validation accuracy: {val_acc}")
        
        return model
    
    def comprehensive_evaluation(self):
        """Run comprehensive model evaluation"""
        print(f"\n🔬 Running comprehensive evaluation on {len(self.test_loader.dataset)} samples...")
        print("=" * 60)
        
        start_time = time.time()
        
        all_predictions = []
        all_true_labels = []
        all_confidences = []
        correct_predictions = 0
        total_predictions = 0
        
        class_correct = {}
        class_total = {}
        
        # Initialize per-class counters
        for class_name in self.class_names:
            class_correct[class_name] = 0
            class_total[class_name] = 0
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_loader):
                images = batch['image'].to(self.device)
                true_labels = batch['label'].squeeze()
                
                # Forward pass
                outputs = self.model(images)
                probabilities = F.softmax(outputs, dim=1)
                predicted_labels = torch.argmax(outputs, dim=1)
                confidences = torch.max(probabilities, dim=1)[0]
                
                # Collect results
                all_predictions.extend(predicted_labels.cpu().numpy())
                all_true_labels.extend(true_labels.numpy())
                all_confidences.extend(confidences.cpu().numpy())
                
                # Calculate batch accuracy
                batch_correct = (predicted_labels.cpu() == true_labels).sum().item()
                correct_predictions += batch_correct
                total_predictions += len(true_labels)
                
                # Per-class accuracy
                for i in range(len(true_labels)):
                    true_class = self.class_names[true_labels[i]]
                    pred_class = self.class_names[predicted_labels[i]]
                    
                    class_total[true_class] += 1
                    if true_class == pred_class:
                        class_correct[true_class] += 1
                
                # Progress indicator
                if batch_idx % 10 == 0:
                    current_acc = correct_predictions / total_predictions if total_predictions > 0 else 0
                    print(f"  Batch {batch_idx+1}/{len(self.test_loader)} - Current accuracy: {current_acc:.4f}")
        
        eval_time = time.time() - start_time
        overall_accuracy = correct_predictions / total_predictions
        
        print(f"\n📊 COMPREHENSIVE EVALUATION RESULTS")
        print("=" * 60)
        print(f"⏱️  Evaluation time: {eval_time:.2f} seconds")
        print(f"🎯 Overall Accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.1f}%)")
        print(f"✅ Correct predictions: {correct_predictions}/{total_predictions}")
        print(f"📈 Average confidence: {np.mean(all_confidences):.4f}")
        
        # Baseline comparison
        baseline_accuracy = 0.70
        improvement = (overall_accuracy - baseline_accuracy) * 100
        print(f"📊 Improvement from baseline (70%): {improvement:+.1f}%")
        
        if overall_accuracy >= 0.85:
            print(f"🎯 SUCCESS: Target accuracy achieved! ({overall_accuracy*100:.1f}% ≥ 85%)")
        elif overall_accuracy >= 0.80:
            print(f"🟡 GOOD: Strong performance! ({overall_accuracy*100:.1f}%)")
        else:
            print(f"🔄 PROGRESS: Room for improvement ({overall_accuracy*100:.1f}%)")
        
        # Per-class analysis
        print(f"\n📈 PER-CLASS PERFORMANCE:")
        print("-" * 60)
        
        class_accuracies = []
        for class_name in self.class_names:
            if class_total[class_name] > 0:
                class_acc = class_correct[class_name] / class_total[class_name]
                class_accuracies.append(class_acc)
                print(f"{class_name:<20}: {class_acc:.4f} ({class_acc*100:.1f}%) - {class_correct[class_name]}/{class_total[class_name]} samples")
            else:
                print(f"{class_name:<20}: No samples")
        
        # Classification report
        print(f"\n📊 DETAILED CLASSIFICATION REPORT:")
        print("-" * 60)
        report = classification_report(all_true_labels, all_predictions, 
                                     target_names=self.class_names, 
                                     digits=4)
        print(report)
        
        return {
            'overall_accuracy': overall_accuracy,
            'all_predictions': all_predictions,
            'all_true_labels': all_true_labels,
            'all_confidences': all_confidences,
            'class_accuracies': dict(zip(self.class_names, class_accuracies)),
            'evaluation_time': eval_time
        }
    
    def test_random_samples(self, num_samples=5):
        """Test model on random samples with detailed analysis"""
        # Get all test samples
        all_samples = []
        for batch in self.test_loader:
            for i in range(len(batch['image'])):
                sample = {
                    'image': batch['image'][i],
                    'label': batch['label'][i].item(),
                    'class_name': batch['class_name'][i],
                    'image_id': batch['image_id'][i]
                }
                all_samples.append(sample)
        
        print(f"\n🧪 Testing on {num_samples} random samples from {len(all_samples)} total samples")
        print("=" * 70)
        
        # Select random samples
        random_indices = random.sample(range(len(all_samples)), num_samples)
        
        detailed_results = []
        
        for i, idx in enumerate(random_indices):
            sample = all_samples[idx]
            
            # Prepare input
            image = sample['image'].unsqueeze(0).to(self.device)
            true_label = sample['label']
            true_class = sample['class_name']
            image_id = sample['image_id']
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(image)
                probabilities = F.softmax(outputs, dim=1).squeeze()
                predicted_label = torch.argmax(outputs, dim=1).item()
                confidence = probabilities[predicted_label].item()
                predicted_class = self.class_names[predicted_label]
            
            # Check if correct
            is_correct = predicted_label == true_label
            
            # Store results
            result = {
                'sample_idx': i + 1,
                'image_id': image_id,
                'true_class': true_class,
                'predicted_class': predicted_class,
                'confidence': confidence,
                'is_correct': is_correct,
                'probabilities': probabilities.cpu().numpy()
            }
            detailed_results.append(result)
            
            # Display results
            print(f"\n🔍 Sample {i+1}: {image_id}")
            print(f"   📂 True Class: {true_class}")
            print(f"   🎯 Predicted: {predicted_class}")
            print(f"   📊 Confidence: {confidence:.4f} ({confidence*100:.1f}%)")
            print(f"   ✅ Correct: {'YES' if is_correct else 'NO'}")
            
            # Show top 3 predictions
            top3_probs, top3_indices = torch.topk(probabilities, 3)
            print(f"   🏆 Top 3 predictions:")
            for j, (prob, class_idx) in enumerate(zip(top3_probs, top3_indices)):
                symbol = "🥇" if j == 0 else "🥈" if j == 1 else "🥉"
                print(f"      {symbol} {self.class_names[class_idx.item()]}: {prob.item():.4f}")
        
        # Calculate accuracy for this subset
        correct_count = sum(1 for r in detailed_results if r['is_correct'])
        subset_accuracy = correct_count / len(detailed_results)
        avg_confidence = np.mean([r['confidence'] for r in detailed_results])
        
        print(f"\n📊 Random Sample Results:")
        print(f"   ✅ Correct: {correct_count}/{len(detailed_results)}")
        print(f"   🎯 Accuracy: {subset_accuracy:.4f} ({subset_accuracy*100:.1f}%)")
        print(f"   📈 Avg Confidence: {avg_confidence:.4f}")
        
        return detailed_results
    
    def visualize_predictions(self, sample_indices=None, num_samples=4):
        """Visualize predictions with satellite images and explanations"""
        
        if sample_indices is None:
            # Get random samples
            all_samples = []
            for batch in self.test_loader:
                for i in range(len(batch['image'])):
                    sample = {
                        'image': batch['image'][i],
                        'label': batch['label'][i].item(),
                        'class_name': batch['class_name'][i],
                        'image_id': batch['image_id'][i]
                    }
                    all_samples.append(sample)
            
            sample_indices = random.sample(range(len(all_samples)), num_samples)
            samples = [all_samples[idx] for idx in sample_indices]
        else:
            all_samples = []
            for batch in self.test_loader:
                for i in range(len(batch['image'])):
                    sample = {
                        'image': batch['image'][i],
                        'label': batch['label'][i].item(),
                        'class_name': batch['class_name'][i],
                        'image_id': batch['image_id'][i]
                    }
                    all_samples.append(sample)
            samples = [all_samples[idx] for idx in sample_indices]
        
        # Create comprehensive visualization
        fig, axes = plt.subplots(3, len(samples), figsize=(5*len(samples), 12))
        if len(samples) == 1:
            axes = axes.reshape(-1, 1)
        
        for i, sample in enumerate(samples):
            image = sample['image']
            true_label = sample['label']
            true_class = sample['class_name']
            image_id = sample['image_id']
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(image.unsqueeze(0).to(self.device))
                probabilities = F.softmax(outputs, dim=1).squeeze()
                predicted_label = torch.argmax(outputs, dim=1).item()
                confidence = probabilities[predicted_label].item()
                predicted_class = self.class_names[predicted_label]
            
            # Convert tensor to numpy
            if image.is_cuda:
                image_np = image.cpu().numpy()
            else:
                image_np = image.numpy()
            
            # RGB visualization (bands 3,2,1 for Red,Green,Blue)
            rgb_image = np.stack([image_np[3], image_np[2], image_np[1]], axis=2)
            rgb_image = np.transpose(rgb_image, (1, 2, 0))
            rgb_image = np.clip(rgb_image, 0, 1)
            
            # False Color visualization (NIR,Red,Green)
            false_color = np.stack([image_np[7], image_np[3], image_np[2]], axis=2)
            false_color = np.transpose(false_color, (1, 2, 0))
            false_color = np.clip(false_color, 0, 1)
            
            # Agriculture composite (SWIR1, NIR, Blue)
            agri_composite = np.stack([image_np[11], image_np[7], image_np[1]], axis=2)
            agri_composite = np.transpose(agri_composite, (1, 2, 0))
            agri_composite = np.clip(agri_composite, 0, 1)
            
            # Plot RGB
            axes[0, i].imshow(rgb_image)
            axes[0, i].set_title(f'RGB Composite\n{image_id}', fontweight='bold')
            axes[0, i].axis('off')
            
            # Plot False Color with prediction
            axes[1, i].imshow(false_color)
            
            # Color-code the prediction (green if correct, red if wrong)
            is_correct = predicted_class == true_class
            title_color = 'green' if is_correct else 'red'
            
            title = f'False Color (NIR-R-G)\nTrue: {true_class}\nPred: {predicted_class}\nConf: {confidence:.3f}'
            axes[1, i].set_title(title, fontweight='bold', color=title_color)
            axes[1, i].axis('off')
            
            # Plot Agriculture composite
            axes[2, i].imshow(agri_composite)
            
            # Add vegetation health info
            # Calculate NDVI for quick health assessment
            nir = image_np[7]
            red = image_np[3]
            ndvi = np.mean((nir - red) / (nir + red + 1e-8))
            
            health_status = "Healthy" if ndvi > 0.5 else "Moderate" if ndvi > 0.3 else "Stressed"
            health_color = "green" if ndvi > 0.5 else "orange" if ndvi > 0.3 else "red"
            
            agri_title = f'Agriculture Composite\nNDVI: {ndvi:.3f}\nHealth: {health_status}'
            axes[2, i].set_title(agri_title, fontweight='bold', color=health_color)
            axes[2, i].axis('off')
        
        plt.suptitle('EuroSAT ViT Model - Comprehensive Prediction Analysis', 
                     fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        return fig
    
    def generate_confusion_matrix(self, results):
        """Generate and display confusion matrix"""
        
        # Create confusion matrix
        cm = confusion_matrix(results['all_true_labels'], results['all_predictions'])
        
        # Plot confusion matrix
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.class_names, yticklabels=self.class_names)
        
        plt.title(f'Confusion Matrix - Overall Accuracy: {results["overall_accuracy"]:.4f}', 
                 fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontweight='bold')
        plt.xlabel('Predicted Label', fontweight='bold')
        plt.xticks(rotation=45)
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()
        
        return cm
    
    def save_results(self, results, detailed_results=None, output_dir="test_results"):
        """Save comprehensive test results"""
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Save main results
        main_results = {
            'overall_accuracy': results['overall_accuracy'],
            'class_accuracies': results['class_accuracies'],
            'evaluation_time': results['evaluation_time'],
            'total_samples': len(results['all_true_labels']),
            'timestamp': str(datetime.now())
        }
        
        with open(output_path / 'test_results.json', 'w') as f:
            json.dump(main_results, f, indent=2)
        
        # Save detailed classification report
        report = classification_report(results['all_true_labels'], results['all_predictions'], 
                                     target_names=self.class_names, output_dict=True)
        
        with open(output_path / 'classification_report.json', 'w') as f:
            json.dump(report, f, indent=2)
        
        # Save detailed sample results if available
        if detailed_results:
            # Convert numpy arrays to lists for JSON serialization
            for result in detailed_results:
                result['probabilities'] = result['probabilities'].tolist()
            
            with open(output_path / 'detailed_sample_results.json', 'w') as f:
                json.dump(detailed_results, f, indent=2)
        
        print(f"💾 Results saved to: {output_path}")

def main():
    """Main function to run comprehensive model testing"""
    
    # Configuration
    model_path = "models/checkpoints/best_model.pth"
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print("🚀 EuroSAT ViT Comprehensive Model Testing")
    print("=" * 60)
    print("🧪 Features: Full evaluation, random sampling, visualization, explanations")
    print("=" * 60)
    
    try:
        # Initialize tester
        tester = ComprehensiveModelTester(model_path, device)
        
        # 1. Comprehensive evaluation
        print("\n1️⃣ COMPREHENSIVE EVALUATION")
        results = tester.comprehensive_evaluation()
        
        # 2. Random sample testing
        print("\n2️⃣ RANDOM SAMPLE ANALYSIS")
        detailed_results = tester.test_random_samples(num_samples=5)
        
        # 3. Visualization
        print("\n3️⃣ PREDICTION VISUALIZATION")
        print("🖼️  Generating comprehensive visualizations...")
        tester.visualize_predictions(num_samples=4)
        
        # 4. Confusion matrix
        print("\n4️⃣ CONFUSION MATRIX ANALYSIS")
        tester.generate_confusion_matrix(results)
        
        # 5. Save results
        print("\n5️⃣ SAVING RESULTS")
        tester.save_results(results, detailed_results)
        
        print(f"\n🎉 Comprehensive testing completed!")
        print(f"📊 Overall accuracy: {results['overall_accuracy']:.4f} ({results['overall_accuracy']*100:.1f}%)")
        print(f"⏱️ Total evaluation time: {results['evaluation_time']:.2f}s")
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("💡 Make sure you have trained the model first!")
        print("💡 Run: python main.py --mode train")
    except Exception as e:
        print(f"❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
