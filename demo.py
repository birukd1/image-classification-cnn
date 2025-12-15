#!/usr/bin/env python3
"""
Demo Script for Image Classification CNN
Quick demonstration of the trained model
"""

import os
import sys
import tensorflow as tf
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

# Add src directory to path
sys.path.append('src')

try:
    from src.model import CNNModel
    from src.evaluate import ModelEvaluator
    from src.data_preprocessing import DataPreprocessor
except ImportError:
    print("Error: Could not import modules. Make sure you're in the project root directory.")
    sys.exit(1)

def main():
    """Main demo function"""
    print("🎯 Image Classification CNN Demo")
    print("=" * 50)
    
    # Check if model exists
    model_path = 'models/trained_model.h5'
    if not os.path.exists(model_path):
        print("❌ Trained model not found!")
        print("Please train the model first by running:")
        print("  python src/train.py")
        print("  OR")
        print("  jupyter notebook notebooks/cnn_image_classification.ipynb")
        return
    
    # Load model
    print("📥 Loading trained model...")
    evaluator = ModelEvaluator(model_path)
    
    if not evaluator.load_model():
        print("❌ Failed to load model!")
        return
    
    print("✅ Model loaded successfully!")
    
    # Model info
    print(f"\nModel Architecture:")
    print(f"- Input Shape: (224, 224, 3)")
    print(f"- Classes: {evaluator.class_names}")
    print(f"- Model Size: {os.path.getsize(model_path) / (1024*1024):.1f} MB")
    
    # Demo options
    print("\n🚀 Demo Options:")
    print("1. Predict sample images (if available)")
    print("2. Show model summary")
    print("3. Exit")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-3): ").strip()
            
            if choice == '1':
                demo_predictions(evaluator)
            elif choice == '2':
                show_model_summary(evaluator)
            elif choice == '3':
                print("👋 Thanks for using the demo!")
                break
            else:
                print("❌ Invalid choice. Please enter 1, 2, or 3.")
                
        except KeyboardInterrupt:
            print("\n👋 Demo interrupted. Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

def demo_predictions(evaluator):
    """Demo predictions on sample images"""
    print("\n🔍 Looking for sample images...")
    
    # Look for images in common directories
    image_dirs = ['data/test', 'data/validation', 'samples', '.']
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    
    sample_images = []
    for directory in image_dirs:
        if os.path.exists(directory):
            for file in os.listdir(directory):
                if any(file.lower().endswith(ext) for ext in image_extensions):
                    sample_images.append(os.path.join(directory, file))
                    if len(sample_images) >= 3:  # Limit to 3 samples
                        break
        if sample_images:
            break
    
    if not sample_images:
        print("❌ No sample images found!")
        print("To test predictions, add some .jpg or .png images to:")
        print("  - data/test/")
        print("  - samples/")
        print("  - current directory")
        return
    
    print(f"✅ Found {len(sample_images)} sample image(s)")
    
    for i, image_path in enumerate(sample_images, 1):
        print(f"\n📸 Predicting image {i}: {os.path.basename(image_path)}")
        
        try:
            result = evaluator.predict_single_image(image_path, show_image=False)
            if result:
                print(f"   Prediction: {result['predicted_class']}")
                print(f"   Confidence: {result['confidence']:.2%}")
                
                # Show top predictions
                predictions = result['all_predictions']
                print("   All predictions:")
                for class_name, confidence in predictions.items():
                    print(f"     {class_name}: {confidence:.2%}")
            else:
                print(f"   ❌ Failed to predict image")
                
        except Exception as e:
            print(f"   ❌ Error predicting image: {e}")

def show_model_summary(evaluator):
    """Show model architecture summary"""
    print("\n📊 Model Architecture Summary:")
    print("=" * 50)
    
    try:
        evaluator.model.summary()
        
        # Count parameters
        trainable_params = sum([tf.keras.backend.count_params(w) for w in evaluator.model.trainable_weights])
        non_trainable_params = sum([tf.keras.backend.count_params(w) for w in evaluator.model.non_trainable_weights])
        
        print(f"\n📈 Parameter Count:")
        print(f"   Trainable: {trainable_params:,}")
        print(f"   Non-trainable: {non_trainable_params:,}")
        print(f"   Total: {trainable_params + non_trainable_params:,}")
        
    except Exception as e:
        print(f"❌ Error showing model summary: {e}")

if __name__ == "__main__":
    main()