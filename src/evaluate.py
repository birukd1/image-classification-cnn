"""
Model Evaluation and Prediction Module
Handles model evaluation, predictions, and performance metrics
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing import image
import os
from PIL import Image

class ModelEvaluator:
    def __init__(self, model_path='models/trained_model.h5'):
        """
        Initialize model evaluator
        
        Args:
            model_path (str): Path to trained model
        """
        self.model_path = model_path
        self.model = None
        self.class_names = ['Cat', 'Dog']  # Default for cats vs dogs
        
    def load_model(self):
        """Load the trained model"""
        try:
            self.model = tf.keras.models.load_model(self.model_path)
            print(f"Model loaded successfully from {self.model_path}")
            return True
        except Exception as e:
            print(f"Error loading model: {e}")
            return False
    
    def evaluate_model(self, test_generator):
        """
        Evaluate model performance on test data
        
        Args:
            test_generator: Test data generator
            
        Returns:
            dict: Evaluation metrics
        """
        if self.model is None:
            if not self.load_model():
                return None
        
        print("Evaluating model on test data...")
        
        # Get predictions
        predictions = self.model.predict(test_generator, verbose=1)
        predicted_classes = np.argmax(predictions, axis=1)
        
        # Get true labels
        true_classes = test_generator.classes
        
        # Calculate metrics
        test_loss, test_accuracy = self.model.evaluate(test_generator, verbose=0)
        
        # Classification report
        report = classification_report(
            true_classes, 
            predicted_classes, 
            target_names=self.class_names,
            output_dict=True
        )
        
        results = {
            'test_loss': test_loss,
            'test_accuracy': test_accuracy,
            'classification_report': report,
            'predictions': predictions,
            'predicted_classes': predicted_classes,
            'true_classes': true_classes
        }
        
        return results
    
    def plot_confusion_matrix(self, true_classes, predicted_classes, save_path=None):
        """
        Plot confusion matrix
        
        Args:
            true_classes: True class labels
            predicted_classes: Predicted class labels
            save_path (str): Path to save the plot
        """
        cm = confusion_matrix(true_classes, predicted_classes)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=self.class_names, 
                   yticklabels=self.class_names)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to: {save_path}")
        
        plt.show()
    
    def predict_single_image(self, image_path, show_image=True):
        """
        Predict class for a single image
        
        Args:
            image_path (str): Path to image file
            show_image (bool): Whether to display the image
            
        Returns:
            dict: Prediction results
        """
        if self.model is None:
            if not self.load_model():
                return None
        
        try:
            # Load and preprocess image
            img = image.load_img(image_path, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = img_array / 255.0
            
            # Make prediction
            predictions = self.model.predict(img_array, verbose=0)
            predicted_class = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class]
            
            result = {
                'predicted_class': self.class_names[predicted_class],
                'confidence': float(confidence),
                'all_predictions': {
                    self.class_names[i]: float(predictions[0][i]) 
                    for i in range(len(self.class_names))
                }
            }
            
            if show_image:
                plt.figure(figsize=(8, 6))
                plt.imshow(img)
                plt.title(f'Prediction: {result["predicted_class"]} '
                         f'(Confidence: {result["confidence"]:.2%})')
                plt.axis('off')
                plt.show()
            
            return result
            
        except Exception as e:
            print(f"Error predicting image: {e}")
            return None
    
    def batch_predict(self, image_folder, output_file='predictions.txt'):
        """
        Predict classes for all images in a folder
        
        Args:
            image_folder (str): Path to folder containing images
            output_file (str): File to save predictions
        """
        if self.model is None:
            if not self.load_model():
                return
        
        predictions = []
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.gif']
        
        for filename in os.listdir(image_folder):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_path = os.path.join(image_folder, filename)
                result = self.predict_single_image(image_path, show_image=False)
                
                if result:
                    predictions.append({
                        'filename': filename,
                        'predicted_class': result['predicted_class'],
                        'confidence': result['confidence']
                    })
                    print(f"{filename}: {result['predicted_class']} "
                          f"({result['confidence']:.2%})")
        
        # Save predictions to file
        with open(output_file, 'w') as f:
            f.write("Filename,Predicted_Class,Confidence\n")
            for pred in predictions:
                f.write(f"{pred['filename']},{pred['predicted_class']},"
                       f"{pred['confidence']:.4f}\n")
        
        print(f"\nPredictions saved to: {output_file}")
        return predictions

if __name__ == "__main__":
    # Example usage
    evaluator = ModelEvaluator()
    
    # Load model
    if evaluator.load_model():
        print("Model loaded successfully!")
        
        # Example: Predict single image (you need to provide an image path)
        # result = evaluator.predict_single_image('path/to/your/image.jpg')
        # print(result)
        
        print("Evaluator ready for predictions!")
    else:
        print("Failed to load model. Please train the model first.")