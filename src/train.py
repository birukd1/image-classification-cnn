"""
Training Script for CNN Image Classification
Handles model training with data augmentation and callbacks
"""

import os
import matplotlib.pyplot as plt
import numpy as np
from data_preprocessing import DataPreprocessor
from model import CNNModel
import tensorflow as tf

class ModelTrainer:
    def __init__(self, data_dir='data/train', model_save_path='models/'):
        """
        Initialize model trainer
        
        Args:
            data_dir (str): Path to training data
            model_save_path (str): Path to save trained models
        """
        self.data_dir = data_dir
        self.model_save_path = model_save_path
        self.history = None
        
        # Create models directory
        os.makedirs(model_save_path, exist_ok=True)
    
    def train_model(self, epochs=20, fine_tune_epochs=10):
        """
        Train the CNN model with transfer learning
        
        Args:
            epochs (int): Number of initial training epochs
            fine_tune_epochs (int): Number of fine-tuning epochs
        """
        print("Starting model training...")
        
        # Initialize data preprocessor
        preprocessor = DataPreprocessor(self.data_dir)
        train_gen, val_gen = preprocessor.create_data_generators()
        
        print(f"Training samples: {train_gen.samples}")
        print(f"Validation samples: {val_gen.samples}")
        print(f"Classes: {preprocessor.get_class_names(train_gen)}")
        
        # Initialize model
        num_classes = len(train_gen.class_indices)
        cnn_model = CNNModel(num_classes=num_classes)
        model = cnn_model.build_model()
        
        # Display model summary
        cnn_model.model_summary()
        
        # Get callbacks
        callbacks = cnn_model.get_callbacks(
            os.path.join(self.model_save_path, 'best_model.h5')
        )  
      
        # Initial training
        print("\n" + "="*50)
        print("PHASE 1: Initial Training (Frozen Base Model)")
        print("="*50)
        
        history1 = model.fit(
            train_gen,
            epochs=epochs,
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1
        )
        
        # Fine-tuning
        if fine_tune_epochs > 0:
            print("\n" + "="*50)
            print("PHASE 2: Fine-tuning (Unfrozen Top Layers)")
            print("="*50)
            
            cnn_model.fine_tune_model(fine_tune_at=100)
            
            # Continue training with fine-tuning
            history2 = model.fit(
                train_gen,
                epochs=epochs + fine_tune_epochs,
                initial_epoch=history1.epoch[-1],
                validation_data=val_gen,
                callbacks=callbacks,
                verbose=1
            )
            
            # Combine histories
            self.history = self._combine_histories(history1, history2)
        else:
            self.history = history1
        
        # Save final model
        final_model_path = os.path.join(self.model_save_path, 'trained_model.h5')
        cnn_model.save_model(final_model_path)
        
        print(f"\nTraining completed!")
        print(f"Model saved to: {final_model_path}")
        
        return model, self.history
    
    def _combine_histories(self, hist1, hist2):
        """Combine two training histories"""
        combined_history = {}
        for key in hist1.history.keys():
            combined_history[key] = hist1.history[key] + hist2.history[key]
        
        # Create a mock history object
        class CombinedHistory:
            def __init__(self, history_dict):
                self.history = history_dict
        
        return CombinedHistory(combined_history)
    
    def plot_training_history(self, save_path=None):
        """
        Plot training history
        
        Args:
            save_path (str): Path to save the plot
        """
        if self.history is None:
            print("No training history available. Train the model first.")
            return
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot accuracy
        ax1.plot(self.history.history['accuracy'], label='Training Accuracy')
        ax1.plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        ax1.set_title('Model Accuracy')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)
        
        # Plot loss
        ax2.plot(self.history.history['loss'], label='Training Loss')
        ax2.plot(self.history.history['val_loss'], label='Validation Loss')
        ax2.set_title('Model Loss')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Training history plot saved to: {save_path}")
        
        plt.show()

if __name__ == "__main__":
    # Initialize trainer
    trainer = ModelTrainer()
    
    # Train model
    model, history = trainer.train_model(epochs=15, fine_tune_epochs=5)
    
    # Plot results
    trainer.plot_training_history('models/training_history.png')
    
    print("Training completed successfully!")