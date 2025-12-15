"""
CNN Model Architecture with Transfer Learning
Implements MobileNetV2-based image classification model
"""

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import os

class CNNModel:
    def __init__(self, num_classes=2, img_size=(224, 224, 3), learning_rate=0.0001):
        """
        Initialize CNN model with transfer learning
        
        Args:
            num_classes (int): Number of output classes
            img_size (tuple): Input image dimensions
            learning_rate (float): Learning rate for optimizer
        """
        self.num_classes = num_classes
        self.img_size = img_size
        self.learning_rate = learning_rate
        self.model = None
        
    def build_model(self):
        """
        Build CNN model using MobileNetV2 as base
        
        Returns:
            tf.keras.Model: Compiled model
        """
        # Load pre-trained MobileNetV2
        base_model = MobileNetV2(
            weights='imagenet',
            include_top=False,
            input_shape=self.img_size
        )
        
        # Freeze base model layers
        base_model.trainable = False
        
        # Add custom classifier
        model = Sequential([
            base_model,
            GlobalAveragePooling2D(),
            Dropout(0.2),
            Dense(128, activation='relu'),
            Dropout(0.2),
            Dense(self.num_classes, activation='softmax')
        ])
        
        # Compile model
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        self.model = model
        return model
    
    def fine_tune_model(self, fine_tune_at=100):
        """
        Fine-tune the model by unfreezing top layers
        
        Args:
            fine_tune_at (int): Layer index to start fine-tuning from
        """
        if self.model is None:
            raise ValueError("Model must be built first")
        
        # Unfreeze the base model
        base_model = self.model.layers[0]
        base_model.trainable = True
        
        # Fine-tune from this layer onwards
        for layer in base_model.layers[:fine_tune_at]:
            layer.trainable = False
        
        # Recompile with lower learning rate
        self.model.compile(
            optimizer=Adam(learning_rate=self.learning_rate/10),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print(f"Fine-tuning from layer {fine_tune_at}")
    
    def get_callbacks(self, model_save_path='models/best_model.h5'):
        """
        Get training callbacks
        
        Args:
            model_save_path (str): Path to save best model
            
        Returns:
            list: List of callbacks
        """
        callbacks = [
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,
                restore_best_weights=True,
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-7,
                verbose=1
            ),
            ModelCheckpoint(
                model_save_path,
                monitor='val_accuracy',
                save_best_only=True,
                verbose=1
            )
        ]
        
        return callbacks
    
    def model_summary(self):
        """Print model architecture summary"""
        if self.model is None:
            raise ValueError("Model must be built first")
        
        print("Model Architecture:")
        print("=" * 50)
        self.model.summary()
        
        # Count trainable parameters
        trainable_params = sum([tf.keras.backend.count_params(w) for w in self.model.trainable_weights])
        non_trainable_params = sum([tf.keras.backend.count_params(w) for w in self.model.non_trainable_weights])
        
        print(f"\nTrainable parameters: {trainable_params:,}")
        print(f"Non-trainable parameters: {non_trainable_params:,}")
        print(f"Total parameters: {trainable_params + non_trainable_params:,}")
    
    def save_model(self, filepath='models/trained_model.h5'):
        """
        Save the trained model
        
        Args:
            filepath (str): Path to save the model
        """
        if self.model is None:
            raise ValueError("Model must be built first")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        self.model.save(filepath)
        print(f"Model saved to {filepath}")
    
    def load_model(self, filepath):
        """
        Load a pre-trained model
        
        Args:
            filepath (str): Path to the saved model
        """
        self.model = tf.keras.models.load_model(filepath)
        print(f"Model loaded from {filepath}")
        return self.model

if __name__ == "__main__":
    # Example usage
    cnn = CNNModel(num_classes=2)
    model = cnn.build_model()
    cnn.model_summary()
    
    print("\nModel built successfully!")
    print("Ready for training...")