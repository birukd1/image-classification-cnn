"""
Data Preprocessing Module for Image Classification
Handles data loading, augmentation, and preprocessing
"""

import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

class DataPreprocessor:
    def __init__(self, data_dir, img_size=(224, 224), batch_size=32):
        """
        Initialize data preprocessor
        
        Args:
            data_dir (str): Path to data directory
            img_size (tuple): Target image size
            batch_size (int): Batch size for training
        """
        self.data_dir = data_dir
        self.img_size = img_size
        self.batch_size = batch_size
        
    def create_data_generators(self):
        """
        Create data generators with augmentation
        
        Returns:
            tuple: (train_generator, validation_generator)
        """
        # Data augmentation for training
        train_datagen = ImageDataGenerator(
            rescale=1./255,
            rotation_range=20,
            width_shift_range=0.2,
            height_shift_range=0.2,
            shear_range=0.2,
            zoom_range=0.2,
            horizontal_flip=True,
            fill_mode='nearest',
            validation_split=0.2
        )
        
        # Only rescaling for validation
        val_datagen = ImageDataGenerator(
            rescale=1./255,
            validation_split=0.2
        )
        
        # Create generators
        train_generator = train_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        validation_generator = val_datagen.flow_from_directory(
            self.data_dir,
            target_size=self.img_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        return train_generator, validation_generator
    
    def download_sample_data(self):
        """
        Download and prepare sample dataset (Cats vs Dogs)
        """
        # Download cats vs dogs dataset
        dataset_url = "https://download.microsoft.com/download/3/E/1/3E1C3F21-ECDB-4869-8368-6DEBA77B919F/kagglecatsanddogs_5340.zip"
        
        try:
            path_to_zip = tf.keras.utils.get_file(
                'cats_and_dogs.zip', 
                origin=dataset_url, 
                extract=True
            )
            
            PATH = os.path.join(os.path.dirname(path_to_zip), 'PetImages')
            
            # Create directories
            train_dir = os.path.join(self.data_dir, 'train')
            os.makedirs(train_dir, exist_ok=True)
            
            print("Dataset downloaded successfully!")
            print(f"Dataset location: {PATH}")
            
        except Exception as e:
            print(f"Error downloading dataset: {e}")
            print("Please manually download the Cats vs Dogs dataset")
    
    def visualize_augmentation(self, generator, num_images=5):
        """
        Visualize data augmentation effects
        
        Args:
            generator: Data generator
            num_images (int): Number of images to display
        """
        fig, axes = plt.subplots(1, num_images, figsize=(15, 3))
        
        batch = next(generator)
        images, labels = batch
        
        for i in range(min(num_images, len(images))):
            axes[i].imshow(images[i])
            axes[i].set_title(f'Class: {np.argmax(labels[i])}')
            axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def get_class_names(self, generator):
        """
        Get class names from generator
        
        Args:
            generator: Data generator
            
        Returns:
            list: Class names
        """
        return list(generator.class_indices.keys())

if __name__ == "__main__":
    # Example usage
    preprocessor = DataPreprocessor('data/train')
    
    # Download sample data
    preprocessor.download_sample_data()
    
    # Create generators
    train_gen, val_gen = preprocessor.create_data_generators()
    
    print(f"Training samples: {train_gen.samples}")
    print(f"Validation samples: {val_gen.samples}")
    print(f"Classes: {preprocessor.get_class_names(train_gen)}")