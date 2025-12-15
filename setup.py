from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="image-classification-cnn",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Image Classification using CNN with Transfer Learning",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/image-classification-cnn",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.7",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.7",
    install_requires=requirements,
    keywords="machine learning, deep learning, cnn, image classification, transfer learning, tensorflow, keras",
    project_urls={
        "Bug Reports": "https://github.com/yourusername/image-classification-cnn/issues",
        "Source": "https://github.com/yourusername/image-classification-cnn",
        "Documentation": "https://github.com/yourusername/image-classification-cnn#readme",
    },
)