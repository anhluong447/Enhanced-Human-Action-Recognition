from setuptools import setup, find_packages

setup(
    name="harlem",
    version="0.1.0",
    description="Enhanced Human Action Recognition using Landmark Extraction and Mamba-based Model",
    author="Google Deepmind Antigravity Team",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "opencv-python>=4.7.0",
        "mediapipe>=0.10.0",
        "numpy>=1.20.0",
        "pandas>=1.3.0",
        "tqdm>=4.65.0",
        "wandb>=0.15.0",
        "pyyaml>=6.0",
        "scipy>=1.10.0",
        "pillow>=9.5.0",
    ],
    python_requires=">=3.8",
)
