import sys
import torch
import torchvision
import transformers
import numpy
import sklearn
import PIL


print("=" * 60)
print("DAViT BASELINE REPRODUCTION")
print("ENVIRONMENT VERIFICATION")
print("=" * 60)

print("Python       :", sys.version)
print("PyTorch      :", torch.__version__)
print("Torchvision  :", torchvision.__version__)
print("Transformers :", transformers.__version__)
print("NumPy        :", numpy.__version__)
print("Scikit-learn :", sklearn.__version__)
print("Pillow       :", PIL.__version__)

print("=" * 60)
print("Environment verification completed successfully.")
print("=" * 60)