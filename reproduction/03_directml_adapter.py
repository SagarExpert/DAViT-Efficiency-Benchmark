import torch
import torch_directml


print("=" * 60)
print("DAViT BASELINE REPRODUCTION")
print("DIRECTML ADAPTER VERIFICATION")
print("=" * 60)

# List available DirectML adapters
adapters = torch_directml.device_name(
    0
)

print("Adapter 0:", adapters)

# Create DirectML device
device = torch_directml.device()

print("DirectML device:", device)

print("=" * 60)
print("Expected primary GPU: AMD Radeon RX 6800M")
print("=" * 60)