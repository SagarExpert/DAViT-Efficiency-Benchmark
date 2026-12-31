import torch
import torch_directml


print("=" * 60)
print("DAViT BASELINE REPRODUCTION")
print("DIRECTML GPU VERIFICATION")
print("=" * 60)

# Create DirectML device
device = torch_directml.device()

print("DirectML device :", device)

# Create a tensor directly on the DirectML device
test_tensor = torch.tensor(
    [1.0, 2.0, 3.0],
    device=device
)

print("Device tensor   :", test_tensor)

# Verify the DirectML backend
print("DirectML test   : SUCCESS")

print("=" * 60)
print("Expected GPU    : AMD Radeon RX 6800M")
print("=" * 60)