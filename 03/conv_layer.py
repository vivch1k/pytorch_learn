import torch
import torch.nn as nn


test_images = torch.rand((32, 3, 64, 64))
test_image = test_images[0]
print(f"Image batch shape: {test_images.shape}")
print(f"Image shape: {test_image.shape}")

test_image.unsqueeze(dim=0).shape

conv_layer = nn.Conv2d(in_channels=3,
                       out_channels=10,
                       kernel_size=5,
                       stride=2,
                       padding=0)

print(f"shape output conv_layer{conv_layer(test_image.unsqueeze(dim=0)).shape}\n")
print(f"output conv_layer{conv_layer(test_image.unsqueeze(dim=0))}\n")
print(conv_layer.state_dict())
print(f"\nWeight shape{conv_layer.weight.shape}\n")
print(f"Bias shape{conv_layer.bias.shape}")