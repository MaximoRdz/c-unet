import sys
import os


from pathlib import Path

import matplotlib.pyplot as plt

import torch
import torch_directml


current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
sys.path.insert(0, os.path.join(project_root, 'src'))
from unet import UNet

if torch.cuda.is_available():
    device = "cuda"
elif torch_directml.is_available():
    device = torch_directml.device()
    dml = torch_directml.device()
else:
    device = "cpu"

print(f"Using device: {device}")

model = UNet().to(device)

def receptive_field_study(device, model, image_size=256, patch_size=10, num_examples=6):
    model.eval()

    # evenly spaced positions (corners + center-like coverage)
    step = image_size // (num_examples + 1)
    positions = [(i * step, i * step) for i in range(1, num_examples + 1)]

    fig, axes = plt.subplots(2, num_examples, figsize=(2 * num_examples, 6))

    for i, (r, c) in enumerate(positions):
        x = torch.zeros((1, 1, image_size, image_size))
        x[:, :, r:r+patch_size, c:c+patch_size] = 1
        x = x.to(device)
        with torch.no_grad():
            y = model(x)

        x_np = x.squeeze().cpu().numpy()
        y_np = y.squeeze().cpu().numpy()
        y_np = (y_np - y_np.min()) / (y_np.max() - y_np.min() + 1e-8)

        axes[0, i].imshow(x_np)
        axes[0, i].set_title(f"Input @ ({r},{c})")
        axes[0, i].axis("off")

        axes[1, i].imshow(y_np)
        axes[1, i].set_title("Output")
        axes[1, i].axis("off")

    plt.tight_layout()
    plt.show()

receptive_field_study(device, model, patch_size=50)
