import torch
import torch_directml
import torch.nn as nn
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from unet import UNet

device = torch_directml.device()

model = UNet(features=[16, 32, 64], padding=1).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.005)
loss_fn = nn.MSELoss()

X = torch.randn((1, 1, 128, 128)).to(device)
y = X.clone()

print("forward...", flush=True)
pred = model(X)
print(f"pred OK: {pred.shape}", flush=True)

print("loss...", flush=True)
loss = loss_fn(pred, y)
print(f"loss OK: {loss.item()}", flush=True)

print("backward...", flush=True)
loss.backward()
print("backward OK", flush=True)

print("optimizer step...", flush=True)
optimizer.step()
print("optimizer step OK", flush=True)

print("ALL GOOD", flush=True)
