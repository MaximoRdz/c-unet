"""
Notes on CONV NN fundamentals.
Overfitting a really simple model and playing around.
"""

import os
import sys

from pathlib import Path

import torch
import torch_directml

import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt
import logging

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

if torch.cuda.is_available():
    device = "cuda"
elif torch_directml.is_available():
    device = torch_directml.device()
    dml = torch_directml.device()
else:
    device = "cpu"

print(f"Using device: {device}")
device = "cpu"  # forcing device to cpu as slow convtransposed2 not supported by dml
                # if using upsampling + conv2 remove this.
device = torch.device(device)


class SimpleConvNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 20, 2)  # in-channels, out-channels, kernel-size
        # torch.nn.init.zeros_(self.conv1.weight)
        # self.conv2 = nn.Conv2d(20, 20, 2)
        self.trans_conv = nn.ConvTranspose2d(20, 1, 2)
        # torch.nn.init.zeros_(self.trans_conv.weight)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        # x = F.relu(self.conv2(x))
        x = self.trans_conv(x)

        return x


model = SimpleConvNet().to(device)
print("Created SimpleConvNet model:")
print(model)


x = torch.rand((1, 1, 20, 20)).to(device)
print(f"input: {x.shape} (device {x.device})")

o = model.forward(x)
print(f"output: {o.shape} (device {o.device})")


def plot_input_output(tensor1, tensor2, output_path=None):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 8))
    ax1.imshow(tensor1.cpu().detach().numpy()[0, 0])
    ax2.imshow(tensor2.cpu().detach().numpy()[0, 0])
    ax2.set_title(f"min: {tensor2.min():.4f} max: {tensor2.max():.4f}")
    if output_path:
        fig.savefig(output_path)
        plt.close()
        return
    plt.show()


"""
Training NN requires (most often than not) Backpropagation algorithm. Modle weights
are adjusted based on the gradient of the lost function wrt the given parameter.

Gradient computation depends on Pytorch's differentation engine: AutoGRAD
"""
image = torch.zeros((1, 1, 20, 20), requires_grad=False)
image[0, 0, 5:10, 5:10] = 1

mask = torch.zeros((1, 1, 20, 20), requires_grad=False)
mask[0, 0, 5:10, 5:10] = 1

dataloader = [(image, mask)] * 30

LEARNING_RATE = 5  # 1e-3
EPOCHS = 500  # 500
BATCH_SIZE = 64

loss_fn = nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE)


def train_epoch(dataloader, model, loss_fn, optimizer, device):
    model.train()
    loss_sum = 0
    param_gradients = {k: 0.0 for k, v in model.named_parameters()}

    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)
        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        for name, param in model.named_parameters():
            param_gradients[name] += param.grad.norm().item()

        optimizer.step()
        optimizer.zero_grad()

        loss_sum += loss.item()

    param_gradients = {k: v / len(dataloader) for k, v in param_gradients.items()}

    return loss_sum / len(dataloader), param_gradients


TRAIN_MODEL = sys.argv[1] == "1"

checkpoint_path = Path("weights.pth")

if TRAIN_MODEL:
    print("Starting Training...")
    for i in range(1, EPOCHS + 1):
        loss_avg, params_grad = train_epoch(
            dataloader, model, loss_fn, optimizer, device
        )
        if i == 1 or i % 10 == 0:
            print(f"EPOCH: {i:4d}  <loss> = {loss_avg:.6f}")
            print(f"\t{params_grad}")

    print("Finished Training...")

    torch.save(model.state_dict(), checkpoint_path)
    size_bytes = os.path.getsize(checkpoint_path)
    print(
        f"Saved model weights in {checkpoint_path} [{size_bytes / (1024 * 1024):.3f} MB]"
    )
else:
    assert checkpoint_path.exists()
    size_bytes = os.path.getsize(checkpoint_path)
    print(
        f"Found model weights in {checkpoint_path} [{size_bytes / (1024 * 1024):.3f} MB]"
    )

    model.load_state_dict(torch.load(checkpoint_path, weights_only=True))

model.eval()
prediction = torch.sigmoid(model(image))  # F.sigmoid(model(image)) > 0.5
plot_input_output(image, prediction)


# has the NN learned more general knowledge? It was overfitted to a single square
image_new = torch.zeros((1, 1, 20, 20), requires_grad=False)
image_new[0, 0, 0:5, 0:10] = 1
prediction_new = torch.sigmoid(model(image_new))  # F.sigmoid(model(image)) > 0.5
plot_input_output(image_new, prediction_new)



class __UNet(nn.Module):
    """DEPECRATED: 
    This NN is clearly badly programmed, main two reasons are: (1) layers are not 
    initialized in __init__, then the weights are generated on the fly each time
    one of the layer factory method gets called, learning is not even possible if 
    you reset the weights all the time... (2) the abuse of the forward method weight.
    Forward will be run an enourmous amount of times hence the faster this method is
    the best, for example, bad place to put logs...

    None the less, this was a great learning experience.
    """
    def __init__(self, features=[64, 128, 256, 512], output_classes_num=1):
        super().__init__()
        self.features = features 
        self.output_classes_num = output_classes_num

    def _conv(self, in_channels, out_channels):
        return nn.Conv2d(in_channels, out_channels, 3)

    def _double_conv(self, x, in_channels, out_channels):
        x = self._conv(in_channels, out_channels)(x)
        x = F.relu(x)
        x = self._conv(out_channels, out_channels)(x)
        x = F.relu(x)

        return x
    
    def _max_pool(self):
        return nn.MaxPool2d(kernel_size=2, stride=2)

    def _up_conv(self, in_channels, out_channels):
        return nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)

    def _out_conv(self, in_channels):
        return nn.Conv2d(in_channels, self.output_classes_num, 1)

    def forward(self, x):
        # contracting path:
        logger.debug(f"UNet forward input shape x: {x.shape}")
        intermediate_contracting_outputs = []
        logger.debug("Contracting path")
        for i, feature in enumerate(self.features):
            logger.debug(f"i: {i} feature: {feature}")

            feature_prev = self.features[i-1] if i > 0 else 1
            logger.debug(f"computed feature_prev: {feature_prev}")

            x = self._double_conv(x, feature_prev, feature)
            logger.debug(f"Double conv block output shape: {x.shape}")
            intermediate_contracting_outputs.append(x.clone())
            x = self._max_pool()(x)
            logger.debug(f"max pool output shape: {x.shape}")


        # bottleneck
        logger.debug("Bottleneck path")
        x = self._double_conv(x, self.features[-1], 2 * self.features[-1])
        logger.debug(f"Double conv block output x: {x.shape}")

        x = self._up_conv(2 * self.features[-1], self.features[-1])(x)
        logger.debug(f"Up conv block output x: {x.shape}")


        # expanding path
        logger.debug("Expanding path")
        for i, feature in enumerate(reversed(self.features)):
            logger.debug(f"i: {i} feature: {feature}")
            *_, rows_cur, cols_cur = x.shape 
            logger.debug(f"spatial dims current: {rows_cur}x{cols_cur}")

            x_contracting = intermediate_contracting_outputs[len(self.features)-1 - i]
            *_, rows_prev, cols_prev = x_contracting.shape
            logger.debug(f"spatial dims contracting path equivalent: {rows_prev}x{cols_prev}")

            x_contracting_cropped = x_contracting[
                    ...,
                    rows_prev // 2 - rows_cur // 2: rows_prev // 2 + rows_cur // 2,
                    cols_prev // 2 - cols_cur // 2: cols_prev // 2 + cols_cur // 2,
                ]
            logger.debug(f"final skipped connection cropped shape: {x_contracting_cropped.shape}")

            x = torch.concatenate((x_contracting_cropped, x), dim=1)
            logger.debug(f"concatenated input: {x.shape}")

            feature_prev = feature * 2
            x = self._double_conv(x, feature_prev, feature)
            logger.debug(f"Double conv block output shape: {x.shape}")

            if len(self.features) - 1 == i : continue
            
            x = self._up_conv(feature, feature // 2)(x)
            logger.debug(f"Up conv block output x: {x.shape}")

        x = self._out_conv(self.features[0])(x)
        logger.debug(f"output shape out: {x.shape}")

        return x


