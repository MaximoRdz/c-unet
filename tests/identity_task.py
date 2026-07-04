"""Train UNet in identity operation.

input -> UNet -> output => loss(input, output)

some comments on locality and the difficult task of flipping and image.
"""

import faulthandler

faulthandler.enable()


import os
import sys

from pathlib import Path

import torch
import torch_directml
import torch.nn as nn
import torch.nn.functional as f

import numpy as np

from torch.utils.data import DataLoader
from PIL import Image

import logging

logging.basicConfig(level=logging.WARNING)

import matplotlib.pyplot as plt

current_dir = os.path.abspath(os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(current_dir), "src"))

from unet import UNet

dml = None
if torch.cuda.is_available():
    device = "cuda"
elif torch_directml.is_available():
    device = torch_directml.device()
    dml = torch_directml.device()
else:
    device = "cpu"

device = "cpu"  # enfoced: direct ml fails with .backpropagation, you had one job.


def generate_dataset(image_size, batch_size=1, flipped=False):
    if flipped:
        # randn is too fine grained for my shallow cnn
        X = torch.randn((batch_size, 1, *image_size))
        # output dims -> n - k + 2*p + 1 -> hence odd kernel size allows to keep input dims
        X = f.max_pool2d(X, kernel_size=15, stride=1, padding=7)

        y = X.clone()
        y = torch.flip(y, [2])
    else:
        X = torch.randn((batch_size, 1, *image_size))
        y = X.clone()

    return X, y


def train_epoch(dataloader, model, loss_fn, optimizer, device):
    model.train()

    loss_sum = 0

    for X, y in dataloader:
        X = X.to(device)
        y = y.to(device)

        pred = model(X)
        loss = loss_fn(pred, y)

        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        loss_sum += loss.item()

    return loss_sum / len(dataloader)


def plot_vs(image, prediction):
    image = image.detach().cpu().numpy().squeeze()
    prediction = prediction.detach().cpu().numpy().squeeze()

    fig, (ax1, ax2) = plt.subplots(1, 2)
    ax1.imshow(image)
    ax1.set_title("input")
    ax2.imshow(prediction)
    ax2.set_title("output")

    plt.show()


def convert_to_2d(x):
    if x.ndim == 2:
        return x
    return x.mean(axis=0)


def prepare_img(x):
    x = x.detach().cpu().numpy().squeeze()
    return convert_to_2d(x)


def draw(ax, img, title):
    ax.imshow(img, cmap="viridis")
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_row(axs, tensors, titles):
    for ax, tensor, title in zip(axs, tensors, titles):
        draw(ax, prepare_img(tensor), title)


def plot_inner(model, image):
    model.eval()

    x = image.clone()
    skips = []

    down_steps = []

    for i, down in enumerate(model.downs):
        inp = x

        conv = down.conv(inp)
        skips.append(conv)

        pool = down.pool(conv)

        down_steps.append(
            [
                (inp, f"in\n{tuple(inp.shape)}"),
                (conv, f"conv\n{tuple(conv.shape)}"),
                (pool, f"pool\n{tuple(pool.shape)}"),
            ]
        )

        x = pool

    bottleneck_in = x
    bottleneck_out = model.bottleneck(x)

    bottleneck_steps = [
        (bottleneck_in, f"bottleneck in\n{tuple(bottleneck_in.shape)}"),
        (bottleneck_out, f"bottleneck out\n{tuple(bottleneck_out.shape)}"),
    ]

    x = bottleneck_out

    up_steps = []

    for i, (up, skip) in enumerate(zip(model.ups, reversed(skips))):
        inp = x

        upconv = up.upconv(inp)

        cat = torch.cat((skip, upconv), dim=1)

        conv = up.conv(cat)

        up_steps.append(
            [
                (inp, f"in\n{tuple(inp.shape)}"),
                (upconv, f"up\n{tuple(upconv.shape)}"),
                (skip, f"skip\n{tuple(skip.shape)}"),
                (cat, f"concat\n{tuple(cat.shape)}"),
                (conv, f"conv\n{tuple(conv.shape)}"),
            ]
        )

        x = conv

    cols = 5
    rows = len(down_steps) + 1 + len(up_steps)

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))

    if rows == 1:
        axes = axes[None, :]

    r = 0

    for i, step in enumerate(down_steps):
        tensors, titles = zip(*step)

        plot_row(axes[r, :3], tensors, titles)

        for j in range(3, cols):
            axes[r, j].axis("off")

        axes[r, 0].set_ylabel(f"down {i}", fontsize=12)

        r += 1

    tensors, titles = zip(*bottleneck_steps)

    plot_row(axes[r, :2], tensors, titles)

    for j in range(2, cols):
        axes[r, j].axis("off")

    axes[r, 0].set_ylabel("bottleneck", fontsize=12)

    r += 1

    for i, step in enumerate(up_steps):
        tensors, titles = zip(*step)

        plot_row(axes[r], tensors, titles)

        axes[r, 0].set_ylabel(f"up {i}", fontsize=12)

        r += 1

    plt.tight_layout()
    plt.show()


def train_model(dataloader, model, device, checkpoint_path, learning_rate=0.075, epochs=500, print_freq=10, h=128, w=128):
    

    # loss_fn = nn.BCEWithLogitsLoss()
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)

    for i in range(1, epochs + 1):
        loss_avg = train_epoch(dataloader, model, loss_fn, optimizer, device)

        if i == 1 or i % print_freq == 0:
            print(f"EPOCH: {i:5d} <loss> = {loss_avg:10.6f}")

    print(f"Saving model to {checkpoint_path}...")
    torch.save(model.state_dict(), checkpoint_path)


if __name__ == "__main__":
    h, w = 128, 128
    TASK_ID = 0


    if TASK_ID == 0:
        print(f"@@@@@@@@@ TRAINING IDENTITY TASK @@@@@@@@@@@")
        print("\t- training images generated randomly (randn) such that X == y => f(X) = y => f = 1")

        print(f"Using device: {device}")
        model = UNet(
            features=[16, 32, 64],
            padding=1,  # no cropping, same input and output dimensions
        ).to(device)

        TRAIN = False
        suffix = ""
        overfitted = True
        checkpoint_path = f"checkpoint_{'overfitted' if overfitted else 'batched'}{'' if not suffix else '_' + suffix}.pth"
        batch_size = 5
        if overfitted:
            # batched stragey: ecpochs with batch different images
            dataloader = [generate_dataset((h, w), batch_size)]
        else:
            # overfitting strategy effectively: batch * epochs
            dataloader = [generate_dataset((h, w), 1)] * batch_size
        if TRAIN:
            train_model(dataloader, model, device, checkpoint_path)
        else:

            print(f"Loading model from {checkpoint_path}...")
            model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
            model.eval()

        dml = dml if dml else device
        print(f"we could use {dml} for prediction at least")
        model.to(dml)
        image = torch.zeros(1, 1, h, w)
        image[..., 10:20, 40:50] = 1.0
        image[..., 50:70, 10:20] = 1.0
        image = image.to(dml)

        prediction = model(image)  # raw logits by def
        prediction = torch.sigmoid(prediction)


        sample_path = Path("assets/cangas-de-onis.jpg")
        sample_image = Image.open(sample_path).convert("L")
        sample_image = sample_image.resize((w, h), Image.Resampling.LANCZOS)
        sample_image = torch.tensor(np.array(sample_image).astype(np.float32)).to(dml)
        sample_image = sample_image.unsqueeze(dim=0).unsqueeze(dim=0)
        print(sample_image.shape)

        plot_vs(image, prediction)
        plot_inner(model, sample_image)
        plot_vs(sample_image, model(sample_image))

    if TASK_ID == 1:
          # Side quest: Could the net learn to predict the y-flipped version of the input?
          #   - short answer: NO!
          #   - not like this at least
              #   - encoder -- decoder architectures assume spatially aligned input ouput i mean is the whole point
              #   - receptive field of view of the output pixels enforces locality, the network cannot directly generalize
              #   local knowledge to global
              #   - that's actually why data augmentation techniques like rotations, flips, affine transforms work so well
              #   because from the POV of the CNN is basically a whole new image

        print(f"@@@@@@@@@ TRAINING FLIPPED TASK @@@@@@@@@@@")
        print("\t- training images generated randomly (randn) such that X == y[::-1, :] => f(X) = X[::-1, :]")

        print(f"Using device: {device}")
        model = UNet(
            features=[16, 32, 64],
            padding=1,  # no cropping, same input and output dimensions
        ).to(device)

        TRAIN = False
        suffix = "flipped"
        overfitted = True
        checkpoint_path = f"checkpoint_{'overfitted' if overfitted else 'batched'}{'' if not suffix else '_' + suffix}.pth"
        batch_size = 5
        learning_rate = 0.015
        if not overfitted:
            # batched stragey: ecpochs with batch different images
            dataloader = [generate_dataset((h, w), batch_size, flipped=True)]
        else:
            # overfitting strategy effectively: batch * epochs
            dataloader = [generate_dataset((h, w), 1, flipped=True)] * batch_size

        # X, y = dataloader[0]
        # plot_vs(X, y)
        # sys.exit(1)
        if TRAIN:
            train_model(dataloader, model, device, checkpoint_path, learning_rate=learning_rate)
        else:
            checkpoint_path = "checkpoint_overfitted_.pth"
            print(f"Loading model from {checkpoint_path}...")
            model.load_state_dict(torch.load(checkpoint_path, weights_only=True))
            model.eval()

        dml = dml if dml else device
        print(f"we could use {dml} for prediction at least")
        model.to(dml)
        image = torch.zeros(1, 1, h, w)
        image[..., 10:20, 40:50] = 1.0
        image[..., 50:70, 10:20] = 1.0
        image = image.to(dml)

        prediction = model(image)  # raw logits by def
        prediction = torch.sigmoid(prediction)

        plot_vs(image, prediction)




