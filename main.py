import numpy as np
import matplotlib.pyplot as plt
import torch
import torchvision
import random

from torchvision import transforms
from torchvision.datasets import MNIST


# load data
train_data = MNIST(root = "./data", train = True, download= True, transform=transforms.ToTensor())
test_data = MNIST(root = "./data", train = False, download= True, transform=transforms.ToTensor())

# format plot
fig, axes = plt.subplots(2, 5, figsize=(8,8))

# create list of random ints
indicies = []
for i in range(10):
    indicies.append(random.randint(0, len(train_data)))

for i, ax in enumerate(axes.flat):

    # random item in train_data
    image, label = train_data[indicies[i]]

    # info about item
    item_info = {"label": label, "maxval": image.max().item(), "meanval": image.mean().item()}

    # add subplots to plot
    ax.imshow(image.squeeze(), cmap="gray")
    ax.set_title(item_info["label"])

plt.tight_layout()
plt.show()

