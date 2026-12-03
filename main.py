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

# transform training tensor into 2 numpy arrays
# x is the inputs (images) and y the o desired output (labels)
x_train = train_data.data.numpy()
y_train = train_data.targets.numpy()

# flatten images into (784,) array and normalize
x_train = x_train.reshape(60000, 784)
x_train = x_train.astype(np.float32) / 255

# set up random generation of weights for each layer
rng = np.random.default_rng(42)

w1 = rng.normal(loc=0, scale=np.sqrt(2/784), size=(784, 128))
w2 = rng.normal(loc=0, scale=np.sqrt(2/128), size=(128, 64))
w3 = rng.normal(loc=0, scale=np.sqrt(2/64), size=(64, 10))

# initialization of biases
b1 = np.zeros((128,))
b2 = np.zeros((64,))
b3 = np.zeros((10,))

# forward pass 
# z is the result of the weights * inputs + biases. and a is the z after a ReLU tranformation
z1 = x_train @ w1 + b1
a1 = np.maximum(0, z1)

z2 = a1 @ w2 + b2
a2 = np.maximum(0, z2)

# no ReLU on output layer b/c logits need to be preserved for softmax
z3 = a2 @ w3 + b3



