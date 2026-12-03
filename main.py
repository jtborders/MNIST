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

# softmax function
def softmax (x):
    softmaxxed = np.zeros(x.shape)

    for row, out in enumerate(x):
        expsum = 0
        for logit in out:
            expsum += np.exp(logit - np.max(out))

        for item, logit in enumerate(out):
            softmaxxed[row][item] = np.exp(logit - np.max(out)) / expsum

    return softmaxxed

# softmax outputs
probablilties = softmax(z3)

# calculate loss
def loss(x, y):
    losses = np.zeros(x.shape[0])

    for row, out in enumerate(x):
        losses[row] = -np.log(out[y[row]])

    return losses

losses = loss(probablilties, y_train)
ave_loss = losses.mean()

# convert the labels to one hot
def convert_to_one_hot (y):
    one_hot = np.zeros((len(y), 10))

    for i, target in enumerate(y):
        blank = np.zeros(10)
        blank[target] = 1
        one_hot[i] = blank

    return one_hot

one_hot_labels = convert_to_one_hot(y_train)

# calculate loss gradients over z
def relu_deriv(x):
    out = np.where(x > 0, 1, 0)
    return out 

dz3 = (probablilties - one_hot_labels) / x_train.shape[0]
dz2 = (dz3 @ np.transpose(w3)) * relu_deriv(z2)
dz1 = (dz2 @ np.transpose(w2)) * relu_deriv(z1)

# calculate weight gradients
dw3 = np.transpose(a2) @ dz3
dw2 = np.transpose(a1) @ dz2
dw1 = np.transpose(x_train) @ dz1

# calculate bias gradients
db3 = np.sum(dz3, axis=0)
db2 = np.sum(dz2, axis=0)
db1 = np.sum(dz1, axis=0)

# gradient decent
learning_rate = .01

w3 = w3 - learning_rate * dw3
w2 = w2 - learning_rate * dw2
w1 = w1 - learning_rate * dw1

b3 = b3 - learning_rate * db3
b2 = b2 - learning_rate * db2
b1 = b1 - learning_rate * db1