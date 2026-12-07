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

# TRAINING
# transform train_data tensor into 2 numpy arrays
# x is the inputs (images) and y the desired output (labels)
x_train = train_data.data.numpy()
y_train = train_data.targets.numpy()

# flatten images into (784,) array and normalize
x_train = x_train.reshape(60000, 784)
x_train = x_train.astype(np.float32) / 255

# set up random generation of weights for each layer
rng = np.random.default_rng()

w1 = rng.normal(loc=0, scale=np.sqrt(2/784), size=(784, 128)).astype(np.float32)
w2 = rng.normal(loc=0, scale=np.sqrt(2/128), size=(128, 64)).astype(np.float32)
w3 = rng.normal(loc=0, scale=np.sqrt(2/64), size=(64, 10)).astype(np.float32)

# initialization of biases
b1 = np.zeros((128,), dtype=np.float32)
b2 = np.zeros((64,), dtype=np.float32)
b3 = np.zeros((10,), dtype=np.float32)

# cross entropy loss function
def loss(probabilities, labels):
    losses = np.zeros(probabilities.shape[0])

    for row, out in enumerate(probabilities):
        losses[row] = -np.log(np.clip((out[labels[row]]), 1e-7, 1.0))

    return losses

# convert to one hot function
def convert_to_one_hot (y):
    one_hot = np.zeros((len(y), 10), dtype=np.float32)

    for i, target in enumerate(y):
        blank = np.zeros(10, dtype=np.float32)
        blank[target] = 1
        one_hot[i] = blank

    return one_hot

# softmax function
def softmax (x):
    softmaxxed = np.zeros(x.shape, dtype=np.float32)

    for row, out in enumerate(x):
        expsum = 0
        for logit in out:
            expsum += np.exp(logit - np.max(out))

        for item, logit in enumerate(out):
            softmaxxed[row][item] = np.exp(logit - np.max(out)) / expsum

    return softmaxxed

# relu function derivative
def relu_deriv(x):
        out = np.where(x > 0, 1, 0)
        return out 

# initialize batch size and number of epochs and learning rate
batch_size = 100
epochs = 10
learning_rate = .01
ave_epoch_losses = []

# training loop over number of epochs
for i in range(epochs):

    epoch_losses = []

    # shuffle data
    indicies = np.random.permutation(len(x_train))
    shuffled_x = x_train[indicies]
    shuffled_y = y_train[indicies]

    # split shuffled data into batches, then run forward pass, backpropagation, and gradient descent updates for each batch
    for b in range(0, len(x_train), batch_size):
        x_batch = shuffled_x[b:b+batch_size]
        y_batch = shuffled_y[b:b+batch_size]

        # forward pass 
        # z is the result of the weights * inputs + biases. and a is the z after a ReLU tranformation
        z1 = x_batch @ w1 + b1
        a1 = np.maximum(0, z1)

        z2 = a1 @ w2 + b2
        a2 = np.maximum(0, z2)

        # no ReLU on output layer b/c logits need to be preserved for softmax
        z3 = a2 @ w3 + b3

        # softmax outputs
        probablilties = softmax(z3)

        # calculate losses
        losses = loss(probablilties, y_batch)
        ave_loss = losses.mean()

        # convert the labels to one hot
        one_hot_labels = convert_to_one_hot(y_batch)

        # calculate loss gradients over z
        dz3 = (probablilties - one_hot_labels) / x_batch.shape[0]
        dz2 = (dz3 @ np.transpose(w3)) * relu_deriv(z2)
        dz1 = (dz2 @ np.transpose(w2)) * relu_deriv(z1)

        # calculate weight gradients
        dw3 = np.transpose(a2) @ dz3
        dw2 = np.transpose(a1) @ dz2
        dw1 = np.transpose(x_batch) @ dz1

        # calculate bias gradients
        db3 = np.sum(dz3, axis=0)
        db2 = np.sum(dz2, axis=0)
        db1 = np.sum(dz1, axis=0)

        # gradient decent
        w3 = w3 - learning_rate * dw3
        w2 = w2 - learning_rate * dw2
        w1 = w1 - learning_rate * dw1

        b3 = b3 - learning_rate * db3
        b2 = b2 - learning_rate * db2
        b1 = b1 - learning_rate * db1

        # after each batch, add ave loss a list of average losses for the epoch
        epoch_losses.append(ave_loss)

    # after each epoch, calculate average loss and add it to a list
    ave_epoch_losses.append(sum(epoch_losses)/len(epoch_losses))
    
# TESTING
# transform test_data tensor into 2 numpy arrays
# x is the inputs (images) and y the desired output (labels)
x_test = test_data.data.numpy()
y_test = test_data.targets.numpy()

# flatten images into (784,) array and normalize
x_test = x_test.reshape(10000, 784)
x_test = x_test.astype(np.float32) / 255

# initialize batch size and batches
test_batch_size = 100

x_batch = x_test
y_batch = y_test

# forward pass w trained weights and biases
z1 = x_batch @ w1 + b1
a1 = np.maximum(0, z1)

z2 = a1 @ w2 + b2
a2 = np.maximum(0, z2)

z3 = a2 @ w3 + b3

probablilties = softmax(z3)

choices = np.argmax(probablilties, axis=1)

# check how many are correct
num_correct = np.sum(choices == y_batch)

# calculate accuracy
accuracy = num_correct/len(x_batch)

# DISPLAY RESULTS
# 10 random images and their predictions
indicies = rng.choice(len(x_test), size = 10, replace=False)

fig, axes = plt.subplots(nrows=10, ncols=2, figsize = (12, 8))

for index, ax in enumerate(axes):
    i = indicies[index]

    ax[0].imshow(x_batch[i].reshape(28,28), cmap="gray")
    ax[0].axis("off")

    ax[1].bar(np.arange(10), probablilties[i])
    ax[1].set_xticks(np.arange(10))

fig.suptitle(f"Test Accuracy: {accuracy}")
plt.tight_layout()
plt.show()


