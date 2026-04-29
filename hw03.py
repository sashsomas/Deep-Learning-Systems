# Author: Sashwat Somas
# Netid: ss4194
# Aid: Course lecture slides/notes on convolutional neural networks and PyTorch, PyTorch documentation: https://pytorch.org/docs/stable/index.html, https://pytorch.org/docs/stable/generated/torch.load.html, https://pytorch.org/docs/stable/generated/torch.nn.Softmax.html, Pillow (PIL) Image documentation: https://pillow.readthedocs.io/

import sys
import numpy
import torch
from PIL import Image

def conv2d(x, weight, bias, stride):
    in_channels = x.shape[0]
    in_height = x.shape[1]
    in_width = x.shape[2]

    out_channels = weight.shape[0]
    kernel_h = weight.shape[2]
    kernel_w = weight.shape[3]

    out_height = (in_height - kernel_h) // stride + 1
    out_width = (in_width - kernel_w) // stride + 1

    out = torch.zeros((out_channels, out_height, out_width))

    for oc in range(out_channels):
        for i in range(out_height):
            for j in range(out_width):
                total = 0.0
                row_start = i * stride
                col_start = j * stride

                for ic in range(in_channels):
                    for kr in range(kernel_h):
                        for kc in range(kernel_w):
                            total += x[ic, row_start + kr, col_start + kc] * weight[oc, ic, kr, kc]

                total += bias[oc]
                out[oc, i, j] = total

    return out


def relu(x):
    return torch.maximum(x, torch.tensor(0.0))


def linear(x, weight, bias):
    return torch.matmul(weight, x) + bias


def main():
    X = torch.tensor(numpy.array(Image.open(sys.argv[1])) / 255).view(1, 28, 28).float()

    weight0 = torch.load("weight0.pt")
    weight1 = torch.load("weight1.pt")
    weight2 = torch.load("weight2.pt")
    weight3 = torch.load("weight3.pt")
    weight4 = torch.load("weight4.pt")

    bias0 = torch.load("bias0.pt")
    bias1 = torch.load("bias1.pt")
    bias2 = torch.load("bias2.pt")
    bias3 = torch.load("bias3.pt")
    bias4 = torch.load("bias4.pt")

    out = conv2d(X, weight0, bias0, 2)
    out = relu(out)

    out = conv2d(out, weight1, bias1, 2)
    out = relu(out)

    out = conv2d(out, weight2, bias2, 2)
    out = relu(out)

    out = out.view(-1)

    out = linear(out, weight3, bias3)
    out = linear(out, weight4, bias4)

    decision = torch.nn.Softmax(dim=0)
    y_hat = decision(out)

    prediction = torch.argmax(y_hat)
    confidence = y_hat[prediction]

    print(f"Prediction is {prediction.item()} with confidence {confidence.item():.6f}")


if __name__ == "__main__":
    main()