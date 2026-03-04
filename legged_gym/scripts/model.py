"""
* College   : Beijing Institute of Technology
"""

# import required packages
import numpy as np
import matplotlib.pyplot as plt
import torch


class PolicyNet(torch.nn.Module):
    """
    PolicyNet: 4-hidden layer MLP
    input shape: [b,100,16]
    flatten layer [b,100,16] -> [b,100*16]
    1st hidden layer: [b,1600] -> [b, 640]
    2nd hidden layer: [b,640] -> [b, 160]
    3rd hidden layer: [b,160] -> [b, 16]
    output layer: [b,16] -> [b,8]
    """

    def __init__(self, input, hidden1=128, hidden2=64, hidden3=32):
        super(PolicyNet, self).__init__()
        self.hidden1 = torch.nn.Linear(in_features=input , out_features=hidden1)
        # 2nd hidden layer: 50 relu units, [b,200] -> [b,50]
        self.hidden2 = torch.nn.Linear(hidden1, hidden2)
        # 3rd hidden layer: 50 relu units, [b,50] -> [b,16]
        self.hidden3 = torch.nn.Linear(hidden2, hidden3)
        # output layer: 1 relu units, [b,16] -> [b,1]
        self.output = torch.nn.Linear(hidden3, 12)
        # combine all layers into sequential model with ReLu, and dropout as p=0.5
        self.model = torch.nn.Sequential(
            self.hidden1,
            torch.nn.ReLU(),
            self.hidden2,
            torch.nn.ReLU(),
            self.hidden3,
            torch.nn.ReLU(),
            self.output,
        )

    # forward pass
    def forward(self, x):
        return self.model(x)