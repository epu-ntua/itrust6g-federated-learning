# to be used for flow data

import torch
import torch.nn as nn

class DenseNN(nn.Module):

    def __init__(self, input_size, num_classes):
        super(DenseNN, self).__init__()

        self.input_size = input_size
        self.num_classes = num_classes

        self.fc1 = nn.Linear(in_features=self.input_size, out_features=32)
        self.output = nn.Linear(32, self.num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        logits = self.output(x)
        return logits


# class DenseNN(nn.Module):
#
#     def __init__(self, input_size, num_classes):
#         super(DenseNN, self).__init__()
#
#         self.input_size  = input_size
#         self.num_classes = num_classes
#
#         self.fc1    = nn.Linear(input_size, 128)
#         self.fc2    = nn.Linear(128, 64)
#         self.fc3    = nn.Linear(64, 32)
#         self.output = nn.Linear(32, num_classes)
#
#         self.relu    = nn.ReLU()
#         self.dropout = nn.Dropout(p=0.2)
#
#     def forward(self, x):
#         x = self.dropout(self.relu(self.fc1(x)))
#         x = self.dropout(self.relu(self.fc2(x)))
#         x = self.dropout(self.relu(self.fc3(x)))
#         logits = self.output(x)
#         return logits



def load_model(input_size, num_classes):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return DenseNN(input_size, num_classes).to(device)
