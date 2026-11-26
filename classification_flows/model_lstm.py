import torch
import torch.nn as nn

class LSTMNN(nn.Module):

    def __init__(self, input_size, hidden_size, num_classes, num_layers=1):
        super(LSTMNN, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True
        )

        self.dropout = nn.Dropout(p=0.2)
        self.output = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        # x arrives as: (batch_size, input_size)

        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :] # last timestep
        last_out = self.dropout(last_out)
        logits = self.output(last_out)
        return logits


def load_model(input_size, num_classes, hidden_size=32, num_layers=1):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return LSTMNN(input_size, hidden_size, num_classes, num_layers).to(device)
