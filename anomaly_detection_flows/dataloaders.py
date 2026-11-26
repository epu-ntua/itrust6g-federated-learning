import torch
from torch.utils.data import TensorDataset, DataLoader


def dataloader(x, batch_size, shuffle):

    x = torch.tensor(x.values, dtype=torch.float32)

    tensor_dataset = TensorDataset(x)

    return DataLoader(tensor_dataset, batch_size=batch_size, shuffle=shuffle)
