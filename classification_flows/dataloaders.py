import torch
from torch.utils.data import TensorDataset, DataLoader

def dataloader(X, y, batch_size, shuffle):

    X = torch.tensor(X.values, dtype=torch.float32)
    y = torch.tensor(y.values, dtype=torch.long)  # Assuming labels are integers

    tensor_dataset = TensorDataset(X, y)

    return DataLoader(tensor_dataset, batch_size=batch_size, shuffle=shuffle)


def sequence_dataloader_by_class(X, y, batch_size, seq_len, shuffle):
    """
    Build sliding windows within each class block (no cross-class windows).
    i.e., The LSTM learns how benign traffic evolves over time, how brute-force traffic evolves over time etc.
    """

    X_t = torch.tensor(X.values, dtype=torch.float32)
    y_t = torch.tensor(y.values, dtype=torch.long)

    X_seqs, y_seqs = [], []
    for label in torch.unique(y_t):
        mask = (y_t == label)
        X_class = X_t[mask]
        y_class = y_t[mask]
        for i in range(len(X_class) - seq_len + 1):
            X_seqs.append(X_class[i : i + seq_len])
            y_seqs.append(y_class[i + seq_len - 1])

    X_seqs = torch.stack(X_seqs)
    y_seqs = torch.stack(y_seqs)
    return DataLoader(TensorDataset(X_seqs, y_seqs), batch_size=batch_size, shuffle=shuffle)

