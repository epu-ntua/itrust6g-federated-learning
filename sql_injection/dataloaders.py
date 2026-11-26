import torch
from torch.utils.data import Dataset, DataLoader
from transformers import MobileBertTokenizer


class SQLDataset(Dataset):
    def __init__(self, df, tokenizer, max_length=96):

        # Extract columns explicitly
        texts = df.iloc[:, 0].astype(str).tolist()
        labels = df.iloc[:, 1].astype(int).tolist()

        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt"
        )

        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def dataloader_from_df(
    df,
    batch_size,
    shuffle=True
    ):

    tokenizer = MobileBertTokenizer.from_pretrained(
        "google/mobilebert-uncased"
    )

    dataset = SQLDataset(df, tokenizer)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
