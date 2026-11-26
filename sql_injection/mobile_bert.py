'''
pre-trained model: https://huggingface.co/cssupport/mobilebert-sql-injection-detect
binary: 0 for benign queries, 1 for adversarial ones
dataset it was trained on: https://www.kaggle.com/datasets/sajid576/sql-injection-dataset?resource=download
'''

import torch
from transformers import MobileBertForSequenceClassification


def load_model():

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    model = MobileBertForSequenceClassification.from_pretrained('cssupport/mobilebert-sql-injection-detect')

    # Freeze everything first
    for name, param in model.named_parameters():
        param.requires_grad = False

    # Unfreeze last n encoder layers
    n=1
    for layer in model.mobilebert.encoder.layer[-n:]:
        for param in layer.parameters():
            param.requires_grad = True

    # Unfreeze classifier head
    for param in model.classifier.parameters():
        param.requires_grad = True

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'No. of trainable params {num_params}')

    return model.to(device)

load_model()