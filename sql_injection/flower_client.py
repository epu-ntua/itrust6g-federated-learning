# flower_client.py

from dataloaders import dataloader_from_df
from training import training_mobilebert
from loss_weights import loss_fct_weights
from testing import evaluate_mobilebert

import os
import argparse
import pandas as pd
import flwr as fl
from collections import OrderedDict
import torch
import numpy as np
import pickle
from sklearn.model_selection import train_test_split


def set_parameters(net, parameters: list[np.ndarray]):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)
    return net

def get_parameters(net) -> list[np.ndarray]:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


class FlowerClient(fl.client.NumPyClient):

    def __init__(self, client_csv, model, trainloader, valloader, weights, save_path, lr, epochs):

        self.client_csv = client_csv
        self.model = model
        self.trainloader = trainloader
        self.valloader = valloader
        self.weights = weights
        self.save_path = save_path
        self.lr = lr
        self.epochs = epochs
        self.performance_file = os.path.join(save_path, f'{client_csv}_performance.pkl')

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        print(f'[Client {self.client_csv}] New training round')

        # Call training function (with validation)
        train_losses, train_f1s, val_losses, val_f1s, _ = training_mobilebert(
            self.trainloader,
            self.model,
            self.lr,
            self.epochs,
            self.weights,
            self.valloader
        )

        # Save train/val performance per round
        self.save_performance(train_losses, train_f1s, val_losses, val_f1s)

        return get_parameters(self.model), len(self.trainloader.dataset), {}

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)

        # evaluation of federated model on local validation set (i.e. AFTER aggregation, see set_parameters above as well)
        loss, f1, _ = evaluate_mobilebert(self.valloader, self.model)

        num_examples = len(self.valloader.dataset)
        print(f"[Client {self.client_csv} Evaluation] Loss: {loss:.4f}, F1: {f1:.4f}, Samples: {num_examples}")

        return float(loss), num_examples, {"test_f1": float(f1)}

    def save_performance(self, train_losses, train_f1s, val_losses, val_f1s):
        # Save per-round epoch-level training/validation losses and F1s
        if os.path.exists(self.performance_file):
            with open(self.performance_file, 'rb') as f:
                data = pickle.load(f)
        else:
            data = {
                'train_losses': [],
                'train_f1s': [],
                'val_losses': [],
                'val_f1s': []
            }

        data['train_losses'].append(train_losses[-1])
        data['train_f1s'].append(train_f1s[-1])
        data['val_losses'].append(val_losses[-1])
        data['val_f1s'].append(val_f1s[-1])

        with open(self.performance_file, 'wb') as f:
            pickle.dump(data, f)


def get_model(run_directory,
              client_data_directory,
              client_csv,
              labels_col_name,
              model,
              batch_size,
              lr,
              epochs):

    print(f'--- CLIENT {client_csv} ---')

    client_data = os.path.join(client_data_directory, client_csv)
    df = pd.read_csv(client_data)

    # Train/val split
    df_train, df_val = train_test_split(
        df,
        test_size=0.2,
        random_state=42,
        stratify=df[labels_col_name]
    )

    weights = loss_fct_weights(
        df_train[labels_col_name],
        num_classes=2
    )

    train_loader = dataloader_from_df(
        df_train,
        batch_size=batch_size,
        shuffle=True
    )

    val_loader = dataloader_from_df(
        df_val,
        batch_size=batch_size,
        shuffle=False
    )

    fl.client.start_client(
        server_address="localhost:8080",
        client=FlowerClient(client_csv, model, train_loader, val_loader, weights, run_directory, lr, epochs).to_client()
    )

