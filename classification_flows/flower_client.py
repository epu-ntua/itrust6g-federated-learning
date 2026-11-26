# flower_client.py

from training import training
from loss_weights import loss_fct_weights
from testing import evaluate as evaluate_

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
        train_losses, train_f1s, val_losses, val_f1s, _ = training(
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
        loss, acc, f1, _ = evaluate_(self.valloader, self.model)

        num_examples = len(self.valloader.dataset)
        print(f"[Client {self.client_csv} Evaluation] Loss: {loss:.4f}, Acc: {acc:.4f}, F1: {f1:.4f}, Samples: {num_examples}")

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
              input_size,
              num_classes,
              model_type,
              batch_size,
              lr,
              epochs):

    print(f'--- CLIENT {client_csv} ---')

    client_data = os.path.join(client_data_directory, client_csv)
    df = pd.read_csv(client_data)
    if 'StartTime' in df.columns:
        df = df.drop(columns=['StartTime'])
    X = df.drop(columns=[labels_col_name])
    X = X.apply(pd.to_numeric, errors='coerce')
    y = df[labels_col_name]
    num_classes = len(np.unique(y))

    if model_type == 'lstm':

        seq_len = 10 # this can be set as a hyperparameter as well
        print(f'For the LSTM model the sequence length hyperparameter value is set to {seq_len}')

        from dataloaders import sequence_dataloader_by_class

        # Time-based split per class to preserve temporal order
        train_dfs_X, train_dfs_y = [], []
        val_dfs_X, val_dfs_y = [], []

        for label in sorted(y.unique()):
            mask = y == label
            X_c, y_c = X[mask], y[mask]
            split_idx = int(len(X_c) * 0.8)
            train_dfs_X.append(X_c.iloc[:split_idx])
            train_dfs_y.append(y_c.iloc[:split_idx])
            val_dfs_X.append(X_c.iloc[split_idx:])
            val_dfs_y.append(y_c.iloc[split_idx:])

        X_train = pd.concat(train_dfs_X)
        y_train = pd.concat(train_dfs_y)
        X_val = pd.concat(val_dfs_X)
        y_val = pd.concat(val_dfs_y)

        weights = loss_fct_weights(y_train, num_classes)
        trainloader = sequence_dataloader_by_class(X_train, y_train, batch_size, seq_len, shuffle=False)
        valloader = sequence_dataloader_by_class(X_val, y_val, batch_size, seq_len, shuffle=False)

        from model_lstm import load_model
        model = load_model(input_size, num_classes)

    elif model_type == 'dnn':

        from dataloaders import dataloader

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        weights = loss_fct_weights(y_train, num_classes)
        trainloader = dataloader(X_train, y_train, batch_size, shuffle=True)
        valloader = dataloader(X_val, y_val, batch_size, shuffle=False)

        from model_dnn import load_model
        model = load_model(input_size, num_classes)


    client = FlowerClient(
        client_csv,
        model,
        trainloader,
        valloader,
        weights,
        run_directory,
        lr,
        epochs,
    )

    fl.client.start_client(
        server_address="localhost:8080",
        client=client.to_client(),
    )

    # # DP related block: if DifferentialPrivacyClientSideFixedClipping is used in flower_server.py
    # app = fl.client.ClientApp(client_fn=lambda context: client.to_client(),
    #                           mods=[fl.client.mod.fixedclipping_mod])
    #
    # fl.client.start_client(
    #     server_address="localhost:8080",
    #     client=app,
    # )
