from dataloaders import dataloader
from training import training
from testing import evaluate as evaluate_

import os
import pickle
import pandas as pd
import numpy as np
import flwr as fl
from collections import OrderedDict
import torch


def set_parameters(net, parameters: list[np.ndarray]):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.Tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)
    return net


def get_parameters(net) -> list[np.ndarray]:
    return [val.cpu().numpy() for _, val in net.state_dict().items()]


class FlowerClient(fl.client.NumPyClient):

    def __init__(self,
                 client_id,
                 model,
                 train_dataloader,
                 val_dataloader,
                 save_path,
                 lr,
                 epochs):

        self.client_id        = client_id
        self.model            = model
        self.train_dataloader = train_dataloader
        self.val_dataloader   = val_dataloader
        self.save_path        = save_path
        self.lr               = lr
        self.epochs           = epochs
        self.performance_file = os.path.join(save_path, f'client_{client_id}_performance.pkl')

    def get_parameters(self, config):
        return get_parameters(self.model)

    def fit(self, parameters, config):
        set_parameters(self.model, parameters)
        print(f'[Client {self.client_id}] New training round')

        train_loss_history, val_loss_history, _ = training(
            self.train_dataloader,
            self.model,
            self.lr,
            self.epochs,
            self.val_dataloader
        )

        self.save_performance(train_loss_history, val_loss_history)

        return get_parameters(self.model), len(self.train_dataloader.dataset), {}

    def evaluate(self, parameters, config):
        set_parameters(self.model, parameters)

        losses       = evaluate_(self.val_dataloader, self.model)
        loss         = np.average(losses)
        num_examples = len(self.val_dataloader.dataset)

        print(f'[Client {self.client_id} Evaluation] Loss: {loss:.4f}, Samples: {num_examples}')

        return float(loss), num_examples, {}

    def save_performance(self, train_losses, val_losses):
        if os.path.exists(self.performance_file):
            with open(self.performance_file, 'rb') as f:
                data = pickle.load(f)
        else:
            data = {'train_losses': [], 'val_losses': []}

        data['train_losses'].append(train_losses[-1])
        data['val_losses'].append(val_losses[-1])

        with open(self.performance_file, 'wb') as f:
            pickle.dump(data, f)


def get_model(run_directory,
              client_train_csv,
              client_val_csv,
              client_id,
              input_size,
              latent_dim,
              batch_size,
              lr,
              epochs):
    """
    Instantiate the VAE, build dataloaders from the preprocessed client CSVs,
    and start the Flower client process.

    Args:
        run_directory    : directory where per-client performance .pkl files are saved
        client_train_csv : full path to this client's training CSV (features only)
        client_val_csv   : full path to this client's validation CSV (features only)
        client_id        : integer identifier used in logs and file names
        input_size       : VAE input dimension (read from feature_schema.json)
        latent_dim       : VAE latent space dimension
        batch_size       : DataLoader batch size
        lr               : SGD learning rate
        epochs           : number of local epochs per FL round
    """

    print(f'--- CLIENT {client_id} ---')

    # Model is created here (inside the subprocess), not passed from the
    # orchestrator — consistent with the classification component design.
    from model_vae import load_model
    model = load_model(input_size, latent_dim)

    # Client CSVs contain preprocessed features only — no label column to drop.
    # The train/val split was already performed by preprocess.py.
    x_train = pd.read_csv(client_train_csv)
    x_val   = pd.read_csv(client_val_csv)

    train_dataloader = dataloader(x_train, batch_size, shuffle=True)
    val_dataloader   = dataloader(x_val,   batch_size, shuffle=False)

    fl.client.start_client(
        server_address="localhost:8080",
        client=FlowerClient(
            client_id,
            model,
            train_dataloader,
            val_dataloader,
            run_directory,
            lr,
            epochs
        ).to_client()
    )