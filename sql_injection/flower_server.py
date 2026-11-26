# flower_server.py

import flwr as fl
import os
import argparse
import pickle
import torch
import pandas as pd
from collections import OrderedDict

from dataloaders import dataloader_from_df
from testing import evaluate_mobilebert


def set_parameters(net, parameters: list):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)
    return net


def get_evaluate_fn(test_data_path, performance_file_path, model):
    def evaluate(server_round, parameters, config):

        set_parameters(model, parameters)

        df_test = pd.read_csv(test_data_path)
        test_loader = dataloader_from_df(
            df=df_test,
            batch_size=64,
            shuffle=False
        )

        # evaluation of federated model on global test set
        test_loss, test_f1, test_f1_class = evaluate_mobilebert(test_loader, model)
        print(f"[Server Evaluation] Round {server_round} - Loss: {test_loss:.4f}, F1: {test_f1:.4f}")

        # Save performance data
        performance_file = os.path.join(performance_file_path, 'flmodel_performance.pkl')
        if os.path.exists(performance_file):
            with open(performance_file, 'rb') as f:
                performance_data = pickle.load(f)
        else:
            performance_data = {
                'flmodel_test_losses': [],
                'flmodel_test_f1s': [],
                'flmodel_test_f1s_class': []
            }

        performance_data['flmodel_test_losses'].append(test_loss)
        performance_data['flmodel_test_f1s'].append(test_f1)
        performance_data['flmodel_test_f1s_class'].append(test_f1_class)

        with open(performance_file, 'wb') as f:
            pickle.dump(performance_data, f)

        return float(test_loss), {"test_f1": float(test_f1)}

    return evaluate


def main(run_directory,
         test_data_path,
         model,
         rounds,
         dp_noise_multiplier=None,
         dp_num_sampled_clients=None):

    print('--- FEDERATED SERVER INITIALIZED ---')

    os.makedirs(run_directory, exist_ok=True)

    def weighted_average(metrics):
        total = sum(num_examples for num_examples, _ in metrics)
        return {
            "test_f1": sum(m["test_f1"] * num_examples for num_examples, m in metrics) / total
        }

    # from mobile_bert import load_model
    # model = load_model()
    # weights = [val.cpu().numpy() for _, val in model.state_dict().items()]
    # initial_parameters = fl.common.ndarrays_to_parameters(weights)
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        evaluate_fn=get_evaluate_fn(test_data_path, run_directory, model),
        evaluate_metrics_aggregation_fn=weighted_average#,
        #proximal_mu=0.1
        #initial_parameters=initial_parameters#,
    )

    if (dp_noise_multiplier is not None) and (dp_num_sampled_clients is not None):
        # DP related block: DifferentialPrivacyServerSideFixedClipping or DifferentialPrivacyClientSideFixedClipping
        strategy = fl.server.strategy.DifferentialPrivacyServerSideFixedClipping(
            strategy,
            noise_multiplier=dp_noise_multiplier,  # DP strength, ex. 0.5
            clipping_norm=1.0,
            num_sampled_clients=dp_num_sampled_clients,
        )
        print('Differential Privacy strategy calculated!')

    # this instance can also be saved to a 'history' variable
    fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy
    )

    # Save global fl model learned weights (after training)
    model_save_path = os.path.join(run_directory, "fl_model_weights.pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"Saved final global FL model to: {model_save_path}")

