# flower_server.py

import flwr as fl
import os
import argparse
import pickle
import torch
import pandas as pd
from collections import OrderedDict

from testing import evaluate as evaluate_


def set_parameters(net, parameters: list):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)
    return net


def get_evaluate_fn(test_data_path,
                    labels_col_name,
                    performance_file_path,
                    model,
                    model_type):

    def evaluate(server_round,
                 parameters,
                 config):

        set_parameters(model, parameters)

        df_test = pd.read_csv(test_data_path)
        if 'StartTime' in df_test.columns:
            df_test = df_test.drop(columns=['StartTime'])
        X_test = df_test.drop(columns=[labels_col_name])
        X_test = X_test.apply(pd.to_numeric, errors='coerce')
        y_test = df_test[labels_col_name]
        batch_size = 256

        if model_type == 'lstm':
            from dataloaders import sequence_dataloader_by_class
            seq_len = 10
            print(f'For the LSTM model the sequence length hyperparameter value is set to {seq_len}')
            testloader = sequence_dataloader_by_class(X_test, y_test, batch_size, seq_len, shuffle=False)
        else:
            from dataloaders import dataloader
            testloader = dataloader(X_test, y_test, batch_size, shuffle=False)

        # old code
        #testloader = dataloader(X_test, y_test, batch_size, shuffle=False)

        # evaluation of federated model on global test set
        test_loss, test_acc, test_f1, test_f1_class = evaluate_(testloader, model)
        print(f"[Server Evaluation] Round {server_round} - Loss: {test_loss:.4f}, Acc: {test_acc:.4f}, F1: {test_f1:.4f}")

        # Save performance data
        performance_file = os.path.join(performance_file_path, 'flmodel_performance.pkl')
        if os.path.exists(performance_file):
            with open(performance_file, 'rb') as f:
                performance_data = pickle.load(f)
        else:
            performance_data = {
                'flmodel_test_losses': [],
                'flmodel_test_acc': [],
                'flmodel_test_f1s': [],
                'flmodel_test_f1s_class': []
            }

        performance_data['flmodel_test_losses'].append(test_loss)
        performance_data['flmodel_test_acc'].append(test_acc)
        performance_data['flmodel_test_f1s'].append(test_f1)
        performance_data['flmodel_test_f1s_class'].append(test_f1_class)

        with open(performance_file, 'wb') as f:
            pickle.dump(performance_data, f)

        return float(test_loss), {"test_f1": float(test_f1)}

    return evaluate


def main(run_directory,
         test_data_path,
         labels_col_name,
         input_size,
         num_classes,
         model_type,
         aggregation_scheme,
         rounds,
         dp_noise_multiplier=None,
         dp_num_sampled_clients=None):

    assert model_type in ['dnn', 'lstm']
    assert aggregation_scheme in ['fedavg', 'fedavgm', 'fedprox', 'fedadagrad', 'fedyogi', 'fedadam']

    print('--- FEDERATED SERVER INITIALIZED ---')

    os.makedirs(run_directory, exist_ok=True)

    def weighted_average(metrics):
        total = sum(num_examples for num_examples, _ in metrics)
        return {
            "test_f1": sum(m["test_f1"] * num_examples for num_examples, m in metrics) / total
        }

    if model_type == 'dnn':
        from model_dnn import load_model
    elif model_type == 'lstm':
        from model_lstm import load_model
    model = load_model(input_size, num_classes)

    eval_fn = get_evaluate_fn(test_data_path, labels_col_name, run_directory, model, model_type)


    if aggregation_scheme == 'fedavg':
        strategy = fl.server.strategy.FedAvg(
            fraction_fit=1.0,
            evaluate_fn=eval_fn,
            evaluate_metrics_aggregation_fn=weighted_average
        )
    elif aggregation_scheme == 'fedavgm':
        strategy = fl.server.strategy.FedAvgM(
            fraction_fit=1.0,
            evaluate_fn=eval_fn,
            evaluate_metrics_aggregation_fn=weighted_average
        )
    elif aggregation_scheme == 'fedprox':
        strategy = fl.server.strategy.FedProx(
            fraction_fit=1.0,
            evaluate_fn=eval_fn,
            evaluate_metrics_aggregation_fn=weighted_average,
            proximal_mu=0.1
        )
    elif aggregation_scheme == 'fedadagrad':
        weights = [val.cpu().numpy() for _, val in model.state_dict().items()]
        initial_parameters = fl.common.ndarrays_to_parameters(weights)
        strategy = fl.server.strategy.FedAdagrad(
            fraction_fit=1.0,
            evaluate_fn=eval_fn,
            evaluate_metrics_aggregation_fn=weighted_average,
            initial_parameters=initial_parameters
        )
    elif aggregation_scheme == 'fedyogi':
        weights = [val.cpu().numpy() for _, val in model.state_dict().items()]
        initial_parameters = fl.common.ndarrays_to_parameters(weights)
        strategy = fl.server.strategy.FedYogi(
            fraction_fit=1.0,
            evaluate_fn=eval_fn,
            evaluate_metrics_aggregation_fn=weighted_average,
            initial_parameters=initial_parameters
        )
    elif aggregation_scheme == 'fedadam':
        weights = [val.cpu().numpy() for _, val in model.state_dict().items()]
        initial_parameters = fl.common.ndarrays_to_parameters(weights)
        strategy = fl.server.strategy.FedAdam(
            fraction_fit=1.0,
            evaluate_fn=eval_fn,
            evaluate_metrics_aggregation_fn=weighted_average,
            initial_parameters=initial_parameters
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


    fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy
    )

    # Save global fl model learned weights (after training)
    model_save_path = os.path.join(run_directory, "fl_model_weights.pth")
    torch.save(model.state_dict(), model_save_path)
    print(f"Saved final global FL model to: {model_save_path}")
