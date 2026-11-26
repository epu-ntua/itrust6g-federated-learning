import flwr as fl
import os
import numpy as np
import pickle
import torch
import pandas as pd
from collections import OrderedDict

from dataloaders import dataloader
from testing import evaluate as evaluate_


def set_parameters(net, parameters: list):
    params_dict = zip(net.state_dict().keys(), parameters)
    state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
    net.load_state_dict(state_dict, strict=True)
    return net


def get_evaluate_fn(test_data_path, performance_file_path, model):
    """
    Server-side evaluation function.  Called by Flower after every aggregation
    round.  Evaluates the updated global model on the held-out benign test set
    and persists the per-round loss history to disk.
    """
    def evaluate(server_round, parameters, config):
        set_parameters(model, parameters)

        df_test = pd.read_csv(test_data_path)
        x_test  = df_test.drop(columns=['Anomaly Label'])
        test_dataloader = dataloader(x_test, batch_size=256, shuffle=False)

        test_losses = evaluate_(test_dataloader, model)
        loss        = np.average(test_losses)

        print(f'[Server Evaluation] Round {server_round} — Loss: {loss:.4f}')

        performance_file = os.path.join(performance_file_path, 'fl_model_performance.pkl')
        if os.path.exists(performance_file):
            with open(performance_file, 'rb') as f:
                performance_data = pickle.load(f)
        else:
            performance_data = {'fl_model_test_losses': []}

        performance_data['fl_model_test_losses'].append(loss)

        with open(performance_file, 'wb') as f:
            pickle.dump(performance_data, f)

        return float(loss), {}

    return evaluate


def main(run_directory,
         test_data_path,
         input_size,
         latent_dim,
         rounds,
         num_clients,
         aggregation_scheme='fedadam',
         dp_noise_multiplier=None,
         dp_num_sampled_clients=None):
    """
    Start the Flower FL server for the VAE anomaly-detection experiment.

    Args:
        run_directory          : where outputs are saved (weights, performance, etc.)
        test_data_path         : path to test_benign.csv for server-side evaluation
        input_size             : VAE input dimension (from feature_schema.json)
        latent_dim             : VAE latent space dimension
        rounds                 : number of FL rounds
        num_clients            : expected number of clients; sets Flower's
                                 min_fit / min_available thresholds
        aggregation_scheme     : one of fedavg | fedavgm | fedprox |
                                 fedadagrad | fedyogi | fedadam
        dp_noise_multiplier    : DP noise strength (None to disable)
        dp_num_sampled_clients : required when DP is enabled
    """

    assert aggregation_scheme in [
        'fedavg', 'fedavgm', 'fedprox', 'fedadagrad', 'fedyogi', 'fedadam'
    ], f"Unknown aggregation scheme '{aggregation_scheme}'"

    print('--- FEDERATED SERVER INITIALIZED ---')
    os.makedirs(run_directory, exist_ok=True)

    # Model is created here (inside the subprocess) — consistent with the
    # classification component.  The model object is shared between the
    # strategy's evaluate_fn closure and the final save step.
    from model_vae import load_model
    model = load_model(input_size, latent_dim)

    eval_fn = get_evaluate_fn(test_data_path, run_directory, model)

    # Initial parameters are always provided so that:
    #  (a) adaptive strategies (FedAdam/Adagrad/Yogi) don't need to request
    #      them from clients at round 0, and
    #  (b) all strategies start from the same random initialisation.
    weights            = [val.cpu().numpy() for _, val in model.state_dict().items()]
    initial_parameters = fl.common.ndarrays_to_parameters(weights)

    # Common kwargs shared by every strategy
    common_kwargs = dict(
        fraction_fit          = 1.0,
        fraction_evaluate     = 1.0,
        min_fit_clients       = num_clients,
        min_evaluate_clients  = num_clients,
        min_available_clients = num_clients,
        evaluate_fn           = eval_fn,
        initial_parameters    = initial_parameters,
    )

    if aggregation_scheme == 'fedavg':
        strategy = fl.server.strategy.FedAvg(**common_kwargs)

    elif aggregation_scheme == 'fedavgm':
        strategy = fl.server.strategy.FedAvgM(**common_kwargs)

    elif aggregation_scheme == 'fedprox':
        strategy = fl.server.strategy.FedProx(**common_kwargs, proximal_mu=0.1)

    elif aggregation_scheme == 'fedadagrad':
        strategy = fl.server.strategy.FedAdagrad(**common_kwargs)

    elif aggregation_scheme == 'fedyogi':
        strategy = fl.server.strategy.FedYogi(**common_kwargs)

    elif aggregation_scheme == 'fedadam':
        strategy = fl.server.strategy.FedAdam(**common_kwargs)

    # ── Optional: Differential Privacy wrapper ────────────────────────────────
    if dp_noise_multiplier is not None and dp_num_sampled_clients is not None:
        strategy = fl.server.strategy.DifferentialPrivacyServerSideFixedClipping(
            strategy,
            noise_multiplier   = dp_noise_multiplier,
            clipping_norm      = 1.0,
            num_sampled_clients= dp_num_sampled_clients,
        )
        print(f'Differential Privacy enabled  (noise_multiplier={dp_noise_multiplier})')

    fl.server.start_server(
        server_address="localhost:8080",
        config=fl.server.ServerConfig(num_rounds=rounds),
        strategy=strategy,
    )

    # After start_server returns, `model` holds the final round's aggregated
    # weights (updated in-place by set_parameters inside get_evaluate_fn).
    model_save_path = os.path.join(run_directory, 'fl_model_weights.pth')
    torch.save(model.state_dict(), model_save_path)
    print(f'Saved final global FL model → {model_save_path}')