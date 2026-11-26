import os
import pickle
import numpy as np


def percentile_federated_threshold(client_performance_paths,
                                percentile,
                                save_directory):
    """
    Compute a global FL anomaly threshold as the mean of client-level percentiles.

    Args:
        client_performance_paths (list[str]):
            Paths to client *_performance.pkl files.
        percentile (float):
            Percentile to use. Ex. use value 5 for 95% percentile (since loss values are decreasing).
            Interpretation is that 95% of loss values are greater that the calculated value.
        save_directory (str):
            Path to save the calculated threshold.

    Returns:
        float: federated threshold
        dict: per-client thresholds (for inspection/debugging)
    """

    client_thresholds = {}

    for path in client_performance_paths:
        with open(path, "rb") as f:
            obj = pickle.load(f)

        val_losses = np.array(obj["val_losses"])
        client_threshold = np.percentile(val_losses, percentile)

        client_thresholds[path] = client_threshold

    federated_threshold = np.mean(list(client_thresholds.values()))

    # Define threshold save path
    p = 100 - percentile
    threshold_path = os.path.join(save_directory, f'threshold_percentile_{p}.pkl')
    # Save the threshold to file
    with open(threshold_path, 'wb') as f:
        pickle.dump({'threshold': federated_threshold}, f)
    print(f"Threshold ({p}-th percentile) value is {federated_threshold}, \n saved at {save_directory}")

    return federated_threshold, client_thresholds



def last_val_federated_threshold(client_performance_paths,
                                 save_directory):
    """
    Compute a global FL anomaly threshold as the mean of the last client-level validation loss value.

    Args:
        client_performance_paths (list[str]):
            Paths to client *_performance.pkl files.
        save_directory (str):
            Path to save the calculated threshold.

    Returns:
        float: federated threshold
        dict: per-client thresholds (for inspection/debugging)
    """

    client_thresholds = {}

    for path in client_performance_paths:
        with open(path, "rb") as f:
            obj = pickle.load(f)

        val_losses = np.array(obj["val_losses"])
        client_threshold = val_losses[-1]

        client_thresholds[path] = client_threshold

    federated_threshold = np.mean(list(client_thresholds.values()))

    # Define threshold save path
    threshold_path = os.path.join(save_directory, 'threshold_last_val.pkl')
    # Save the threshold to file
    with open(threshold_path, 'wb') as f:
        pickle.dump({'threshold': federated_threshold}, f)
    print(f"Threshold value is {federated_threshold}, \n saved at {save_directory}")

    return federated_threshold, client_thresholds


# if __name__=='__main__':
#
#     base_path = ...
#
#     client_paths = [
#         os.path.join(base_path, "....pkl"),
#         os.path.join(base_path, "....pkl"),
#         os.path.join(base_path, "....pkl")
#     ]
#
#     save_directory = os.path.join(base_path, "...")
#
#     threshold, per_client = percentile_federated_threshold(client_performance_paths=client_paths,
#                                                            percentile=5,
#                                                            save_directory=save_directory)
#
#     # threshold, per_client = last_val_federated_threshold(client_performance_paths=client_paths,
#     #                                                        save_directory=save_directory)
#
#     print("Federated threshold:", threshold)
#     print("Client thresholds:")
#     for k, v in per_client.items():
#         print(f"  {k}: {v}")
