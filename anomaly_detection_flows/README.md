***1. DEVELOPMENT / TRAINING***

Usage: Federated learning (FL) pipeline for unsupervised network anomaly detection using a Variational
       Autoencoder (VAE). The model trains on benign traffic only.
Input: One benign traffic CSV (e.g., from Argus network flow records)
Output:
1. Per-client train/val CSVs and global test CSVs (all is benign traffic)
2. Saved preprocessing artifacts (imputer/scaler/encoder .pkl files, feature_schema.json)
3. Trained global FL model weights (.pth) and per-round performance logs (.pkl)

More info:
- Preprocessing phase
  - Run **preprocessing.py** to get outputs 1 and 2
  - How to run: uncomment the `if __name__ == '__main__':` block at the end of the file, replace the `...` placeholders with your paths, and run `python preprocessing.py`
  - Identifier and timestamp columns are dropped; all transformers are fit on benign training data only
  - feature_schema.json stores the final feature list and input_dim; auto-read by run_federated_exp.py
  - Relevant files: preprocessing.py
  
- Federated training & evaluation phase
  - Run **run_federated_exp.py** to get output 3
  - How to run: replace the `...` placeholders in the CONFIG block at the top of the file with your paths, uncomment the
    `if __name__ == '__main__':` block at the end of the file, and run `python run_federated_exp.py`
  - Aggregation strategies supported: FedAvg, FedAvgM, FedProx, FedAdaGrad, FedYogi, FedAdam
  - Optional differential privacy: DifferentialPrivacyServerSideFixedClipping
  - Relevant files: dataloaders.py, loss.py, model_vae.py, training.py, testing.py,
                   flower_client.py, flower_server.py, run_federated_exp.py


***2. INFERENCE (ML Client)***

Usage: Run inference on a RAW (un-preprocessed) CSV file using the trained VAE model.
       Works for both benign and attack traffic — the file does not need to be labelled.
Input: raw (un-preprocessed) CSV file, learned FL model weights (.pth), learned feature
       transformations from training phase (imputer/scaler/encoder .pkl, feature_schema.json),
       anomaly threshold (.pkl)
Output: Pandas dataframe with original raw features plus Threshold | Reconstruction Loss |
        Predicted Label (0/1) | Predicted Name (benign/non-benign)

More info:
- Step 1 - Compute threshold
  - Run **thresholds.py** to compute the anomaly decision threshold from the per-client
    validation loss histories produced during FL training
  - How to run: uncomment the `if __name__ == '__main__':` block at the end of the file, replace the `...` placeholders with your paths, choose the method, and run `python thresholds.py`
  - Methods available: percentile_federated_threshold and last_val_federated_threshold
  - Output: a threshold .pkl file saved to the run directory
  - Relevant files: thresholds.py
  
- Step 2 — Run inference
  - How to run: in **mlclient_inference_from_raw_csv.py**, uncomment the `if __name__ == '__main__':` block at the end of the file, replace the `...` placeholders with your paths, and run
    `python mlclient_inference_from_raw_csv.py`
  - Rows with reconstruction loss above the threshold are classified as non-benign (label=1)
  - Relevant files: mlclient_inference_from_raw_csv.py
