***1. DEVELOPMENT / TRAINING***

Usage: Implements the model training and evaluation stage of a federated learning (FL) pipeline 
       for binary SQL injection detection (benign vs. adversarial SQL queries). The model is a pre-trained 
       MobileBERT fine-tuned for the classification task.

Input: Log files (.log) containing HTTP access logs with embedded SQL queries — one file for benign traffic, one for adversarial traffic

Output:
1. Per-client training CSVs (training_client{N}.csv) — shuffled, ready for federated training
2. Global test CSV (test.csv) — held-out set for server-side evaluation
3. Enhanced test CSV (test_enhanced.csv) — includes timestamps and IP address metadata for post-hoc analysis
4. Trained global FL model weights (.pth)
5. Per-round performance logs — loss and weighted F1 per client and globally (*.pkl)

More info:

- Preprocessing phase
  - Run **preprocessing.py** to get outputs 1, 2, and 3
  - How to run: uncomment the `if __name__ == '__main__':` block at the end of the file, replace the `...` placeholders with your paths, and run `python preprocessing.py`
  - SQL queries are extracted from raw log files via regex parsing; IP addresses (internal and external) are resolved by matching each SQL line to its nearest HTTP access log entry within the same timestamp
  - Data is split into train/test per class (configurable ratio, default 80/20), then training data is divided equally across N clients
  - Tokenization is handled at training time by the MobileBERT tokenizer
  - Relevant files: preprocessing.py

- Federated training & testing phase
  - Run **run_federated_exp.py** to get outputs 4 and 5
  - How to run: replace the `...` placeholders in the CONFIG block at the top of the file with your paths, and run `python run_federated_exp.py`
  - Model: MobileBERT (cssupport/mobilebert-sql-injection-detect), with the last encoder layer and the classifier head unfrozen for fine-tuning
  - Aggregation strategy: FedAvg (configurable in flower_server.py)
  - Optional differential privacy: ServerSideFixedClipping or ClientSideFixedClipping
  - Relevant files: dataloaders.py, loss_weights.py, mobile_bert.py, training.py, testing.py, flower_client.py, flower_server.py, run_federated_exp.py

***2. INFERENCE (ML Client)***

Usage: Run inference on raw JSONL-wrapped Frigate log files using the trained FL model weights

Input: A .txt log file where each line is a JSON object containing the raw Frigate log entry (nested JSON structure), and the learned FL model weights (.pth)

Output: Two CSV files per input log file:
1. {filename}_inference_ready.csv — parsed login queries with timestamps and resolved IP addresses (before inference)
2. {filename}_inference_results.csv — same as above, plus predicted label, confidence score, and label name

More info:
- The log file is parsed to extract login-related SQL queries (peewee login lines); background queries are ignored
- Internal and external IP addresses are resolved for each query by matching it to the nearest HTTP response line within a configurable time window
- The model receives only the extracted username field as input for classification
- How to run: in **mlclient_inference_from_logs.py**, uncomment the `if __name__ == '__main__':` block at the end of the file, replace the `...` placeholders with your paths, and run `python mlclient_inference_from_logs.py`
- The base MobileBERT model and its tokenizer are downloaded from Hugging Face the first time the script runs (internet access needed once, or a pre-filled Hugging Face cache)
- Relevant files: mlclient_inference_from_logs.py
