***1. DEVELOPMENT / TRAINING***


Usage: Implements the model training and evaluation stage of a federated learning (FL) pipeline for multi-class network
traffic classification (e.g., benign vs. various attack types)


Input: Per-class CSV files of network flow records (e.g., from Argus), one file per traffic class


Output:
1. Per-client training CSVs (training_client{N}.csv) — temporally ordered, preprocessed, ready for federated training
2. Global test CSV (test.csv) — held-out set for server-side evaluation
3. Saved preprocessing artifacts (imputer/encoder .pkl globally; scaler .pkl globally or per class, depending on the
chosen scaler option) plus run summaries (class_mapping.txt, class_info.txt, scaler_info.txt, duplicates_info.txt)
4. Trained global FL model weights (.pth)
5. Per-round performance logs — loss and weighted F1 per client and globally (*.pkl)


More info:

- Preprocessing phase
  - Run the **preprocessing_use_case.py** to get outputs 1, 2, and 3
  - How to run: inside preprocessing_use_case.py configure the run by editing the block inside if name == 'main' (paths, class CSVs, features_to_drop, num_clients, scaler_type, drop_duplicates, classes_to_ignore, merge_dos) and then run the file
  - *Class selection* — applied before preprocessing starts:
    - classes_to_ignore : list of class names (as written in class_paths_with_names) to leave out entirely, e.g. ['netscan']; [] keeps all classes. An unknown name stops the run with an error
    - merge_dos         : True merges all remaining DoS classes (dos-rudy, dos-slowloris, dos-slowread) into a single class 'dos'; False (default) keeps them separate. If a DoS class is ignored, the merge applies to the remaining DoS classes
    - e.g. classes_to_ignore = ['netscan'] and merge_dos = True → 4 classes: benign, brute-force, dos, sqli
    - Each capture CSV is still processed on its own (sorting, duplicate removal, 90/10 split, division across clients); merging only changes the label. So every client and the test set contain flows of every merged DoS capture. For 'per_class', the 'dos' scaler is fitted on the training rows of all merged DoS captures (preprocessing_dos/scaler.pkl)
    - Class ids follow the order of class_paths_with_names after ignoring/merging; they are saved in class_mapping.txt, and class_info.txt records which captures were ignored and which capture went into which class
  - Data is sorted by StartTime and split 90/10 into train/test (time-based, not random)
  - Duplicate removal (optional, drop_duplicates option) — applied per class, after sorting by StartTime and before the train/test split; the earliest occurrence is kept:
    - None (default)  : keep all rows
    - 'raw'           : drop rows identical across ALL raw CSV columns (true duplicate records)
    - 'features'      : drop rows identical across the model's feature columns only (identifier columns, StartTime and features_to_drop are ignored in the comparison). Note: this can remove a large share of some attack classes, changing class sizes / loss weights — check duplicates_info.txt
    - When enabled, per-class counts (rows before/after, removed) are saved in duplicates_info.txt
    - Duplicates are not removed across the train/test split (the same feature row may appear in both)
  - Training data is divided equally across N clients (N is hyperparameter)
  - Identifier columns (SrcAddr, DstAddr, Seq, Sport, Dport, Proto) are held out by-default and not used as features
  - *Imputation* (mean for numerical, most-frequent for categorical) and *One Hot Encoding* are fitted **globally** across all classes
  - *Scaling* of numerical features is selectable via the scaler_type option; it is fitted on the training portion (after imputation, and after duplicate removal if enabled):
    - 'global'      : one MinMaxScaler fitted on all classes                         → scaler_global.pkl
    - 'log_global'  : signed log1p, i.e. sign(x)*log(1+|x|), then one global MinMaxScaler → scaler_log_global.pkl
    - 'per_class'   : one MinMaxScaler per class (default; previous behaviour)       → preprocessing_<class>/scaler.pkl
    - 'quantile'    : one global QuantileTransformer (uniform output in [0, 1])     → scaler_quantile.pkl
    - The same scaler is applied to the train and test data of each class (for 'per_class', the class's own scaler)
    - Each scaler .pkl stores {'object', 'features', 'scaler_type', 'log_transform'}; for 'log_global' the saved MinMaxScaler expects log-transformed input (log_transform = True), so the signed log1p must be applied first
    - The chosen option is recorded in scaler_info.txt
    - The separate global_scaler.pkl (previously saved alongside the per-class scalers for inference) is no longer produced. Inference (section 2) supports all scaler options; self-training (../self_training_flows) supports the global options only
  - Relevant files: preprocessing_use_case.py, utils.py

- Federated training & testing phase
  - Run the **run_federated_exp.py** to get outputs 4 and 5
  - INPUT_SIZE and NUM_CLASSES are read automatically from CLIENT_DATA_DIRECTORY (feature columns of the first client CSV, classes in class_mapping.txt), so they always match the preprocessing options used
  - Model architectures supported: DNN and LSTM
  - Aggregation strategies supported: FedAvg, FedAvgM, FedProx, FedAdaGrad, FedYogi, FedAdam
  - Optional differential privacy: ServerSideFixedClipping or ClientSideFixedClipping
  - Relevant files: dataloaders.py, loss_weights.py, model_dnn.py, model_lstm.py, training.py, testing.py, 
                   flower_client.py, flower_server.py, run_federated_exp.py

***2. INFERENCE (ML Client)***


Usage: Run inference on a RAW (un-preprocessed) CSV file of unknown traffic class


Input: raw (un-preprocessed) CSV file, learned FL model weights (.pth), learned feature transformations learned in training phase (imputer/scaler/encoder, .pkl)


Output: Pandas dataframe with original raw features plus three prediction columns: Predicted label (int), Prediction confidence (float), Predicted class name (str) Saved as <input name><model folder><scaler type>.csv in output_dir

More info:

- How to run: inside mlclient_inference_from_raw_csv.py configure the run by editing the CONFIG block inside if name == 'main' and then run the file (this single script handles all scaler options)
- Relevant files: mlclient_inference_from_raw_csv.py, inference_utils.py, model_dnn.py, model_lstm.py
- num_classes in the CONFIG block must match the preprocessing folder (number of classes in class_mapping.txt); ignored and merged classes need no other setting
- Dropped columns: identifier columns, StartTime, and features included in the "features_to_drop" variable (list)
- The **scaler** option used in training is detected automatically from preproc_root:
  - scaler_info.txt (written by preprocessing_use_case.py), otherwise
  - the scaler file present (scaler_global.pkl / scaler_log_global.pkl / scaler_quantile.pkl), otherwise
  - preprocessing_<class>/scaler.pkl → per_class (preprocessing folders produced before the scaler options existed)
  - Comment 1: global / log_global / quantile scaler — single pass: numerical features are scaled with the one global scaler (signed log1p applied first for log_global, as indicated by the log_transform flag stored in the scaler .pkl), the model is run once, and the predicted class is the argmax of the softmax; the confidence is the corresponding softmax probability
  - Comment 2: per_class — max self-confidence over all learned class scalers: the data is scaled with each class's scaler in turn and run through the model; from each pass only that class's own softmax probability ("self-confidence") is kept. The predicted class is the one with the highest self-confidence, i.e. set the predicted class to the one that maximizes the prediction over the class scalers
- **Imputation**: use of global numerical imputer and global categorical imputer learned in training
- **Encoding**: global OHE encoder learned during training


- Remark 1:
  The DNN model produces one prediction per input row, so a file of N flows yields N predictions. The LSTM model operates on sliding windows of length seq_len (default: 10; set seq_len in the CONFIG block), so it yields N − seq_len + 1 predictions. The first seq_len − 1 rows cannot form a complete window and are left unclassified. LSTM inference is supported for all scaler options.
- Remark 2:
  During training, the LSTM model learned class-specific temporal patterns; each sliding window was drawn exclusively from flows of the same traffic class. For mixed-class files, where consecutive rows may belong to different traffic classes, only the DNN should be used, since it classifies each flow independently without relying on sequential context. LSTM inference is meaningful on single-class input files.
