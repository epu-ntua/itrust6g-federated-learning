***SELF-TRAINING (flows)***


Usage: Federated semi-supervised fine-tuning of an already-trained FL model (DNN only),
using pseudo-labels generated from unlabelled data received by some clients.
The data, preprocessing artifacts and model come from stage 1 (Development / Training) of ../classification_flows.


Input: Trained FL model weights (.pth), preprocessing artifacts (.pkl),
per-client raw unlabelled CSV batches (some clients only),
per-client labelled training CSVs — all from the stage-1 preprocessing folder (PREPROC_ROOT), except the unlabelled batches.


Output:
1. Fine-tuning CSVs per client (finetune_client{N}.csv) — pseudo-labelled + hard-labelled rows, balanced across all classes
2. Fine-tuned FL model weights (.pth), saved in finetuned_improved/ if F1 improved meaningfully, otherwise in finetuned_no_improvement/
3. Training info (training_info.txt)
All outputs are written to RUN_DIRECTORY/finetuned_improved/ or RUN_DIRECTORY/finetuned_no_improvement/
(RUN_DIRECTORY = the folder of the stage-1 model); the original model weights are never modified.


More info:
- How to run: inside run_self_training_FedTriNet.py configure the run by editing the CONFIG block at the bottom of the file
(replace the `...` placeholders with your paths), then run `python run_self_training_FedTriNet.py`
- Relevant files: run_self_training_FedTriNet.py, self_training_utils/{model_utils.py, data_utils.py, fl_utils.py}
- The code of ../classification_flows (preprocessing transforms, DNN, Flower server, training/testing helpers) is used
directly, so keep the two folders side by side
- The number of input features and the classes are read automatically from PREPROC_ROOT (training CSVs, class_mapping.txt),
so ignored / merged classes of stage 1 (classes_to_ignore, merge_dos) need no setting here. A model that does not match
PREPROC_ROOT stops the run with an error


- Pipeline overview:
  1. Inference — the FL model runs on each client's unlabelled data
  2. Filtering — only predictions above a confidence threshold are kept as pseudo-labels (via the implemented FedTriNet technique; see below)
  3. Balancing — pseudo-labelled points topped up with real labelled ones so all classes have equal representation;
  clients without unlabelled data contribute real labelled points only
  4. Fine-tuning — one federated re-training run (FedAvg) on the balanced dataset,
  with fixed learning rate and batch size (FINETUNE_LR, FINETUNE_BATCH_SIZE in the CONFIG block)
  5. Evaluation — if F1 improves over the original meaningfully (by more than MIN_DELTA),
  the fine-tuned model should be used; otherwise the original is kept


- FedTriNet three-model pseudo-labelling [Che, Liwei, et al. "Fedtrinet: A pseudo labeling method with three players for federated semi-supervised learning."
2021 IEEE international conference on big data (big data). IEEE, 2021.]

  For each unlabelled client, three models are used to produce a pseudo-label:
    - Global model  : the FL model as delivered
    - Local model   : fine-tuned version of the FL model on the client's own labelled data
    - Spliced model : shallow (close to input) layers from global + deep (close to output) layers from local


  The pseudo-label is the argmax of the mean of their softmax outputs, and the confidence is the max of that mean.
  This is more robust than single-model pseudo-labelling because it combines the global model's generalisation ability
  with the local model's class-specific characteristics. Enable/disable via USE_TRINET in the CONFIG block.
  When False, it falls back to single model pseudo-labelling (the global FL model).


- Remark:
  Self-training uses only a global scaler for feature scaling (via load_and_preprocess_unlabelled_csv).
The FL model must therefore be trained with scaler_type = 'global', 'log_global' or 'quantile'.
