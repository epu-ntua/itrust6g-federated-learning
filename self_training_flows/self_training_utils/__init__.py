"""
self_training_utils/__init__.py
────────────────────────────────
Package exports for the self-training utility modules (DNN only).

Importing from this package:
    from self_training_utils import load_model, load_weights, ...

Modules
-------
    model_utils : DNN loading and weight restoration
    data_utils  : raw unlabelled CSV preprocessing (global scaler),
                  pseudo-labelling (single-model or FedTriNet three-model),
                  batch assembly, evaluation
    fl_utils    : Flower fine-tuning subprocess orchestration
"""

from .model_utils import (
    load_model,
    load_weights,
)

from .data_utils import (
    load_train_csv,
    check_global_scaler,
    load_and_preprocess_unlabelled_csv,
    pseudo_label,
    build_local_model,
    splice_models,
    assemble_unlabelled_client_batch,
    assemble_labelled_only_client_batch,
    evaluate_model,
)

from .fl_utils import (
    run_finetune_fl,
)