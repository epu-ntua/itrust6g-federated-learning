import numpy as np
import torch


def loss_fct_weights(y_train, num_classes):

    """
    Compute class weights for a multi-class problem based on local distribution and return a tensor of weights.
    If some classes are not present in y_train, their weights will be set to 0.

    Args:
    y_train (array-like): Array of target labels.
    num_classes (int): Total number of classes.

    Returns:
    torch.Tensor: Tensor of class weights.
    """

    # this is not correct, as a class might not be present in a client's y_train
    # for this particular client we must assign weight 0
    #num_classes = len(np.unique(y_train))

    # Count the occurrences of each class in y_train
    class_counts = np.bincount(y_train, minlength=num_classes)

    # Compute weights as the inverse of the class counts
    class_weights = np.zeros(num_classes)
    nonzero_classes = class_counts > 0
    class_weights[nonzero_classes] = 1.0 / class_counts[nonzero_classes]

    # Normalize weights by the maximum count
    max_weight = class_weights.max()
    if max_weight > 0:
        class_weights /= max_weight

    # Assign the computed weights to the corresponding positions in the tensor
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float)

    return class_weights_tensor
