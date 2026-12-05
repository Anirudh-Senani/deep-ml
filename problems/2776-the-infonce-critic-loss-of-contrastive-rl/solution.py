import numpy as np


def infonce_critic_loss(F):
    """Return (loss, per_row) for the InfoNCE critic loss of a square matrix of critic values."""
    F = np.asarray(F)

    if len(F.shape) < 2 or F.shape[0] != F.shape[1]:
        raise ValueError

    shifted = F - F.max(axis=-1, keepdims=True)
    logsumexp = np.log(np.exp(shifted).sum(axis=-1, keepdims=True))

    per_row = -np.diag(shifted - logsumexp)
    return per_row.sum(), per_row
