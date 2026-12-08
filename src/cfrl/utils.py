"""
Utility functions for Counterfactual Reinforcement Learning.
"""

import numpy as np

from alibi.explainers.cfrl_base import get_classification_reward


def target_probability_reward(Y_pred, Y_t):
    """
    Continuous reward based on the target class probability.

    Y_pred: predicted class probabilities, shape (N, K).
    Y_t: one-hot target labels, shape (N, K).

    Returns:
        Reward for each observation, shape (N,).
    """
    Y_pred = np.asarray(Y_pred, dtype=np.float32)
    Y_t = np.asarray(Y_t, dtype=np.float32)

    if Y_pred.ndim != 2 or Y_pred.shape != Y_t.shape:
        raise ValueError("Invalid prediction or target shape.")

    return np.sum(Y_pred * Y_t, axis=1)


def get_cfrl_reward(reward_type):
    """Select the reward function for CFRL."""

    reward_functions = {
        "binary": get_classification_reward,
        "target_probability": target_probability_reward,
    }

    if reward_type not in reward_functions:
        raise ValueError(f"Unknown CFRL reward: {reward_type}")

    return reward_functions[reward_type]




def latent_consistency_loss(Z_cf_pred, Z_cf_tgt):
    return {
        "consistency_loss": ((Z_cf_pred - Z_cf_tgt) ** 2).mean()
    }