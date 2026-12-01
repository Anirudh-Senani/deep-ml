import numpy as np

def bellman_expectation_value(P, R, policy, gamma):
    """
    Compute the state-value function V^pi for a given policy using
    the Bellman expectation equation.
    
    Args:
        P: Transition probabilities, shape (num_states, num_actions, num_states)
        R: Rewards, shape (num_states, num_actions, num_states)
        policy: Stochastic policy, shape (num_states, num_actions)
        gamma: Discount factor
    
    Returns:
        State-value function as numpy array of shape (num_states,)
    """
    num_states, num_actions, _ = P.shape
    values = np.zeros((num_states,))

    p_pi = (policy[:, :, None] * P).sum(axis=1)
    r_pi = (policy * (P * R).sum(axis=-1)).sum(axis=-1)

    values_new = np.linalg.inv(np.eye(num_states) - gamma * p_pi) @ r_pi[:, None]

    return values_new[:, 0]
