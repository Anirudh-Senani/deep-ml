import numpy as np

def zeropower_via_newtonschulz5(grad, steps):
    assert grad.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = grad.copy()

    if grad.shape[-2] > grad.shape[-1]:
        X = X.mT

    X = X/(np.linalg.norm(X, axis=(-2, -1), keepdims=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X

    if grad.shape[-2] > grad.shape[-1]:
        X = X.mT
    return X


def muon_step(grad, momentum, beta=0.95, ns_steps=5, nesterov=True):
    momentum = beta * momentum + (1 - beta) * grad
    update = beta * momentum + (1 - beta) * grad if nesterov else momentum
    if update.ndim == 4:
        update = update.reshape(len(update), -1)

    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update *= max(1, update.shape[-2]/update.shape[-1])**0.5

    return momentum, update


def adam_update(grad, m, v, step, betas, eps):
    m = betas[0]*m + (1-betas[0])*grad
    v = betas[1]*v + (1-betas[1])*(grad**2)

    mt = m/(1 - betas[0]**step)
    vt = v/(1 - betas[1]**step)

    return m, v, mt/(np.sqrt(vt) + eps)


def optimizer_step(param, grad, state, lr):
    '''
    Update a parameter using its gradient.
    
    Args:
        param: numpy array - current parameter values (any shape)
        grad: numpy array - gradient of loss w.r.t. param (same shape)
        state: dict - persists between calls, use to store any needed values
                      Example: state = {'step': 5, 'momentum': np.array([...])}
                      First call: state = {} (empty dict)
        lr: float - learning rate
    
    Returns:
        new_param: numpy array - updated parameter (must be same shape as param)
        state: dict - updated state dictionary
    '''
    # TODO: Implement your optimizer update rule
    # Hint: Think about gradient descent and how to use the gradient to update the parameter

    new_param = None  # Replace with your update rule
    if param.ndim < 2:
        if not state:
            state = {"step":0, "m":np.zeros_like(param), "v":np.zeros_like(param), "betas":[0.9, 0.95], "eps":1e-10, "weight_decay":0.1, "lr":3e-4}

        state["step"] += 1
        m, v, update = adam_update(grad, state["m"], state["v"], state["step"], state["betas"], state["eps"])

        state["m"] = m
        state["v"] = v
    else:
        if not state:
            state = {"step":0, "momentum":np.zeros_like(param), "beta":0.95, "weight_decay":0.1, "lr":0.02}

        state["step"] += 1
        momentum, update = muon_step(grad, state["momentum"], state["beta"])

        state["momentum"] = momentum

    new_param = param - lr * state["weight_decay"] * param
    new_param -= lr * update
    
    return new_param, state
