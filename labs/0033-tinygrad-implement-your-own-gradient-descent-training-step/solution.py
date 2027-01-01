from tinygrad import Tensor
from tinygrad.nn.state import get_parameters
from functools import wraps


def zeropower_newtonschulz(grad, steps=5):
    assert grad.ndim >= 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = grad.clone()

    if grad.shape[-2] > grad.shape[-1]:
        X = X.transpose(-2, -1)

    X = X/(X.square().sum(axis=(-2, -1), keepdim=True).sqrt() + 1e-7)
    for _ in range(steps):
        A = X @ X.transpose(-2, -1)
        B = b * A + c * A @ A
        X = a * X + B @ X

    if grad.shape[-2] > grad.shape[-1]:
        X = X.transpose(-2, -1)
    return X


def stateful_step(fn):
    states = {}  # id(model) -> (model, state)

    @wraps(fn)
    def train_step_with_state(model, *args, **kwargs):
        _, state = states.get(id(model), (None, None))
        state, loss = fn(model, *args, state=state, **kwargs)
        states[id(model)] = (model, state)  # holding model prevents id reuse
        return loss

    return train_step_with_state


# @stateful_step
def train_step(model, x_batch, y_batch, lr, state=None):
    """
    Perform ONE step of gradient descent training.

    Steps:
    1. Zero gradients (set p.grad = None for each parameter).
    2. Forward pass: logits = model(x_batch).
    3. Compute loss: logits.sparse_categorical_crossentropy(y_batch).
    4. Backward pass: loss.backward().
    5. Update each parameter manually using p.assign(p.detach() - lr * p.grad).
    6. Realize the updates (Tensor.realize(*params)) and return loss.item().

    Gotcha: tinygrad's nn.Linear / Conv2d / BatchNorm2d create parameters with
    requires_grad=None. The Optimizer base class flips this to True when you
    pass params in, but since you are NOT using nn.optim here you have to do
    it yourself - otherwise backward() will leave .grad as None and your update
    loop will be a no-op.
    """
    # TODO: implement the manual gradient descent step
    wd = 0.005
    beta = 0.95
    beta1 = 0.9
    beta2 = 0.95
    eps = 1e-8

    params = get_parameters(model)

    for p in params:
        if p.requires_grad is None:
            p.requires_grad = True
        p.grad = None

    # if state is None:
    #     state = {"m" : [], "v": [], "t": 0}
    #     for p in params:
    #         if p.requires_grad:
    #             state["m"].append(Tensor.zeros_like(p))
    #             # if p.ndim < 2:
    #             state["v"].append(Tensor.zeros_like(p))

    # state["t"] += 1

    logits = model(x_batch)
    loss = logits.sparse_categorical_crossentropy(y_batch)

    loss.backward()

    # i = 0
    for p in params:
        if not p.requires_grad:
            continue
        p.assign(p.detach() - lr * p.grad)
        # g = p.grad.detach()
        # m, v = state["m"][i], state["v"][i]

        # if p.ndim < 2:  # AdamW for biases and norm parameters
        #     m.assign(beta1 * m + (1 - beta1) * g)
        #     v.assign(beta2 * v + (1 - beta2) * g.square())

        #     m_t = m / (1 - beta1 ** state["t"])
        #     v_t = v / (1 - beta2 ** state["t"])
        #     update = m_t / (v_t.sqrt() + eps)
        # else:  # Muon
        #     m.assign(beta * m + (1 - beta) * g)
        #     update = beta * m + (1 - beta) * g  # Nesterov

        #     if update.ndim > 2:
        #         update = update.reshape(update.shape[0], -1)

        #     update = zeropower_newtonschulz(update)
        #     update = update * max(1, update.shape[0] / update.shape[1]) ** 0.5
        #     update = update.reshape(p.shape)  # restore original shape

        # p.assign(p.detach() - lr * (update + wd * p.detach().sum()))
        # i += 1

    # Tensor.realize(*params, *state["m"], *state["v"])
    Tensor.realize(*params)

    # return state, loss.item()
    return loss.item()
