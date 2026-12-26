from tinygrad import Tensor
from tinygrad.nn.optim import Optimizer


def zeropower_via_newtonschulz5(grad: Tensor, steps: int) -> Tensor:
  assert grad.ndim >= 2
  a, b, c = (3.4445, -4.7750, 2.0315)
  X = grad

  transposed = grad.shape[-2] > grad.shape[-1]
  if transposed:
    X = X.transpose(-2, -1)

  norm = X.square().sum(axis=(-2, -1), keepdim=True).sqrt()
  X = X / (norm + 1e-7)

  for _ in range(steps):
    A = X @ X.transpose(-2, -1)
    B = b * A + c * (A @ A)
    X = a * X + B @ X

  if transposed:
    X = X.transpose(-2, -1)
  return X


def muon_step(
    grad: Tensor, momentum: Tensor, beta=0.95, ns_steps=5, nesterov=True
):
  orig_shape = grad.shape
  momentum = beta * momentum + (1 - beta) * grad
  update = beta * momentum + (1 - beta) * grad if nesterov else momentum

  if update.ndim == 4:
    update = update.reshape(update.shape[0], -1)

  update = zeropower_via_newtonschulz5(update, steps=ns_steps)
  update = update * (max(1, update.shape[-2] / update.shape[-1]) ** 0.5)

  return momentum, update.reshape(orig_shape)


def adam_update(
    grad: Tensor, m: Tensor, v: Tensor, step: Tensor, betas=(0.9, 0.95), eps=1e-8
):
  m = betas[0] * m + (1 - betas[0]) * grad
  v = betas[1] * v + (1 - betas[1]) * (grad.square())

  mt = m / (1 - betas[0] ** step)
  vt = v / (1 - betas[1] ** step)

  return m, v, mt / (vt.sqrt() + eps)


class MyOptimizer(Optimizer):

  def __init__(self, params, lr=1e-3):
    super().__init__(params, lr)
    self.t = Tensor([0], dtype=self.params[0].dtype, device=self.device).realize()
    self.adam_state = {'m': [], 'v': []}
    self.muon_state = {'momentum': []}

    for param in self.params:
      if param.ndim > 1:
        self.muon_state['momentum'].append(param.zeros_like().contiguous())
      else:
        self.adam_state['m'].append(param.zeros_like().contiguous())
        self.adam_state['v'].append(param.zeros_like().contiguous())

  def schedule_step(self):
    ai, mi = 0, 0
    self.t.assign(self.t + 1)

    for p in self.params:
      if p.ndim > 1:
        if p.grad is not None:
          momentum, update = muon_step(p.grad, self.muon_state['momentum'][mi])
          self.muon_state['momentum'][mi].assign(momentum)
          p.assign(p - self.lr * update)
        mi += 1
      else:
        if p.grad is not None:
          m, v, update = adam_update(
              p.grad,
              self.adam_state['m'][ai],
              self.adam_state['v'][ai],
              self.t,
              betas=(0.9, 0.95),
              eps=1e-10,
          )
          self.adam_state['m'][ai].assign(m)
          self.adam_state['v'][ai].assign(v)
          p.assign(p - self.lr * update)
        ai += 1

    return (
        self.params
        + [self.t]
        + self.muon_state['momentum']
        + self.adam_state['m']
        + self.adam_state['v']
    )
