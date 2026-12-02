from tinygrad import Tensor
from tinygrad.nn.state import get_parameters
from tinygrad.nn.optim import Adam

def train_model(model, X_train, y_train, X_val, y_val, epochs, batch_size, lr):
    """
    Train a tinygrad model and return per-epoch metrics.

    Steps:
    1. Create optimizer: Adam(get_parameters(model), lr=lr).
    2. For each epoch:
        a. Shuffle training data (Tensor.randperm or numpy shuffle).
        b. Iterate mini-batches: zero_grad -> forward -> loss -> backward -> step.
        c. Set Tensor.training = False, evaluate on val set.
        d. Append {'epoch', 'train_loss', 'val_loss', 'val_accuracy'} to history.
    3. Return the history list.
    """
    history = []
    # TODO: implement the training loop
    N = X_train.shape[0]
    minibatches = (N + batch_size - 1)//batch_size

    opt = Adam(get_parameters(model), lr=lr)
    for epoch in range(epochs):
        inds = Tensor.randperm(N)
        Tensor.training = True
        train_loss = 0.0

        for i in range(minibatches):
           x_batch = X_train[inds[i*batch_size:(i+1)*batch_size]]
           y_batch = y_train[inds[i*batch_size:(i+1)*batch_size]]

           opt.zero_grad()
           logits = model(x_batch)
           loss = logits.sparse_categorical_crossentropy(y_batch)

           loss.backward()
           opt.step()

           train_loss += loss.item() * x_batch.shape[0]

        train_loss /= N

        Tensor.training = False
        logits = model(X_val)
        val_loss = logits.sparse_categorical_crossentropy(y_val).item()
        preds = Tensor.argmax(logits, axis=-1)
        val_acc = (preds == y_val).mean().item()

        history.append(dict(epoch=epoch+1, train_loss=train_loss, val_loss=val_loss, val_accuracy=val_acc))

    return history
