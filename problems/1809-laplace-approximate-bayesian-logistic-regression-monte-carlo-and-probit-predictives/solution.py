import numpy as np

def _sigmoid(a):
    return 1.0 / (1.0 + np.exp(-a))

def laplace_logreg(X, y, prior_var, n_iter=50):
    X = np.asarray(X, float); y = np.asarray(y, float)
    D = X.shape[1]
    w = np.zeros(D)
    P = np.eye(D) / prior_var
    for _ in range(n_iter):
        mu = _sigmoid(X @ w)
        g = X.T @ (mu - y) + P @ w
        H = X.T @ ((mu * (1 - mu))[:, None] * X) + P
        step = np.linalg.solve(H, g)
        w = w - step
        if np.linalg.norm(step) < 1e-12:
            break
    mu = _sigmoid(X @ w)
    H = X.T @ ((mu * (1 - mu))[:, None] * X) + P
    return w, np.linalg.inv(H)

def predictive(X_test, w_map, Sigma, method, n_samples=1000, seed=0):
    X_test = np.asarray(X_test, float)
    m = X_test @ w_map
    if method == "plugin":
        return _sigmoid(m)
    if method == "probit":
        v = np.einsum('nd,de,ne->n', X_test, Sigma, X_test)
        return _sigmoid(m / np.sqrt(1 + np.pi * v / 8))
    if method == "mc":
        rng = np.random.default_rng(seed)
        Z = rng.standard_normal((n_samples, len(w_map)))
        Ws = w_map + Z @ np.linalg.cholesky(Sigma).T
        return _sigmoid(X_test @ Ws.T).mean(axis=1)
    raise ValueError(method)
