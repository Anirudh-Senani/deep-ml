import numpy as np

def qb_route(scores, beta, k):
    # return (idx, beta_local)
    T, N = scores.shape
    idx = np.argsort(beta[None, :] - scores, axis=-1)[:, :k+1]
    at = (scores - beta[None, :])[np.arange(T), idx[:, k]]
    idx = idx[:, :k]

    if (T * k) % N:
        raise ValueError("T * k must be a multiple of N")

    C = (T * k)//N
    beta_local = np.argsort((at[:, None] - scores), axis=0)[C]
    beta_local = (scores - at[:, None]).T[np.arange(N), beta_local]

    return idx, beta_local


def qb_train(steps, k, ema=0.0):
    # return {"global_maxvio": [...], "micro_maxvio": [...], "beta": [...]}
    _, N = steps[0][0].shape
    beta = np.zeros((N,))

    global_maxvio = []
    micro_maxvio = []
    for global_batch in steps:
        micro_batch_maxvio = []
        micro_batch_betas = []

        global_counts = np.zeros(N)
        global_tokens = 0

        for micro_batch in global_batch:
            T, N = micro_batch.shape
            idx, beta_local = qb_route(micro_batch, beta, k)
            micro_batch_betas.append(beta_local)
            c_bar = (T * k)//N
            counts = np.bincount(idx.reshape(-1), minlength=N)
            micro_batch_maxvio.append(counts.max()/c_bar - 1)

            global_counts += counts
            global_tokens += T

        g_bar = (global_tokens * k)/N

        micro_maxvio.append(round(float(np.mean(micro_batch_maxvio)), 4))
        global_maxvio.append(round(float(global_counts.max()/g_bar - 1), 4))

        beta_bar = np.asarray(micro_batch_betas).mean(axis=0)
        beta = ema * beta + (1-ema) * beta_bar
        beta -= beta.mean()

    return dict(
        global_maxvio=global_maxvio,
        micro_maxvio=micro_maxvio,
        beta=np.round(beta, 4).tolist()
    )
