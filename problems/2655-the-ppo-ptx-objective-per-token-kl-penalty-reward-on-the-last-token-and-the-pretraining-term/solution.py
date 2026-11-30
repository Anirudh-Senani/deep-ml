import numpy as np


def token_rewards(score, logp_rl, logp_sft, beta=0.02):
    """Per-token rewards: KL penalty at every token, the RM score on the last one."""
    logp_rl = np.asarray(logp_rl)
    logp_sft = np.asarray(logp_sft)

    rewards = np.round(-beta * (logp_rl - logp_sft), 6).tolist()
    rewards[-1] += score

    return rewards


def ppo_ptx_objective(scores, logp_rl, logp_sft, pretrain_logp, beta=0.02, gamma=27.8):
    """KL-penalized reward term, pretraining log-likelihood term, and the combined objective."""
    scores = np.asarray(scores)

    log_ratio = [(np.asarray(logp_rle) - np.asarray(logp_sfte)).sum() for logp_rle, logp_sfte in zip(logp_rl, logp_sft)]
    log_ratio = np.asarray(log_ratio)
    mean_log_ratio = float(log_ratio.mean())
    rl_term = float((scores - beta * log_ratio).mean())

    ptx_term = 0.0
    if len(pretrain_logp) > 0:
        ptx_term = sum(sum(pretrain_logpe) for pretrain_logpe in pretrain_logp)/len(pretrain_logp)

    objective = rl_term + gamma * ptx_term
    return dict(
        mean_log_ratio=round(mean_log_ratio, 4),
        rl_term=round(rl_term, 4),
        ptx_term=round(ptx_term, 4),
        objective=round(objective, 4)
    )


def rlhf_settings(iteration, n_episodes=256000):
    """InstructGPT's RLHF settings, with the warmed-up learning-rate scale for this iteration."""
    batch = 512
    minibatch = 64
    minibatches = batch//minibatch
    inner_epochs = 1
    iterations = n_episodes//batch
    gradient_steps = iterations * minibatches * inner_epochs

    lr_scale = round(0.1 + 0.9 * iteration/10, 10) if iteration < 10 else 1.0

    return dict(
        batch=batch,
        minibatch=minibatch,
        minibatches=minibatches,
        inner_epochs=inner_epochs,
        iterations=iterations,
        gradient_steps=gradient_steps,
        beta=0.02,
        gamma=27.8,
        clip=0.2,
        ema_decay=0.992,
        pretrain_per_minibatch=8*minibatch,
        pretrain_total=8*n_episodes,
        lr_scale=lr_scale
    )


def ema_update(ema, params, decay=0.992):
    """One update of the exponential moving average of the weights."""
    ema = np.asarray(ema)
    params = np.asarray(params)
    return np.round(decay * ema + (1 - decay) * params, 6).tolist()
