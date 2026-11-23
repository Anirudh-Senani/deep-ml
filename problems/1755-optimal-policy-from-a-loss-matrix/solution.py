import numpy as np

def expected_losses(posterior, loss):
    return posterior @ loss


def bayes_policy(posterior, loss):
    exp_loss = expected_losses(posterior, loss)
    return np.argmin(exp_loss, axis=-1)


def covid_table(prevalence, sens, spec, drug_cost, qaly_young=60.0, qaly_old=10.0):
    ppv = (sens * prevalence)/(sens * prevalence + (1-spec) * (1-prevalence))
    npv = (spec * (1-prevalence))/((1-sens) * prevalence + spec * (1-prevalence))
    npv = 1 - npv

    test = [0, 0, 1, 1]
    age = [0, 1, 0, 1]
    posterior = np.array([npv, npv, ppv, ppv])
    loss = np.array([qaly_young, qaly_old, qaly_young, qaly_old])

    cost_nothing = posterior * loss
    actions = (cost_nothing > drug_cost).astype(int).tolist()

    return list(zip(*[test, age, posterior.tolist(), cost_nothing.tolist(), [drug_cost]*4, actions]))
