import numpy as np

def chance_yes(score):
    # score: one number, positive leans yes, negative leans no
    # return the chance of yes
    if score >= 0:
        chance = 1/(1 + float(np.exp(-score)))
    else:
        chance = float(np.exp(score))/(1 + float(np.exp(score)))

    return chance
