def average_growth(factors):
    # factors: one per year, e.g. [1.5, 0.5] is +50% then -50%
    # return one yearly factor that stands for all the years
    avg_growth = 1.0
    for f in factors:
        avg_growth *= f

    return avg_growth**(1/len(factors))
