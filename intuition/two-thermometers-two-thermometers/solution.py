def best_guess(readings, wobbles):
    # readings: what each thermometer says, in degrees
    # wobbles: how much each one typically misses by
    # return one best estimate of the temperature
    weights = [1/w**2 for w in wobbles]
    weighted_sum = sum([r*w for r, w in zip(readings, weights)])

    return weighted_sum/sum(weights)
