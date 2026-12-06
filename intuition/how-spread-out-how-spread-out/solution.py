def spread(values):
    # values: a list of numbers
    # return how spread out they are (0 if all the same)
    mean = sum(values)/len(values)
    var = sum([(x - mean)**2 for x in values])/len(values)
    std = var**0.5

    return std
