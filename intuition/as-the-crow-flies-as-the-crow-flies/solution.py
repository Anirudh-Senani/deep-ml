def distance(a, b):
    # a, b: points as lists, e.g. [0, 0] and [3, 4]
    # return how far apart they are
    return (sum([(ai - bi)**2 for ai, bi in zip(a, b)]))**0.5
