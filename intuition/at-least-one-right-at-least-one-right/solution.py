def pass_at_k(tries, correct, k):
    # tries: how many answers the model wrote
    # correct: how many of them are right
    # k: how many different answers you pick at random
    # return the chance at least one of your k is right
    if tries - correct < k:
        return 1

    numer = 1
    denom = 1
    for i in range(k):
        if tries - correct - i > 1:
            numer *= tries - correct - i
        if tries - i > 1:
            denom *= tries - i

    return 1 - numer/denom
