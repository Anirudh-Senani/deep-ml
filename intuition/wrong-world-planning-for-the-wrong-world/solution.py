import math

def wasted(true_chances, planned_chances):
    # true_chances: how often each outcome really happens
    # planned_chances: the chances you set your questions up for
    # return the extra yes/no questions per outcome, on average
    surprise = 0.0
    for tc, pc in zip(true_chances, planned_chances):
        surprise += tc * (math.log2(1/tc) - math.log2(1/pc))

    return -surprise
