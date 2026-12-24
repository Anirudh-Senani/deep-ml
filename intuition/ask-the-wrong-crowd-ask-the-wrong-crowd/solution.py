def estimate(ratings, asked_chances, wanted_chances):
    # ratings[i]: what the i-th person you asked said (1 to 10)
    # asked_chances[i]: how common their kind is in the crowd you asked
    # wanted_chances[i]: how common their kind is in the crowd you want
    # return the average rating you'd expect in the crowd you want
    weights = [pi / qi for pi, qi in zip(wanted_chances, asked_chances)]
    
    return sum(ri * wi for ri, wi in zip(ratings, weights)) / len(ratings)
