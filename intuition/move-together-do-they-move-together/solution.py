def together(xs, ys):
    # xs, ys: two lists of the same length, e.g. hours studied and test scores
    # return one number: how much they move together
    x_mean = sum(xs)/len(xs)
    y_mean = sum(ys)/len(ys)

    std_x = (sum([(x - x_mean)**2 for x in xs])/len(xs))**0.5
    std_y = (sum([(y - y_mean)**2 for y in ys])/len(ys))**0.5

    unit_x_diff = [(x - x_mean)/std_x for x in xs]
    unit_y_diff = [(y - y_mean)/std_y for y in ys]

    covar = sum([xu*yu for xu, yu in zip(unit_x_diff, unit_y_diff)])/len(xs)
    return covar
