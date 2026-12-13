def classify(point, known_points, labels):
    # point: a new fruit, [size, redness]
    # known_points: fruits you already know, one [size, redness] each
    # labels: their names, e.g. "apple"
    # return the label of the known fruit it's most like
    px, py = point
    dists = [(rx-px)**2 + (ry-py)**2 for rx, ry in known_points]

    nearest_ind = min(range(len(known_points)), key=lambda x: dists[x])
    return labels[nearest_ind]
