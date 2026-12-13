def shadow(arrow, direction):
    # arrow, direction: [across, up], e.g. [3, 4] and [1, 0]
    # return how far the arrow's shadow reaches along the direction
    # (negative if it falls backward)
    arrow_len = sum([a**2 for a in arrow])**0.5
    direction_len = sum([d**2 for d in direction])**0.5
    arrow_dir = [a/arrow_len for a in arrow]
    unit_dir = [d/direction_len for d in direction]

    return sum([a * d for a, d in zip(arrow_dir, unit_dir)]) * arrow_len
