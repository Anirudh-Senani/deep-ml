def average_speed(speeds):
    # speeds: one per leg, in km/h; every leg is the same distance
    # return one speed for the whole trip
    total_time = sum([1/s for s in speeds])
    avg_speed = len(speeds)/total_time

    return avg_speed
