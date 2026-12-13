import numpy as np

def oddness(value, readings):
    # value: one reading to judge
    # readings: every sensor's reading, value included
    # return how unusual value is (0 = typical)
    if len(readings)%2:
        median = readings[len(readings)//2]
    else:
        median = (readings[len(readings)//2] + readings[len(readings)//2 + 1])/2

    gaps = sorted([abs(x - median) for x in readings])

    if len(gaps)%2:
        median_gap = gaps[len(gaps)//2]
    else:
        median_gap = (gaps[len(gaps)//2] + gaps[len(gaps)//2 + 1])/2

    return (value - median)/median_gap
