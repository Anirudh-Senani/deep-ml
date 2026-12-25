import numpy as np

def slerp(q0, q1, t):
    # q0, q1: lists of 4 numbers [w, x, y, z]
    # t: float in [0, 1]
    # return: list of 4 floats
    q0 = np.asarray(q0)
    q1 = np.asarray(q1)

    cos_t = (q0 * q1).sum()
    if cos_t < 0:
        q1 = -q1
        cos_t = (q0 * q1).sum()

    theta = np.arccos(cos_t)

    if np.isclose(cos_t, 1.0):
        inp = q0 + t * (q1 - q0)
    else:
        inp = np.sin((1-t)*theta)/np.sin(theta) * q0 + np.sin(t*theta)/np.sin(theta) * q1

    return inp.tolist()
