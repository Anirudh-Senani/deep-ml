def step_time(work, bytes_moved, compute_speed, memory_speed):
    # work: operations this step needs
    # bytes_moved: bytes it needs to move in and out of memory
    # compute_speed: operations the chip does per second
    # memory_speed: bytes the chip moves per second, at the same time as the math
    # return how many seconds the step takes
    math_ms = work/compute_speed
    memory_ms = bytes_moved/memory_speed

    return max(math_ms, memory_ms)
