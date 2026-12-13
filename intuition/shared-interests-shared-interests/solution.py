def overlap(likes_a, likes_b):
    # likes_a, likes_b: what each person is into, e.g. ["chess", "jazz"]
    # return how much their interests overlap: 0 = nothing, 1 = identical
    set_a = set(likes_a)
    set_b = set(likes_b)
    intersection = set_a & set_b
    union = set_a | set_b

    return len(intersection)/len(union)
