def standout(score, class_scores):
    # score: one student's mark
    # class_scores: every mark in their class, theirs included
    # return how unusual it is: 0 = average, positive = above
    mean = sum(class_scores)/len(class_scores)
    std = (sum([(x - mean)**2 for x in class_scores])/len(class_scores))**0.5

    return (score - mean)/std
