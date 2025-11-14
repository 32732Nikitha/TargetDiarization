import numpy as np
from sklearn.metrics.pairwise import cosine_similarity


class TargetMatcher:
    def __init__(self, threshold=0.60):
        self.threshold = threshold

    def is_target(self, segment_emb, target_emb):
        sim = cosine_similarity([segment_emb], [target_emb])[0][0]
        return sim, sim >= self.threshold
