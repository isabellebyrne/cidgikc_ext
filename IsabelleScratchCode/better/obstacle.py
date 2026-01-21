import numpy as np

class Obstacle:
    def __init__(self, center: np.ndarray, radius: float):
        self.center = center
        self.radius = radius