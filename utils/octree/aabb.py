from device import np, Array

class AABB:
    def __init__(self, min: Array, max: Array):
        self.min = min
        self.max = max

    def __or__(self, other: 'AABB') -> 'AABB':
        return AABB(np.minimum(self.min, other.min), np.maximum(self.max, other.max))

    def __getitem__(self, idx: int) -> 'AABB':
        d = (self.max - self.min) * 0.5
        index = [(idx >> i) & 1 for i in range(3)]
        min = self.min + d * np.array(index, dtype=np.float32)
        return AABB(min, min + d)

    def __contains__(self, item: 'AABB'):
        return np.all(np.logical_and(self.min <= item.min, self.max >= item.max))
