from __future__ import annotations
from typing import List, Tuple, TYPE_CHECKING
from .aabb import AABB
from device import np, Array, EPSILON
if TYPE_CHECKING:
    from ray import Ray
    from primitives import Primitive
    from scene import Scene


class Octree:
    def __init__(self, scene: Scene, max_depth):
        self.root = OctreeNode(scene.aabb, max_depth)
        for scene_object in scene.scene_objects:
            for primitive in scene_object.primitives:
                self.root.add_primitive(primitive)

    def intersect(self, ray: Ray) -> Tuple[Array, Array, Array, Array, Array, Array]:
        """
        Returns:
            t(Array): [N]，交点距射线原点的距离
            pos(Array): [3, N]，交点坐标
            n(Array): [3, N]，交点法线
            uv(Array): [2, N]，uv坐标
            tangent(Array): [3, N]，切向量
            object_index(Array): [N]，与射线最先相交的`SceneObject`的索引，用于获取交点材质
        """
        N = ray.direction.shape[-1]
        t = np.full(N, np.inf, dtype=np.float32)
        pos = np.full((3, N), np.inf, dtype=np.float32)
        n = np.full((3, N), np.inf, dtype=np.float32)
        uv = np.zeros((2, N), dtype=np.float32)
        tangent = np.zeros((3, N), dtype=np.float32)
        object_index = np.full(N, -1, dtype=np.int32)
        contain = self.root.contains(ray)
        index = np.arange(N)[contain]
        ray = ray[contain]
        self.root.intersect(ray, index, t, pos, n, uv, tangent, object_index)
        return t, pos, n, uv, tangent, object_index

    def intersect_shadow_ray(self, ray: Ray) -> Array:
        N = ray.direction.shape[-1]
        t = np.full(N, np.inf, dtype=np.float32)
        contain = self.root.contains(ray)
        index = np.arange(N)[contain]
        ray = ray[contain]
        self.root.intersect_shadow_ray(ray, index, t)
        return t

class OctreeNode:
    def __init__(self, aabb: AABB, max_depth: int, depth: int = 1):
        self.aabb = aabb
        self.children: List[OctreeNode | None] = [None] * 8
        self.primitives: List[Primitive] = []
        self.max_depth = max_depth
        self.depth = depth

    def add_primitive(self, primitive: Primitive):
        if self.depth < self.max_depth and len(self.primitives) >= 16:
            for i in range(8):
                aabb = self.aabb[i]
                if primitive.aabb in aabb:
                    if self.children[i] is None:
                        self.children[i] = OctreeNode(aabb, self.max_depth, self.depth + 1)
                    self.children[i].add_primitive(primitive) # type: ignore
                    return
        self.primitives.append(primitive)

    def intersect(self, ray: Ray, index: Array, t: Array, pos: Array, n: Array, uv: Array, tangent: Array, object_index: Array):
        for primitive in self.primitives:
            t_, pos_, n_, uv_, tangent_ = primitive.intersect(ray)
            obj_index = primitive.scene_object.index
            closer = t_ < t[index]
            index_closer = index[closer]
            t[index_closer] = t_[closer]
            pos[:, index_closer] = pos_[:, closer]
            n[:, index_closer] = n_[:, closer]
            uv[:, index_closer] = uv_[:, closer]
            tangent[:, index_closer] = tangent_[:, closer]
            object_index[index_closer] = obj_index
        for child in self.children:
            if child is not None:
                contain = child.contains(ray)
                child_index = index[contain]
                if child_index.shape[0] > 0:
                    child.intersect(ray[contain], child_index, t, pos, n, uv, tangent, object_index)

    def intersect_shadow_ray(self, ray: Ray, index: Array, t: Array):
            for primitive in self.primitives:
                t_ = primitive.intersect_shadow_ray(ray)
                t[index] = np.minimum(t[index], t_)
            for child in self.children:
                if child is not None:
                    contain = child.contains(ray)
                    child_index = index[contain]
                    if child_index.shape[0] > 0:
                        child.intersect_shadow_ray(ray[contain], child_index, t)

    def contains(self, ray: Ray) -> Array:
        min_t = ray.min_t.copy()
        max_t = ray.max_t.copy()
        for i in range(3):
            not_parallel = np.abs(ray.direction[i]) >= EPSILON
            pos = ray.pos[i, not_parallel] if ray.pos.shape[1] > 1 else ray.pos[i]
            t0 = (self.aabb.min[i] - pos) / ray.direction[i, not_parallel]
            t1 = (self.aabb.max[i] - pos) / ray.direction[i, not_parallel]
            min_t[not_parallel] = np.maximum(min_t[not_parallel], np.minimum(t0, t1))
            max_t[not_parallel] = np.minimum(max_t[not_parallel], np.maximum(t0, t1))
        return min_t < max_t