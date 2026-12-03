import xml.sax
from device import np, Array
from typing import List, Tuple, Optional
from .scene_object import SceneObject
from materials import *
from ray import Ray, PerspectiveCamera
from lights import Light
from materials import Specular, DielectricSpecular
from utils import AABB
from parser import tag, XMLHandler


@tag()
class Scene:
    def __init__(
        self,
        scene_objects: List[SceneObject],
        camera: PerspectiveCamera,
        materials: List[Material],
        lights: Optional[List[Light]] = None
    ):
        self.scene_objects = scene_objects
        self.lights = lights if lights is not None else []
        from lights import AreaLight
        for i, obj in enumerate(self.scene_objects):
            obj.index = i
            if obj.emissive[0] > 0 or obj.emissive[1] > 0 or obj.emissive[2] > 0:
                self.lights.append(AreaLight(obj))
        self.camera = camera
        self.materials = materials
        material_map = {
            m.name: i for i, m in enumerate(self.materials)
        }
        material_is_specular = [isinstance(m, Specular) for m in materials]
        material_is_refractable = [isinstance(m, DielectricSpecular) for m in materials]
        self.object_material_index_map = np.array([material_map[obj.material] for obj in self.scene_objects], dtype=np.int32)
        self.object_is_specular = np.array([material_is_specular[material_map[obj.material]] for obj in self.scene_objects], dtype=bool)
        self.object_is_refractable = np.array([material_is_refractable[material_map[obj.material]] for obj in self.scene_objects], dtype=bool)
        self.octree = None
        from run import settings
        if settings.render.intersection_test_method == 'octree':
            from utils import Octree
            self.octree = Octree(self, settings.render.octree_depth)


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
        if self.octree is not None:
            return self.octree.intersect(ray)
        N = ray.direction.shape[-1]
        old_t = np.full(N, np.inf, dtype=np.float32)
        old_pos = np.full((3, N), np.inf, dtype=np.float32)
        old_n = np.full((3, N), np.inf, dtype=np.float32)
        old_uv = np.zeros((2, N), dtype=np.float32)
        old_tangent = np.zeros((3, N), dtype=np.float32)
        object_index = np.full(N, -1, dtype=np.int32)
        for i, object in enumerate(self.scene_objects):
            t, pos, n, uv, tangent = object.intersect(ray)
            closer = t < old_t
            object_index[closer] = i
            old_t = np.where(closer, t, old_t)
            old_pos = np.where(closer, pos, old_pos)
            old_n = np.where(closer, n, old_n)
            old_uv = np.where(closer, uv, old_uv)
            old_tangent = np.where(closer, tangent, old_tangent)
        return old_t, old_pos, old_n, old_uv, old_tangent, object_index

    def intersect_shadow_ray(self, ray: Ray) -> Array:
        if self.octree is not None:
            return self.octree.intersect_shadow_ray(ray)
        N = ray.direction.shape[-1]
        old_t = np.full(N, np.inf, dtype=np.float32)
        for object in self.scene_objects:
            t = object.intersect_shadow_ray(ray)
            old_t = np.minimum(t, old_t)
        return old_t

    @classmethod
    def from_xml(cls, path: str) -> 'Scene':
        parser = xml.sax.make_parser()
        handler = XMLHandler()
        parser.setContentHandler(handler)
        parser.parse(path)
        return handler.root

    @property
    def aabb(self) -> AABB:
        aabb = self.scene_objects[0].aabb
        for i in range(1, len(self.scene_objects)):
            aabb = aabb | self.scene_objects[i].aabb
        return aabb
