import math
from tqdm import tqdm
from typing import Callable, Any, Optional
from device import np, Array, asnumpy, random_float32, EPSILON
from ray import Ray, PerspectiveCamera
from scene import Scene
from settings.settings import Settings
from common import normalize, build_coordinate_system, get_refractor_vector
from materials import DielectricSpecular


class Renderer:
    def __init__(self, scene: Scene, settings: Settings, paint: Optional[Callable[[Array], Any]] = None):
        self.scene = scene
        self.settings = settings
        self.paint = paint
        

    def render(self) -> Array:
        # 按SSAA采样对点进行分片，减少显存压力
        with tqdm(total=self.settings.render.split) as pbar:
            pbar.set_description('Rendering slices')
            color_sum = np.zeros((self.scene.camera.W, self.scene.camera.H, 3), dtype=np.float32)
            camera = self.scene.camera
            color = self._compute_radiance(camera)
            pbar.update(1)
            if camera.sample_times > 0:
                color = color.reshape((3, camera.sample_times, -1)).sum(axis=1)
            color_sum += color.reshape((3, self.scene.camera.H, self.scene.camera.W)).transpose(2, 1, 0)
            result = np.array(
                np.clip((color_sum / camera.sample_times if camera.sample_times > 0 else color_sum) * 255, a_min=0.0, a_max=255.0),
                dtype=np.uint8
            )
            if self.paint is not None:
                self.paint(asnumpy(result))
            max_sampling_times = math.ceil(self.settings.render.ssaa_sampling_times / self.settings.render.split)
            sampling_times_used = max_sampling_times
            position=self.scene.camera.position
            target=self.scene.camera.target
            up=self.scene.camera.up
            fov=self.scene.camera.fov
            near_z=self.scene.camera.near_z
            far_z=self.scene.camera.far_z
            H = self.scene.camera.H
            W = self.scene.camera.W
            del self.scene.camera
            for _ in range(1, self.settings.render.split):
                times = min(self.settings.render.ssaa_sampling_times - sampling_times_used, max_sampling_times)
                camera = PerspectiveCamera(
                    position=position,
                    target=target,
                    up=up,
                    fov=fov,
                    near_z=near_z,
                    far_z=far_z,
                    sample_times=times
                )
                sampling_times_used += times
                color = self._compute_radiance(camera)
                pbar.update(1)
                if camera.sample_times > 0:
                    color = color.reshape((3, camera.sample_times, -1)).sum(axis=1)
                color_sum += color.reshape((3, H, W)).transpose(2, 1, 0)
                result = np.array(np.clip((color_sum / sampling_times_used) * 255, a_min=0.0, a_max=255.0), dtype=np.uint8)
                if self.paint is not None:
                    self.paint(asnumpy(result))
        return result

    def _compute_radiance(self, ray: Ray, depth: int = 0, include_emissive: bool = True) -> Array:
        if ray.direction.shape[-1] == 0:
            return np.zeros_like(ray.direction)
        color = np.zeros_like(ray.direction)
        t, pos, n, uv, tangent, object_index = self.scene.intersect(ray)
        N = t.shape[0]
        idx = np.arange(N, dtype=np.int32)
        not_inf = t < np.inf
        # 自发光
        emissive = None
        if include_emissive:
            emissive = np.zeros_like(color)
            for obj_index in range(len(self.scene.scene_objects)):
                emissive[:, object_index == obj_index] = np.array([self.scene.scene_objects[obj_index].emissive], dtype=np.float32).T
            # 背面不发光
            emissive[:, not_inf] *= np.sum(n[:, not_inf] * ray.direction[:, not_inf], axis=0) < 0
        # 俄罗斯轮盘算法实现路径追踪
        if depth <= self.settings.render.min_reflection_time:
            selected = not_inf
            factor = 1
        else:
            selected = np.logical_and(random_float32(N) <= self.settings.render.reflection_probably, not_inf)
            factor = self.settings.render.reflection_probably
        idx_selected = idx[selected]
        arange_selected = np.arange(idx_selected.shape[0])
        N_selected = idx_selected.shape[0]
        if N_selected == 0:
            return color + emissive if emissive is not None else color
        # 没有被选中的点返回0（而不是直接光照）
        n_selected = n[:, selected]
        pos_selected = pos[:, selected]
        uv_seleced = uv[:, selected]
        # [N_selected, 3, 3]
        coord_transform, coord_transform_inv = build_coordinate_system(n_selected, tangent[:, selected] if tangent is not None else None)
        # 以法线为z轴的坐标系中，出射光线的方向，用于计算BRDF
        wo_local = (coord_transform.transpose((1, 2, 0)) * -ray.direction[None, :, selected]).sum(axis=1) # [3, N_selected]
        min_t = np.array([EPSILON], dtype=np.float32)
        max_t_inf = np.full_like(min_t, np.inf)
        object_index_selected = object_index[selected]
        material_index_selected = self.scene.object_material_index_map[object_index_selected]
        num_material = len(self.scene.materials)
        is_specular = self.scene.object_is_specular[object_index_selected]
        not_specular = np.logical_not(is_specular)
        idx_selected_not_secular = idx_selected[not_specular]
        idx_not_specular_in_selected = arange_selected[not_specular]
        pos_not_specular = pos_selected[:, not_specular]
        material_index_not_specular = material_index_selected[idx_not_specular_in_selected]
        N_not_specular = idx_selected_not_secular.shape[0]
        coord_transform_not_specular = coord_transform[idx_not_specular_in_selected]
        coord_transform_inv_not_specular = coord_transform_not_specular.transpose((0, 2, 1))
        wo_local_not_specular = wo_local[:, idx_not_specular_in_selected]
        uv_not_specular = uv_seleced[:, not_specular]
        uv_specular = uv_seleced[:, is_specular]
        sn_not_specular = n_selected[:, not_specular]
        for light in self.scene.lights:
            radiance, source, max_t, pdf = light.get_radiance(pos_not_specular) # [3, N_not_specular]
            shadow_ray_direction = normalize(source - pos_not_specular)
            shadow_ray = Ray(
                direction=shadow_ray_direction,
                pos=pos_not_specular,
                min_t=np.broadcast_to(min_t, N_not_specular),
                max_t=max_t
            )
            t_ = self.scene.intersect_shadow_ray(shadow_ray)
            not_blocked = t_ == np.inf # [N_not_specular]
            idx_not_blocked = idx_selected_not_secular[not_blocked]
            cos = (sn_not_specular[:, not_blocked] * normalize(source[:, not_blocked] - pos_not_specular[:, not_blocked])).sum(axis=0) # [N_not_blocked]
            # 以法线为z轴的坐标系中，入射光线的方向，用于计算BRDF
            wi_local = (coord_transform_not_specular.transpose((1, 2, 0)) * shadow_ray_direction[None, :, :]).sum(axis=1)
            brdf = np.full((3, int(not_blocked.sum())), 0.0, dtype=np.float32)
            material_index_not_blocked = material_index_not_specular[not_blocked]
            wo_local_not_specular_not_blocked = wo_local_not_specular[:, not_blocked]
            wi_local_not_blcked = wi_local[:, not_blocked]
            uv_not_specular_not_blocked = uv_not_specular[:, not_blocked]
            for material_id in range(num_material):
                material = self.scene.materials[material_id]
                mask = material_index_not_blocked == material_id
                wi_material = wi_local_not_blcked[:, mask]
                brdf[:, mask] = material.brdf(
                    wo_local_not_specular_not_blocked[:, mask],
                    wi_material,
                    uv_not_specular_not_blocked[:, mask]
                )
                if material.normal_map is not None:
                    normal_color = material.normal_map.sample(uv_not_specular_not_blocked[:, mask])
                    shader_normal = normalize(material.bump_scale * (2 * normal_color - 1) +\
                        (1 - material.bump_scale) * np.array([[0], [0], [1]], dtype=np.float32))
                    cos[mask] = np.sum(wi_material * shader_normal, axis=0)
            color[:, idx_not_blocked] += radiance[:, not_blocked] * np.clip(cos, a_min=0.0, a_max=None) * brdf * (pdf[not_blocked] > 0.0) \
                / np.clip(pdf[not_blocked], a_min=EPSILON, a_max=None)
        if depth == self.settings.render.max_reflection_time:
            return color / factor + emissive if emissive is not None else color / factor
        # 间接光照
        color_sum = np.full((3, N_not_specular), 0.0, dtype=np.float32)
        # 非镜面材质，采用 Monte Carlo 积分求解渲染方程
        for _ in range(self.settings.render.monte_carlo_integration_sampling_times):
            wi = np.zeros((3, N_not_specular), dtype=np.float32)
            cos = np.zeros(N_not_specular, dtype=np.float32)
            pdf = np.ones(N_not_specular, dtype=np.float32)
            brdf = np.full((3, N_not_specular), 0.0, dtype=np.float32)
            for material_id in range(num_material):
                material = self.scene.materials[material_id]
                mask = material_index_not_specular == material_id
                if int(np.sum(mask)) > 0:
                    sampled_wi, sampled_pdf = material.sample_wi(wo_local_not_specular[:, mask], uv_not_specular[:, mask])
                    wi[:, mask] = sampled_wi
                    cos[mask] = sampled_wi[-1]
                    pdf[mask] = sampled_pdf
                    brdf[:, mask] = material.brdf(wo_local_not_specular[:, mask], wi[:, mask], uv_not_specular[:, mask])
                    if material.normal_map is not None:
                        normal_color = material.normal_map.sample(uv_not_specular[:, mask])
                        shader_normal = normalize(material.bump_scale * (2 * normal_color - 1) +\
                            (1 - material.bump_scale) * np.array([[0], [0], [1]], dtype=np.float32))
                        cos[mask] = np.sum(sampled_wi * shader_normal, axis=0)
            direction_wi_global = (coord_transform_inv_not_specular.transpose((1, 2, 0)) * wi).sum(axis=1)
            ray = Ray(
                direction=direction_wi_global,
                pos=pos_not_specular,
                min_t=np.broadcast_to(min_t, N_not_specular),
                max_t=np.broadcast_to(max_t_inf, N_not_specular)
            )
            # pdf=0表示采样失败，不应计算其贡献
            # 采样失败一般意味着渲染方程中的max(0, n * wi)=0，主要在对半程向量的采样中出现
            color_ = brdf * self._compute_radiance(ray, depth + 1, include_emissive=False) * np.clip(cos, a_min=0.0, a_max=None) * (pdf > 0.0) \
                / np.clip(pdf, a_min=EPSILON, a_max=None)
            color_sum += color_
        color[:, idx_selected[not_specular]] += color_sum / self.settings.render.monte_carlo_integration_sampling_times
        idx_selected_specular = idx_selected[is_specular]
        N_specular = idx_selected_specular.shape[0]
        # 镜面材质，渲染方程的曲面积分退化为单入射方向
        material_index_specular = material_index_selected[is_specular]
        wi = wo_local[:, is_specular] * np.array([[-1.0], [-1.0], [1.0]], dtype=np.float32)
        cos_theta = np.array(wi[-1, :], dtype=np.float32)
        brdf = np.zeros((3, N_specular), dtype=np.float32)
        wo_local_selected_specular = wo_local[:, is_specular]
        coord_transform_inv_specular = coord_transform_inv[is_specular]
        for material_id in range(num_material):
            material = self.scene.materials[material_id]
            mask = material_index_specular == material_id
            brdf[:, mask] = material.brdf(wo_local_selected_specular[:, mask], wi[:, mask], uv_specular[:, mask])
            if material.normal_map is not None:
                normal_color = material.normal_map.sample(uv_specular[:, mask])
                shader_normal = normalize(material.bump_scale * (2 * normal_color - 1) +\
                    (1 - material.bump_scale) * np.array([[0], [0], [1]], dtype=np.float32))
                cos_ = np.sum(wi[:, mask] * shader_normal, axis=0)
                cos_theta[mask] = np.where(cos_ * wi[-1, mask] > 0, cos_, 0)
        direction_wi_global = np.sum(coord_transform_inv_specular.transpose((1, 2, 0)) * wi, axis=1)
        ray = Ray(
            direction=direction_wi_global,
            pos=pos_selected[:, is_specular],
            min_t=np.broadcast_to(min_t, N_specular),
            max_t=np.broadcast_to(max_t_inf, N_specular)
        )
        color_ = brdf * self._compute_radiance(ray, depth + 1, include_emissive=True) * np.abs(cos_theta) # 镜面材质无直接光照，所以需要考虑面光源的自发光
        color[:, idx_selected_specular] += color_
        # 折射
        is_refractable = self.scene.object_is_refractable[object_index_selected]
        idx_refractable_in_selected = arange_selected[is_refractable]
        N_refractable = idx_refractable_in_selected.shape[0]
        if N_refractable > 0:
            btdf = np.zeros((3, N_refractable), dtype=np.float32)
            material_index_refractable = material_index_selected[idx_refractable_in_selected]
            wi = wo_local[:, idx_refractable_in_selected]
            arange_refractable = np.arange(material_index_refractable.shape[0])
            not_full_refractor = np.full_like(idx_refractable_in_selected, False, dtype=bool)
            wt_local = np.zeros_like(wi)
            for material_id in range(num_material):
                material = self.scene.materials[material_id]
                mask = arange_refractable[material_index_refractable == material_id]
                if mask.shape[0] > 0:
                    assert isinstance(material, DielectricSpecular)
                    eta = np.where(wi[-1, mask] > 0, 1 / material.eta, material.eta)
                    wt, refractor = get_refractor_vector(wi[:, mask], eta)
                    wt_local[:, mask[refractor]] = wt
                    not_full_refractor[mask[refractor]] = True
                    btdf[:, mask[refractor]] = material.btdf(wi[:, mask[refractor]], wt) # BTDF调用时的参数顺序问题见教程第11讲46分处
            idx_not_full_refractor_in_selected = idx_refractable_in_selected[not_full_refractor]
            wt_global = np.sum(coord_transform_inv[idx_not_full_refractor_in_selected].transpose((1, 2, 0)) * wt_local[:, not_full_refractor], axis=1)
            if idx_not_full_refractor_in_selected.shape[0] > 0:
                ray = Ray(
                    direction=wt_global,
                    pos=pos_selected[:, idx_not_full_refractor_in_selected],
                    min_t=np.broadcast_to(min_t, idx_not_full_refractor_in_selected.shape[0]),
                    max_t=np.broadcast_to(max_t_inf, idx_not_full_refractor_in_selected.shape[0])
                )
                cos_theta = wt_local[:, not_full_refractor][-1, :]
                color_ = btdf[:, not_full_refractor] * self._compute_radiance(ray, depth + 1, True) * np.abs(cos_theta)
                color[:, idx_selected[idx_not_full_refractor_in_selected]] += color_
        return color / factor + emissive if emissive is not None else color / factor
