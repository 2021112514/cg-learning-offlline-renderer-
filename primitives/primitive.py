from device import np, Array
from typing import Tuple, Any
from ray import Ray
from common import Transform, world_transform, normalize, expand0, expand1
from utils import AABB


class Primitive:
    def __init__(
        self,
        transform: Transform,
        corners: Array
    ):
        self.corners = corners
        self.o2w, self.w2o = world_transform(transform.position, transform.rotation, transform.scale)
        self.det_w = transform.scale[0] * transform.scale[1] * transform.scale[2] if isinstance(transform.scale, tuple) else transform.scale ** 3
        self.scene_object: Any = None
        self.aabb: AABB

    def intersect(self, ray: Ray) -> Tuple[Array, Array, Array, Array, Array]:
        """
        Returns:
            t(Array): [N]，交点与摄像机的距离，若无交点则为np.inf
            pos(Array): [3, N]，交点位置，若无交点则为[np.inf, np.inf, np.inf]
            n(Array): [3, N]，法线
            uv(Array): [2, N]，uv坐标
            tangent(Array): [3, N]，切向量
        """
        direction_o_unorm = (self.w2o @ expand0(ray.direction))[:3, :]
        # 摄像机每条光线方向向量变换后的长度，[N]
        norm = np.sqrt((direction_o_unorm ** 2).sum(axis=0))
        direction_o = direction_o_unorm / norm

        # [3, N]
        source = np.broadcast_to(ray.pos, ray.direction.shape)
        source_pos_o = (self.w2o @ expand1(source))[:3, :]

        # 世界坐标下相机到近裁剪平面每个点的距离 变换为 物体坐标下相机到近裁剪平面每个点的距离
        # 注：共线的向量在坐标变换前后的长度之比不变，因为坐标变换是线性变换
        min_t = ray.min_t * norm
        max_t = ray.max_t * norm
        t, pos, n, uv, tangent = self._intersect(direction_o, source_pos_o, min_t, max_t)
        not_inf = t < np.inf
        # 将物体坐标系下相机到交点的距离变换为世界坐标系下相机到交点的距离
        t[not_inf] = t[not_inf] / norm[not_inf]
        pos[:, not_inf] = (self.o2w @ expand1(pos[:, not_inf]))[:3, :]

        # 注意：法线不能直接使用o2w变换，因为缩放矩阵的对角元不同时会使原本正交的向量在变换后变得不正交
        # 物体坐标系中的法向量n'与u正交：(n')^Tu=0，世界坐标系中的n应满足n^T o2w u=0
        # 故n^T o2w = k (n')^T，不妨令k=1，则n=((o2w)^{-1})^T n'=(w2o)^T n'
        # 实际上，若缩放矩阵对角元不同，则两坐标系下同一点处的法向量不同
        n[:, not_inf] = normalize((self.w2o.T @ expand0(n[:, not_inf]))[:3, :])
        tangent = normalize((self.o2w @ expand0(tangent))[:3, :])
        return t, pos, n, uv, tangent

    def intersect_shadow_ray(self, ray: Ray) -> Array:
        direction_o_unorm = (self.w2o @ expand0(ray.direction))[:3, :]
        # 摄像机每条光线方向向量变换后的长度，[N]
        norm = np.sqrt((direction_o_unorm ** 2).sum(axis=0))
        direction_o = direction_o_unorm / norm

        # [3, N]
        source = np.broadcast_to(ray.pos, ray.direction.shape)
        source_pos_o = (self.w2o @ expand1(source))[:3, :]

        # 世界坐标下相机到近裁剪平面每个点的距离 变换为 物体坐标下相机到近裁剪平面每个点的距离
        # 注：共线的向量在坐标变换前后的长度之比不变，因为坐标变换是线性变换
        min_t = ray.min_t * norm
        max_t = ray.max_t * norm
        t_o = self._intersect_shadow_ray(direction_o, source_pos_o, min_t, max_t)
        not_inf = t_o < np.inf
        # 将物体坐标系下相机到交点的距离变换为世界坐标系下相机到交点的距离
        t_o[not_inf] = t_o[not_inf] / norm[not_inf]
        return t_o

    def _intersect(self, direction: Array, source: Array, min_t: Array, max_t: Array) -> Tuple[Array, Array, Array, Array, Array]:
        """
        Args:
            direction(Array): [3, N]，**物体坐标系下**光线的方向向量
            source(Array): [3, N]，**物体坐标系下**光线起点的位置
            min_t(Array): [N]，**物体坐标系下**直线与物体交点的最小距离，小于该距离说明交点在近裁剪平面前方
            max_t(Array)：[N]，**物体坐标系下**直线与物体交点的最大距离，大于该距离说明交点在近裁剪平面后方
        Returns:
            t(Array): [N]，**物体坐标系下**交点与光线起点的距离，若无交点则为np.inf
            pos(Array): [3, N]，**物体坐标系下**交点位置，若无交点则为[np.inf, np.inf, np.inf]
            n(Array): [3, N]，**物体坐标系下**交点法线（可以不归一化，由intersect归一化）
            uv(Array): [2, N]，uv坐标
            tangent(Array): [3, N]，**物体坐标系下**的切向量
        """
        raise NotImplementedError()

    def _intersect_shadow_ray(self, direction: Array, source: Array, min_t: Array, max_t: Array) -> Array:
        raise NotImplementedError()

    def sample(self, n: int) -> Tuple[Array, Array, Array]:
        """
        均匀采样图元表面的点
        Args:
            n(int): 采样点数量
        Returns:
            position(Array): [3, n]，采样点位置
            normal(Array): [3, n]，采样点处的法线
            pdf(Array): [n]，概率密度
        """
        position, normal, pdf = self._sample(n)
        position_global = (self.o2w @ expand1(position))[:3, :]
        w_T_inv_normal = (self.w2o.T @ expand0(normalize(normal)))[:3, :]
        normal_global = normalize(w_T_inv_normal)
        # 坐标系转换导致的PDF变化
        # 推导见/notes/pdf_coordinate_transform.md，借助了deepseek
        pdf_global = pdf / (abs(self.det_w) * np.sqrt(np.sum(w_T_inv_normal ** 2, axis=0)))
        return position_global, normal_global, pdf_global

    def _sample(self, n: int) -> Tuple[Array, Array, Array]:
        raise NotImplementedError()

    def __setattr__(self, name: str, value: Any) -> None:
        object.__setattr__(self, name, value)
        if name in ['o2w', 'w2o']:
            # AABB的近似求解：取包含图元的凸包，变换到世界坐标系下求近似AABB
            # （椭球、椭圆）精确的AABB可用Lagrange乘数法求解等式约束最优化问题得到，推导太复杂这里暂不考虑
            c = (self.o2w @ expand1(self.corners))[:3, :]
            self.aabb = AABB(np.min(c, axis=-1), np.max(c, axis=-1))