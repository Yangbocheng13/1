"""
拼图求解  纯 numpy 实现

不依赖 shapely。嵌入式平台上少一个二进制依赖就少一份麻烦,
重叠面积改用栅格近似, 只在两个多边形包围盒的交集上打格子, 精度对剪枝完全够用。

核心思路
    碎片正面有图案不能翻面, 因此只允许旋转平移。
    两片相邻时必有一条边贴合, 一旦确定哪两条边贴合, 刚体变换就唯一确定,
    于是问题变成一棵很浅的搜索树。
"""

from __future__ import annotations

import math
import time as _time
from dataclasses import dataclass, field

import numpy as np

# 有 OpenCV 就用它的凸包与最小外接矩形, C++ 实现比纯 numpy 快一个数量级。
# 没有也能跑, 只是慢一些。求解器本身不强依赖 OpenCV。
try:
    import cv2 as _cv
except ImportError:
    _cv = None

EPS = 1e-9


# ---------------------------------------------------------------------------
# 基础几何
# ---------------------------------------------------------------------------


def signed_area(p: np.ndarray) -> float:
    x, y = p[:, 0], p[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def area_of(p: np.ndarray) -> float:
    return abs(signed_area(p))


def to_ccw(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    return p[::-1].copy() if signed_area(p) < 0 else p.copy()


def centroid(p: np.ndarray) -> np.ndarray:
    a = signed_area(p)
    if abs(a) < EPS:
        return p.mean(axis=0)
    x, y = p[:, 0], p[:, 1]
    xn, yn = np.roll(x, -1), np.roll(y, -1)
    f = x * yn - xn * y
    return np.array([np.dot(x + xn, f), np.dot(y + yn, f)]) / (6 * a)


def edge_lens(p: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.roll(p, -1, axis=0) - p, axis=1)


def points_in_poly(q: np.ndarray, p: np.ndarray, p2: np.ndarray = None) -> np.ndarray:
    """
    射线法批量点在多边形内判定。

    p2 是 p 循环左移一位的结果, 外部预先算好可以省掉热点里的 np.roll。
    实测这个函数会被调用十几万次, np.roll 单独就能吃掉三分之一的时间。
    """
    if q.ndim == 1:
        q = q.reshape(1, 2)
    if p2 is None:
        p2 = np.roll(p, -1, axis=0)
    x = q[:, 0:1]
    y = q[:, 1:2]
    ys = p[None, :, 1]
    ys2 = p2[None, :, 1]
    cond = (ys > y) != (ys2 > y)
    den = ys2 - ys
    # cond 为假的位置结果不参与判定, 直接把分母换成 1 避免除零, 比 errstate 便宜
    t = (y - ys) / np.where(den == 0.0, 1.0, den)
    xint = p[None, :, 0] + t * (p2[None, :, 0] - p[None, :, 0])
    return (np.count_nonzero(cond & (x < xint), axis=1) & 1).astype(bool)


def convex_hull(pts: np.ndarray) -> np.ndarray:
    if _cv is not None:
        q = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        if len(q) < 3:
            return np.asarray(pts, dtype=float)
        return _cv.convexHull(q).reshape(-1, 2).astype(float)
    p = np.unique(np.round(np.asarray(pts, dtype=float), 9), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def build(seq):
        out = []
        for q in seq:
            while len(out) >= 2:
                o, a = out[-2], out[-1]
                if (a[0] - o[0]) * (q[1] - o[1]) - (a[1] - o[1]) * (q[0] - o[0]) > 1e-12:
                    break
                out.pop()
            out.append(q)
        return out

    lo, hi = build(p), build(p[::-1])
    return np.asarray(lo[:-1] + hi[:-1], dtype=float)


def min_area_rect(pts: np.ndarray):
    """最小面积外接矩形。旋转卡壳定理保证最优方向必与某条凸包边平行"""
    if _cv is not None:
        q = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        if len(q) >= 3:
            (cx, cy), (w, h), ang = _cv.minAreaRect(q)
            box = _cv.boxPoints(((cx, cy), (w, h), ang)).astype(float)
            return float(w * h), float(max(w, h)), float(min(w, h)), box
    h = convex_hull(pts)
    if len(h) < 3:
        return 0.0, 0.0, 0.0, None
    e = np.roll(h, -1, axis=0) - h
    ln = np.linalg.norm(e, axis=1)
    keep = ln > EPS
    if not keep.any():
        return 0.0, 0.0, 0.0, None
    u = e[keep] / ln[keep, None]
    v = np.stack([-u[:, 1], u[:, 0]], axis=1)
    pu, pv = h @ u.T, h @ v.T
    a = pu.max(axis=0) - pu.min(axis=0)
    b = pv.max(axis=0) - pv.min(axis=0)
    areas = a * b
    k = int(np.argmin(areas))
    uk, vk = u[k], v[k]
    u0, u1 = pu[:, k].min(), pu[:, k].max()
    v0, v1 = pv[:, k].min(), pv[:, k].max()
    corners = np.array([u0 * uk + v0 * vk, u1 * uk + v0 * vk,
                        u1 * uk + v1 * vk, u0 * uk + v1 * vk])
    return float(areas[k]), float(max(a[k], b[k])), float(min(a[k], b[k])), corners


def overlap_area(p: np.ndarray, q: np.ndarray, cell: float = 0.7) -> float:
    """栅格近似的多边形重叠面积。只在两者包围盒交集上打格子"""
    x0 = max(p[:, 0].min(), q[:, 0].min())
    x1 = min(p[:, 0].max(), q[:, 0].max())
    y0 = max(p[:, 1].min(), q[:, 1].min())
    y1 = min(p[:, 1].max(), q[:, 1].max())
    if x1 <= x0 or y1 <= y0:
        return 0.0
    nx = max(1, int(math.ceil((x1 - x0) / cell)))
    ny = max(1, int(math.ceil((y1 - y0) / cell)))
    cap = 4000 if cell >= 1.2 else 60000
    if nx * ny > cap:
        s = math.sqrt(nx * ny / float(cap))
        nx, ny = max(1, int(nx / s)), max(1, int(ny / s))
    xs = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    ys = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    gx, gy = np.meshgrid(xs, ys)
    g = np.stack([gx.ravel(), gy.ravel()], axis=1)
    both = points_in_poly(g, p) & points_in_poly(g, q)
    return (x1 - x0) * (y1 - y0) * float(both.mean())


def interior_probes(p: np.ndarray) -> np.ndarray:
    """
    片内若干采样点, 用于快速否决明显重叠的候选位姿。
    先用十几个点判交, 绝大多数错误候选在这里就被剪掉,
    只有通过的才去算精确重叠面积。少了这一步会慢两三个数量级。
    """
    c = p.mean(axis=0)
    mids = (p + np.roll(p, -1, axis=0)) * 0.5
    cand = [c]
    for f in (0.45, 0.75):
        cand += list(c + (p - c) * f)
        cand += list(c + (mids - c) * f)
    arr = np.asarray(cand, dtype=float)
    ok = points_in_poly(arr, p)
    return arr[ok] if ok.any() else c.reshape(1, 2)


def _pip(px, py, poly):
    """标量版点在多边形内。poly 为 [(x,y), ...]"""
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = poly[i]
        xj, yj = poly[j]
        if (yi > py) != (yj > py):
            if px < (xj - xi) * (py - yi) / (yj - yi) + xi:
                inside = not inside
        j = i
    return inside


def any_in(pts, poly) -> bool:
    """
    任一点落在多边形内即返回。

    这里刻意不用 numpy。顶点只有几个、探针十几个, numpy 单次调用几十微秒的开销
    完全盖过计算本身, 而纯 Python 循环还能提前退出。
    实测这一处改动把求解耗时压掉了一大半。
    """
    for p in pts:
        if _pip(p[0], p[1], poly):
            return True
    return False


# ---------------------------------------------------------------------------
# 位姿与边贴合
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Pose:
    th: float = 0.0
    tx: float = 0.0
    ty: float = 0.0

    def apply(self, p: np.ndarray) -> np.ndarray:
        c, s = math.cos(self.th), math.sin(self.th)
        R = np.array([[c, -s], [s, c]])
        return np.atleast_2d(p) @ R.T + np.array([self.tx, self.ty])

    @property
    def deg(self) -> float:
        return (math.degrees(self.th) + 180.0) % 360.0 - 180.0


def mate_transforms(a, b, c, d, len_tol: float) -> list[Pose]:
    """
    已放置片的边 a->b 与待放片本体边 c->d 贴合。
    两片都是逆时针, 贴合后新片的边方向必须与 a->b 相反, 两片自然分居公共边两侧。
    只有 c 落到 b 和 d 落到 a 两种对齐有效, 另外两种重叠长度为零。
    """
    la = float(np.linalg.norm(b - a))
    lc = float(np.linalg.norm(d - c))
    if la < 1.0 or lc < 1.0:
        return []
    th = math.atan2(a[1] - b[1], a[0] - b[0]) - math.atan2(d[1] - c[1], d[0] - c[0])
    cs, sn = math.cos(th), math.sin(th)
    R = np.array([[cs, -sn], [sn, cs]])
    out = [Pose(th, *(b - R @ c))]
    if abs(la - lc) > len_tol * 0.25:
        out.append(Pose(th, *(a - R @ d)))
    return out


# ---------------------------------------------------------------------------
# 求解
# ---------------------------------------------------------------------------


@dataclass
class Solution:
    rect_w: float
    rect_h: float
    rect: np.ndarray
    fill: float
    overlap: float
    pieces: list = field(default_factory=list)   # [{id, poly, pose}]


class Solver:
    def __init__(self, polys, len_tol=4.0, area_tol=0.06, min_fill=0.93,
                 overlap_tol=None, hull_ratio=None, node_budget=200000,
                 time_budget_ms=0.0):
        self.local = []
        for p in polys:
            q = to_ccw(np.asarray(p, dtype=float))
            self.local.append(q - centroid(q))
        self.areas = [area_of(p) for p in self.local]
        self.probes = [interior_probes(p) for p in self.local]
        self.rolled = [np.roll(p, -1, axis=0) for p in self.local]
        self.total = float(sum(self.areas))
        self.len_tol = len_tol
        self.area_tol = area_tol
        self.min_fill = min_fill
        self.overlap_tol = overlap_tol if overlap_tol is not None else max(3.0, 0.02 * self.total)
        # 顶点有噪声时拼好的形状不是完美矩形, 凸包会比外接矩形小一圈,
        # 这条卡太死会把正确解全部否掉, 所以跟着容差放松
        self.hull_ratio = hull_ratio if hull_ratio is not None else max(0.90, 0.995 - 0.012 * len_tol)
        self.max_area = self.total * (1 + area_tol) + 50.0
        self.max_diag = math.sqrt(self.max_area * 4) + 4 * len_tol
        self.node_budget = node_budget
        # 时间预算。搜索规模不大但每个候选的 numpy 开销固定, 难例会拖到几秒,
        # 连续识别时必须能封住最坏情况。0 表示不限。
        self.time_budget_ms = time_budget_ms
        self.nodes = 0
        self.timeout = False

    def solve(self, max_solutions=3) -> list[Solution]:
        self.nodes = 0
        self.timeout = False
        self._t0 = _time.perf_counter()
        self.sols: list[Solution] = []
        self.seen = set()
        if len(self.local) < 2:
            return []
        base = int(np.argmax(self.areas))
        self.placed = [{"id": base, "pts": self.local[base].copy(),
                        "rol": self.rolled[base].copy(),
                        "pose": Pose(), "prb": self.probes[base].copy(),
}]
        self.remaining = [i for i in range(len(self.local)) if i != base]
        self.cap = max_solutions
        self._dfs()
        self.sols.sort(key=lambda s: -s.fill)
        return self.sols

    # ---------------- 递归 ----------------

    def _dfs(self):
        if len(self.sols) >= self.cap or self.nodes > self.node_budget or self.timeout:
            return
        if self.time_budget_ms > 0 and (self.nodes & 15) == 0:
            if (_time.perf_counter() - self._t0) * 1000 > self.time_budget_ms:
                self.timeout = True
                return
        self.nodes += 1
        if not self.remaining:
            self._finalize()
            return

        # 自由边判定。原来对每条边、每个已放片各调一次点在多边形内,
        # 边数乘片数次调用非常贵。这里把所有边的探针拼成一个数组, 每个已放片只调一次。
        ts = np.linspace(0.08, 0.92, 7)
        cand_edges, probe_blocks = [], []
        for e in self.placed:
            w, r = e["pts"], e["rol"]
            d = r - w
            L = np.linalg.norm(d, axis=1)
            for i in range(len(w)):
                if L[i] < EPS:
                    continue
                nrm = np.array([d[i, 1], -d[i, 0]]) / L[i]
                cand_edges.append((w[i], r[i], float(L[i])))
                probe_blocks.append(w[i] + d[i] * ts[:, None] + nrm * 0.5)
        if not cand_edges:
            return
        allprobe = np.vstack(probe_blocks)
        occ = np.zeros(len(allprobe), dtype=bool)
        for o in self.placed:
            occ |= points_in_poly(allprobe, o["pts"], o["rol"])
        occ = occ.reshape(len(cand_edges), len(ts)).all(axis=1)
        edges = [ce for ce, bad in zip(cand_edges, occ) if not bad]

        for a, b, la in edges:
            for ri in range(len(self.remaining)):
                pid = self.remaining[ri]
                src = self.local[pid]
                for j in range(len(src)):
                    c, d = src[j], src[(j + 1) % len(src)]
                    if min(la, float(np.linalg.norm(d - c))) < 2.0:
                        continue
                    for pose in mate_transforms(a, b, c, d, self.len_tol):
                        w = pose.apply(src)
                        allp = np.vstack([w] + [e["pts"] for e in self.placed])
                        # 检查顺序按代价由低到高排, 便宜的先淘汰大部分候选
                        dd = allp[:, None, :] - allp[None, :, :]
                        if float(np.einsum("ijk,ijk->ij", dd, dd).max()) > self.max_diag ** 2:
                            continue
                        wp = pose.apply(self.probes[pid])
                        if any(points_in_poly(wp, e["pts"], e["rol"]).any() for e in self.placed):
                            continue
                        wrol = np.roll(w, -1, axis=0)
                        if any(points_in_poly(e["prb"], w, wrol).any() for e in self.placed):
                            continue
                        ar, _, _, corners = min_area_rect(allp)
                        if corners is None or ar > self.max_area:
                            continue
                        if any(overlap_area(w, e["pts"], 1.4) > self.overlap_tol for e in self.placed):
                            continue

                        self.placed.append({"id": pid, "pts": w, "rol": wrol,
                                            "pose": pose, "prb": wp})
                        self.remaining.pop(ri)
                        self._dfs()
                        self.remaining.insert(ri, pid)
                        self.placed.pop()
                        if len(self.sols) >= self.cap or self.nodes > self.node_budget or self.timeout:
                            return

    def _finalize(self):
        pts = np.vstack([e["pts"] for e in self.placed])
        ar, w, h, corners = min_area_rect(pts)
        if corners is None or ar < EPS:
            return
        if abs(ar - self.total) > self.area_tol * self.total:
            return
        if area_of(convex_hull(pts)) < self.hull_ratio * ar:
            return
        ov = 0.0
        for i in range(len(self.placed)):
            for j in range(i + 1, len(self.placed)):
                ov += overlap_area(self.placed[i]["pts"], self.placed[j]["pts"], 0.7)
        if ov > self.overlap_tol:
            return
        fill = (self.total - ov) / ar
        if fill < self.min_fill:
            return

        key = tuple(sorted(
            (e["id"], round(math.degrees(e["pose"].th) / 4),
             round(e["pose"].tx / 3), round(e["pose"].ty / 3))
            for e in self.placed))
        if key in self.seen:
            return
        self.seen.add(key)
        self.sols.append(Solution(
            rect_w=w, rect_h=h, rect=corners, fill=fill, overlap=ov,
            pieces=[{"id": e["id"], "poly": e["pts"].copy(), "pose": e["pose"]}
                    for e in self.placed]))


def solve_ladder(polys, base_tol=4.0, max_solutions=3, time_budget_ms=0.0):
    """
    逐级放宽的求解入口。
    单档容差不够时依次放宽, 返回 (解列表, 命中的档位, 节点数)。
    实测在顶点被并掉的情况下, 三档下来的成功率远高于单档。
    """
    ladder = [
        dict(len_tol=base_tol, area_tol=0.06, min_fill=0.93),
        dict(len_tol=base_tol * 1.8, area_tol=0.10, min_fill=0.90),
        dict(len_tol=base_tol * 3.0, area_tol=0.16, min_fill=0.86),
    ]
    nodes = 0
    timed_out = False
    per = time_budget_ms / len(ladder) if time_budget_ms > 0 else 0.0
    for i, cfg in enumerate(ladder):
        s = Solver(polys, time_budget_ms=per, **cfg)
        sols = s.solve(max_solutions)
        nodes += s.nodes
        timed_out = timed_out or s.timeout
        if sols:
            return sols, i, nodes
    return [], (-2 if timed_out else -1), nodes
