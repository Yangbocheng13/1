"""
视觉  基于 OpenCV

与浏览器版算法一致, 但全部换成 OpenCV 的实现, 在 RK3588 和 Jetson 上快一个数量级。

三种分割方式
    bg      背景差分, 最准, 需要先采一张空板
    bright  亮度阈值, 阈值由 Otsu 自动定, 对绿底板和深色底板都适用
    green   绿色阈值, 只适用于绿色底板

底板四角只用来去透视和给毫米尺度。相机固定俯视时可以不标定,
此时一切按像素计算, 拼接照样能跑。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class SegConfig:
    mode: str = "bright"          # bg / bright / green
    diff_thresh: int = 24         # 背景差分阈值
    open_r: int = 1
    close_r: int = 2
    min_area: int = 400
    max_pieces: int = 4
    approx_ratio: float = 0.012   # approxPolyDP 的 epsilon 占周长比例
    merge_deg: float = 3.0        # 相邻边夹角小于此值视为共线并合并
    max_verts: int = 8
    border_px: int = 2            # 贴边判定余量
    board_margin_mm: float = 3.0  # 底板内缩, 避免边缘一圈被算成碎片
    fixed_thresh: int = -1        # >=0 时 bright 模式使用固定阈值代替 Otsu


@dataclass
class Detection:
    poly_img: np.ndarray          # 相机像素坐标
    poly_board: np.ndarray        # 底板毫米坐标, 没有标定时等同像素坐标
    area_img: float
    contour: np.ndarray


@dataclass
class RecogResult:
    dets: list = field(default_factory=list)
    mask: np.ndarray = None
    funnel: dict = field(default_factory=dict)
    otsu: int = -1


# ---------------------------------------------------------------------------
# 底板四角
# ---------------------------------------------------------------------------


def order_quad(q: np.ndarray) -> np.ndarray:
    """
    排成 左下 右下 右上 左上。

    底板坐标 y 向上而图像坐标 y 向下, 两者朝向相反,
    所以正确的图像四边形有向面积必须为负。这个符号最容易写反,
    写反的后果不是简单的镜像: 底板通常不是正方形, 角点错位会把长边
    套到短边方向上, 产生各向异性拉伸, 边长匹配随之全面失效。
    """
    q = np.asarray(q, dtype=float).reshape(4, 2)
    c = q.mean(axis=0)
    ang = np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0])
    arr = q[np.argsort(ang)]
    corner = np.array([q[:, 0].min(), q[:, 1].max()])      # 图像左下
    k = int(np.argmin(np.linalg.norm(arr - corner, axis=1)))
    out = np.roll(arr, -k, axis=0)
    x, y = out[:, 0], out[:, 1]
    a2 = 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if a2 > 0:
        out = out[[0, 3, 2, 1]]
    return out


def find_green_board(bgr: np.ndarray, min_frac: float = 0.04):
    """按绿色找底板。返回 (四角, 占画面比例) 或 (None, 比例)"""
    hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (5, 5), 0), cv2.COLOR_BGR2HSV)
    m = cv2.inRange(hsv, np.array([33, 38, 26], np.uint8), np.array([88, 255, 255], np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    frac_all = float(m.mean()) / 255.0

    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None, frac_all
    k = 1 + int(np.argmax(st[1:, 4]))
    frac = st[k, 4] / float(bgr.shape[0] * bgr.shape[1])
    if frac < min_frac:
        return None, frac

    comp = np.uint8(lab == k) * 255
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, frac
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(c)
    quad = None
    for f in np.arange(0.01, 0.12, 0.005):
        ap = cv2.approxPolyDP(hull, f * cv2.arcLength(hull, True), True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(float)
            break
    if quad is None:
        box = cv2.boxPoints(cv2.minAreaRect(c))
        quad = box.astype(float)
    return order_quad(quad), frac


def homographies(quad: np.ndarray, bw: float, bh: float):
    """返回 (底板毫米->图像, 图像->底板毫米)"""
    src = np.float32([[0, 0], [bw, 0], [bw, bh], [0, bh]])
    dst = np.float32(quad)
    return cv2.getPerspectiveTransform(src, dst), cv2.getPerspectiveTransform(dst, src)


def apply_h(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(p, H).reshape(-1, 2).astype(float)


# ---------------------------------------------------------------------------
# 分割
# ---------------------------------------------------------------------------


def board_mask(shape, quad, H_inv, bw, bh, margin_mm):
    """底板内部的掩膜。没有标定四角时返回全 1"""
    h, w = shape[:2]
    if quad is None:
        return np.ones((h, w), np.uint8)
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.asarray(quad, np.int32)], 255)
    if margin_mm > 0:
        px = max(1, int(margin_mm / max(bw, bh) * max(w, h)))
        m = cv2.erode(m, np.ones((px * 2 + 1, px * 2 + 1), np.uint8))
    return (m > 0).astype(np.uint8)


def segment(bgr, bg, cfg: SegConfig, quad=None, H_inv=None, bw=210.0, bh=150.0):
    """返回 (掩膜, Otsu 阈值或 -1)"""
    inside = board_mask(bgr.shape, quad, H_inv, bw, bh, cfg.board_margin_mm)
    otsu_t = -1

    if cfg.mode == "bg" and bg is not None:
        d = cv2.absdiff(bgr, bg).max(axis=2)
        m = (d > cfg.diff_thresh).astype(np.uint8)
    elif cfg.mode == "green":
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        g = cv2.inRange(hsv, np.array([33, 46, 31], np.uint8), np.array([88, 255, 255], np.uint8))
        m = (g == 0).astype(np.uint8)
    elif cfg.mode == "canny":
        # Canny 边缘检测 → 找闭合轮廓 → 填充为碎片掩膜
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        otsu_t = -1
        edges = cv2.Canny(gray, 50, 150)
        edges = cv2.dilate(edges, np.ones((2, 2), np.uint8), iterations=1)
        cnts, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        h, w = gray.shape
        m = np.zeros((h, w), np.uint8)
        for c in cnts:
            if cv2.contourArea(c) >= cfg.min_area:
                cv2.drawContours(m, [c], -1, 255, -1)
    else:
        # 亮度阈值, Otsu 自动定, 也可指定固定阈值。
        # 已知底板四角时只在板内统计直方图,
        # 否则画面外的深色背景会把 Otsu 带偏, 它会去分板外与板而不是板与碎片
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if cfg.fixed_thresh >= 0:
            otsu_t = cfg.fixed_thresh
            m = (gray > otsu_t).astype(np.uint8)
        else:
            vals = gray[inside > 0]
            if vals.size < 100:
                vals = gray.ravel()
            otsu_t = int(cv2.threshold(vals.reshape(-1, 1), 0, 255,
                                       cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0])
            m = (gray > otsu_t).astype(np.uint8)

    m = m * inside
    if cfg.open_r > 0:
        k = np.ones((cfg.open_r * 2 + 1,) * 2, np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if cfg.close_r > 0:
        k = np.ones((cfg.close_r * 2 + 1,) * 2, np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    return m, otsu_t


# ---------------------------------------------------------------------------
# 多边形提取
# ---------------------------------------------------------------------------


def drop_collinear(p: np.ndarray, deg: float) -> np.ndarray:
    cos_t = np.cos(np.radians(deg))
    q = p.copy()
    changed = True
    while changed and len(q) > 3:
        changed = False
        for i in range(len(q)):
            a, b, c = q[i - 1], q[i], q[(i + 1) % len(q)]
            u, v = b - a, c - b
            nu, nv = np.linalg.norm(u), np.linalg.norm(v)
            if nu < 1e-9 or nv < 1e-9 or float(u @ v) / (nu * nv) > cos_t:
                q = np.delete(q, i, axis=0)
                changed = True
                break
    return q


def contour_to_poly(c: np.ndarray, cfg: SegConfig) -> np.ndarray:
    peri = cv2.arcLength(c, True)
    best = None
    for f in (cfg.approx_ratio, cfg.approx_ratio * 1.4, cfg.approx_ratio * 2.0,
              cfg.approx_ratio * 0.7):
        ap = cv2.approxPolyDP(c, f * peri, True).reshape(-1, 2).astype(float)
        ap = drop_collinear(ap, cfg.merge_deg)
        if best is None:
            best = ap
        if 3 <= len(ap) <= cfg.max_verts:
            return ap
    return best


def recognise(bgr, bg, cfg: SegConfig, quad=None, bw=210.0, bh=150.0) -> RecogResult:
    H, H_inv = (None, None)
    if quad is not None:
        H, H_inv = homographies(quad, bw, bh)

    mask, otsu_t = segment(bgr, bg, cfg, quad, H_inv, bw, bh)
    h, w = mask.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 4)

    comps = [(i, st[i, 4], st[i, cv2.CC_STAT_LEFT], st[i, cv2.CC_STAT_TOP],
              st[i, cv2.CC_STAT_WIDTH], st[i, cv2.CC_STAT_HEIGHT]) for i in range(1, n)]
    by_area = [c for c in comps if c[1] >= cfg.min_area]
    b = cfg.border_px
    in_frame = [c for c in by_area
                if not (c[2] <= b or c[3] <= b or c[2] + c[4] >= w - b or c[3] + c[5] >= h - b)]
    in_frame.sort(key=lambda c: -c[1])
    keep = in_frame[:cfg.max_pieces]

    dets = []
    for i, area, *_ in keep:
        comp = np.uint8(lab == i) * 255
        cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        c = max(cnts, key=cv2.contourArea)
        poly = contour_to_poly(c, cfg)
        if poly is None or len(poly) < 3:
            continue
        pb = apply_h(H_inv, poly) if H_inv is not None else poly.copy()
        dets.append(Detection(poly_img=poly, poly_board=pb,
                              area_img=float(area), contour=c))

    return RecogResult(
        dets=dets, mask=mask, otsu=otsu_t,
        funnel={"comps": len(comps), "by_area": len(by_area),
                "in_frame": len(in_frame), "kept": len(dets)})
