"""绘制  叠加层与拼接结果"""

from __future__ import annotations

import cv2
import numpy as np

from solver import centroid

PALETTE = [(75, 176, 227), (79, 176, 227), (140, 191, 95), (212, 127, 199),
           (90, 139, 224), (199, 212, 127)]
AMBER = (75, 176, 227)
GREEN = (140, 191, 95)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def _col(i):
    return [(79, 176, 227), (95, 191, 140), (199, 127, 212),
            (90, 139, 224), (127, 199, 212)][i % 5]


def draw_overlay(img, quad=None, picked=None):
    """在相机图上叠加底板四角与手动点选状态"""
    vis = img.copy()
    if quad is not None:
        q = np.asarray(quad, np.int32)
        cv2.polylines(vis, [q], True, GREEN, 2, cv2.LINE_AA)
        for i, (x, y) in enumerate(q):
            cv2.circle(vis, (int(x), int(y)), 13, (14, 20, 24), -1, cv2.LINE_AA)
            cv2.circle(vis, (int(x), int(y)), 13, GREEN, 1, cv2.LINE_AA)
            cv2.putText(vis, "LB RB RT LT".split()[i], (int(x) - 11, int(y) + 4),
                        FONT, 0.35, GREEN, 1, cv2.LINE_AA)
    if picked:
        for i, (x, y) in enumerate(picked):
            cv2.circle(vis, (int(x), int(y)), 6, (75, 176, 227), -1, cv2.LINE_AA)
            cv2.putText(vis, str(i + 1), (int(x) + 10, int(y) - 8),
                        FONT, 0.5, (75, 176, 227), 1, cv2.LINE_AA)
        cv2.putText(vis, "pick 4 corners: LB RB RT LT  %d/4" % len(picked),
                    (14, 30), FONT, 0.6, (75, 176, 227), 2, cv2.LINE_AA)
    return vis


def draw_detections(img, dets, quad=None):
    vis = (img * 0.42).astype(np.uint8)
    if quad is not None:
        cv2.polylines(vis, [np.asarray(quad, np.int32)], True, (60, 80, 92), 1, cv2.LINE_AA)
    for i, d in enumerate(dets):
        c = _col(i)
        p = np.asarray(d.poly_img, np.int32)
        cv2.polylines(vis, [p], True, c, 2, cv2.LINE_AA)
        for v in p:
            cv2.circle(vis, tuple(v), 4, c, -1, cv2.LINE_AA)
        m = p.mean(axis=0).astype(int)
        cv2.circle(vis, tuple(m), 13, (14, 20, 24), -1, cv2.LINE_AA)
        cv2.circle(vis, tuple(m), 13, c, 1, cv2.LINE_AA)
        cv2.putText(vis, str(len(p)), (m[0] - 5, m[1] + 5), FONT, 0.5, c, 2, cv2.LINE_AA)
    return vis


def draw_assembly(sol, unit="px", size=(900, 700)):
    W, H = size
    img = np.full((H, W, 3), (18, 15, 12), np.uint8)
    for x in range(0, W, 40):
        cv2.line(img, (x, 0), (x, H), (34, 28, 24), 1)
    for y in range(0, H, 40):
        cv2.line(img, (0, y), (W, y), (34, 28, 24), 1)

    if sol is None:
        cv2.putText(img, "no assembly yet", (W // 2 - 90, H // 2),
                    FONT, 0.6, (110, 120, 128), 1, cv2.LINE_AA)
        return img

    allp = np.vstack([p["poly"] for p in sol.pieces])
    lo, hi = allp.min(axis=0), allp.max(axis=0)
    span = np.maximum(hi - lo, 1e-6)
    pad = 70
    s = min((W - 2 * pad) / span[0], (H - 2 * pad) / span[1])
    ox = (W - span[0] * s) / 2 - lo[0] * s
    oy = (H + span[1] * s) / 2 + lo[1] * s

    def T(p):
        p = np.atleast_2d(np.asarray(p, float))
        return np.stack([ox + p[:, 0] * s, oy - p[:, 1] * s], axis=1).astype(np.int32)

    if sol.rect is not None:
        cv2.polylines(img, [T(sol.rect)], True, GREEN, 2, cv2.LINE_AA)
    for p in sol.pieces:
        c = _col(p["id"])
        pts = T(p["poly"])
        lay = img.copy()
        cv2.fillPoly(lay, [pts], c)
        cv2.addWeighted(lay, 0.22, img, 0.78, 0, img)
        cv2.polylines(img, [pts], True, c, 2, cv2.LINE_AA)
        for v in pts:
            cv2.circle(img, tuple(v), 4, c, -1, cv2.LINE_AA)
        m = T(centroid(p["poly"]))[0]
        cv2.circle(img, tuple(m), 15, (18, 15, 12), -1, cv2.LINE_AA)
        cv2.circle(img, tuple(m), 15, c, 1, cv2.LINE_AA)
        cv2.putText(img, str(p["id"]), (m[0] - 6, m[1] + 6), FONT, 0.6, c, 2, cv2.LINE_AA)

    cv2.putText(img, "%.1f x %.1f %s   fill %.3f" % (sol.rect_w, sol.rect_h, unit, sol.fill),
                (pad, H - 24), FONT, 0.6, (150, 160, 168), 1, cv2.LINE_AA)
    return img
