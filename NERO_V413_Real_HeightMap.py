#!/usr/bin/env python3
"""NERO V4.13 REAL HEIGHT MAP - the measured scene geometry H1 needs, from the real fixed D435i.

Until V4.12 the real general pick & place handed H1 only YOLOE boxes (centre, height, mask size); H1 then treated every
object as a solid box (G49.HeightMap.from_boxes): no cups / bowls with an opening, no cross sections, no side profile.
This module builds the same height map the simulation's "real-like" camera gives (NERO_V49_Geometry.MjProbe.
camera_heightmap, V4.9.2) from real data:

  depth frames (fused) + intrinsics K + hand-eye T_base_cam  ->  points in base_link
  flying pixels at depth edges (between an object and its background) removed first
  YOLOE masks (1 px inside their rim, the smaller mask wins where masks overlap)  ->  which object each point belongs to
  points of the robot itself (arm link capsules + gripper boxes)  ->  removed
  the table plane fitted through the unmasked points: heights are measured from the local table (a hand-eye error
  of 0.3 deg tilts the table by ~3 mm over its width; the tilt is reported)
  3 mm grid: highest point per cell and its owner; table-level points mark the cell as seen
  small holes filled from the neighbours; cells nobody saw (behind an object) get the camera line grazing the object in
  front (hm.Hu = the most hidden material there can reach), exactly as in the simulation
  high points outside every mask  ->  "unidentified_<n>" obstacles (connected cells >= 6), so they still block paths

Then the descriptors come from the SAME code as in the simulation (G49.describe + side profile from the measured
points + G49.bottoms_in_openings).  Pure numpy + OpenCV; no robot or camera access here (callers pass the data).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

VERSION = "V4.13.3"
MARKER = "V4.13 REAL HEIGHT MAP"
RES_M = 0.003
STRIDE_PX = 2
OBJ_MIN_H_M = 0.003            # a masked point this far above the table belongs to the object
FREE_MIN_H_M = 0.012           # an unmasked point must be this high to count as an (unidentified) obstacle
UNID_MIN_CELLS = 6
EDGE_SPECK_MAX_CELLS = 40       # an unmasked patch touching a named object and smaller than this = depth edge artefact
MIN_DEPTH_COVERAGE = 0.40       # depth cells / the mask's footprint estimate below this -> the box is added
MASK_DILATE_PX = -1             # V4.13 check: only the mask inside (1 px in) - its rim carries D435i flying depths
ROBOT_LINK_RADIUS_M = 0.075
ROBOT_BOX_MARGIN_M = 0.020
DEFAULT_BOUNDS = (-0.80, -0.10, -0.45, 0.45)
# V4.13.2 CLUTTER + PHANTOMS (user real runs 2026-12-02 11:2x / 11:39): 11 unidentified obstacles, 3 of them at the
# robot base, and a 423 mm "obstacle" 58 mm from the cup = arm points just outside the robot mask (hand-eye tilt
# 1.3 deg moves the arm's projection beyond the 20 mm margin).  Unmasked points only (named objects are kept):
BASE_EXCLUDE_M = 0.15          # within this distance of the base axis: the robot's own base / cables
LEAK_MARGIN_M = 0.03           # unmasked points this close outside the robot mask = arm points (plus the calibration
LEAK_MARGIN_MAX_M = 0.07       # error estimate, capped here)
LEAK_TALL_H_M = 0.30           # unmasked points higher than this above the table near the arm (<= 0.12 m outside the
LEAK_TALL_R_M = 0.12           # mask) are arm points too: nothing on this table reaches that high next to the arm


def bounds_with_fence(fence_poly, base=DEFAULT_BOUNDS, limit=1.0):
    """the grid covers the default table area and the workspace fence polygon (clipped to +-limit m)"""
    x0, x1, y0, y1 = base
    try:
        P = np.asarray(fence_poly, float).reshape(-1, 2)
        if len(P) >= 3:
            x0, x1 = max(-limit, min(x0, float(P[:, 0].min()))), min(limit, max(x1, float(P[:, 0].max())))
            y0, y1 = max(-limit, min(y0, float(P[:, 1].min()))), min(limit, max(y1, float(P[:, 1].max())))
    except Exception:
        pass
    return (x0, x1, y0, y1)


def _cv2():
    import cv2
    return cv2


def backproject(depth, K, T_base_cam, stride=STRIDE_PX):
    """-> (P (N, 3) in base_link, (v, u) pixel indices of each point)"""
    d = np.asarray(depth, np.float32)
    H, W = d.shape[:2]
    vv, uu = np.mgrid[0:H:stride, 0:W:stride]
    z = d[vv, uu]
    ok = np.isfinite(z) & (z > 0.05)
    vv, uu, z = vv[ok], uu[ok], z[ok].astype(float)
    pc = np.stack([(uu - float(K["ppx"])) * z / float(K["fx"]), (vv - float(K["ppy"])) * z / float(K["fy"]), z], axis=1)
    T = np.asarray(T_base_cam, float)
    P = pc @ T[:3, :3].T + T[:3, 3]
    return P, (vv, uu)


def remove_flying_pixels(depth, K=None, max_slope=4.0, min_jump_m=0.010, edge_m=0.020, support_m=0.005):
    """D435i flying pixels: at a depth edge the sensor returns depths between the object and what is behind it; those
    points form a false surface almost parallel to the viewing rays.  A pixel whose local depth slope (central
    differences, metres of depth per metre of pixel footprint d / f) exceeds max_slope (~76 deg from facing the
    camera) and whose neighbours differ by more than min_jump_m is set to 0 (no depth).  Real surfaces facing the
    camera - also the inner wall and floor of a cup seen through its opening - have small slopes and stay.  In an
    edge region (depth range > edge_m in 5 x 5) a pixel with fewer than 3 of 8 neighbours within support_m of its
    depth is an isolated mixed pixel and goes too (real surfaces are continuous).
    -> (filtered depth, number of removed pixels)"""
    d = np.asarray(depth, np.float32)
    valid = np.isfinite(d) & (d > 0.05)
    dz = np.where(valid, d, np.float32(np.nan))
    f = float(K["fx"]) if K else 600.0
    gx = np.full(d.shape, np.nan, np.float32)
    gy = np.full(d.shape, np.nan, np.float32)
    gx[:, 1:-1] = (dz[:, 2:] - dz[:, :-2]) / 2.0
    gy[1:-1, :] = (dz[2:, :] - dz[:-2, :]) / 2.0
    with np.errstate(invalid="ignore", divide="ignore"):
        g = np.sqrt(np.nan_to_num(gx) ** 2 + np.nan_to_num(gy) ** 2)
        slope = g / np.maximum(dz / f, 1e-6)
        fly = valid & (slope > max_slope) & (2.0 * g > min_jump_m)
        # isolated pixels in an edge region (fewer than 3 of the 8 neighbours within support_m of their depth):
        # mixed depths that are not a smooth band
        cv2 = _cv2()
        big = np.where(valid, d, np.float32(1e6))
        small = np.where(valid, d, np.float32(0.0))
        k5 = np.ones((5, 5), np.uint8)
        edge = valid & ((cv2.dilate(small, k5) - cv2.erode(big, k5)) > edge_m)
        sup = np.zeros(d.shape, np.int16)
        pad = np.pad(dz, 1, constant_values=np.nan)
        H_, W_ = d.shape
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy == 0 and dx == 0:
                    continue
                nb = pad[1 + dy:1 + dy + H_, 1 + dx:1 + dx + W_]
                sup += (np.abs(nb - dz) <= support_m).astype(np.int16)
        fly |= edge & (sup < 3)
    out = np.where(valid, d, np.float32(0.0)).astype(np.float32)
    out[fly] = 0.0
    return out, int(fly.sum())


def label_image(masks: Sequence[np.ndarray], shape, dilate_px=None):
    """-> int image (-1 = no mask): mask k = its index; larger masks painted first so a small object standing in a big
    one (an egg in a cup) keeps its own pixels"""
    L = np.full(shape[:2], -1, int)
    order = sorted(range(len(masks)), key=lambda k: -int(np.asarray(masks[k]).sum()))
    dilate_px = int(MASK_DILATE_PX if dilate_px is None else dilate_px)
    cv2 = _cv2() if dilate_px != 0 else None
    for k in order:
        m = np.asarray(masks[k]).astype(np.uint8)
        if m.shape[:2] != tuple(shape[:2]):
            continue
        if cv2 is not None and dilate_px > 0:
            m = cv2.dilate(m, np.ones((2 * dilate_px + 1, 2 * dilate_px + 1), np.uint8))
        elif cv2 is not None and dilate_px < 0:  # V4.13: only the mask's inside (its rim pixels carry flying depths)
            m = cv2.erode(m, np.ones((2 * -dilate_px + 1, 2 * -dilate_px + 1), np.uint8))
        L[m > 0] = k
    if dilate_px > 0:
        for k in order:                      # the undilated masks win over a neighbour's dilated rim
            m = np.asarray(masks[k]).astype(bool)
            if m.shape[:2] == tuple(shape[:2]):
                L[m] = k
    return L


def in_polygon(xy, poly):
    """vectorised even-odd point-in-polygon test (the safety fence polygon, base_link x-y) -> bool array"""
    xy = np.asarray(xy, float).reshape(-1, 2)
    Pp = np.asarray(poly, float).reshape(-1, 2)
    inside = np.zeros(len(xy), bool)
    x, y = xy[:, 0], xy[:, 1]
    for i in range(len(Pp)):
        x1, y1 = Pp[i]
        x2, y2 = Pp[(i + 1) % len(Pp)]
        cross = (y1 > y) != (y2 > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            xi = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
        inside ^= cross & (xi > x)
    return inside


def robot_keep_mask(P, joint_origins: Sequence[np.ndarray], boxes=(), link_r=ROBOT_LINK_RADIUS_M,
                    box_margin=ROBOT_BOX_MARGIN_M):
    """True = keep (not the robot): capsules along the arm (consecutive joint origins) + inflated gripper boxes
    [(centre, R, half)]"""
    P = np.asarray(P, float)
    keep = np.ones(len(P), bool)
    pts = [np.asarray(o, float) for o in joint_origins if o is not None]
    for a, b in zip(pts[:-1], pts[1:]):
        ab = b - a
        L2 = float(ab @ ab)
        t = np.clip(((P - a) @ ab) / max(L2, 1e-12), 0.0, 1.0)
        dist = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        keep &= dist > link_r
    for c, R, h in boxes or ():
        Q = (P - np.asarray(c, float)) @ np.asarray(R, float)
        keep &= ~np.all(np.abs(Q) <= np.asarray(h, float) + box_margin, axis=1)
    return keep


def _fill_holes(H, own, known):
    """two passes, like the simulation's depth hole filter (NERO_V49_Geometry.MjProbe.camera_heightmap)"""
    for _ in range(2):
        Hn, On, Kn = H.copy(), own.copy(), known.copy()
        for iy, ix in zip(*np.nonzero(~known[1:-1, 1:-1])):
            iy, ix = iy + 1, ix + 1
            o = own[iy - 1:iy + 2, ix - 1:ix + 2]
            k = known[iy - 1:iy + 2, ix - 1:ix + 2]
            if k.sum() >= 5:
                vals = o[k]
                top = int(np.bincount(vals + 1).argmax()) - 1
                Kn[iy, ix] = True
                if top >= 0:
                    On[iy, ix] = top
                    Hn[iy, ix] = float(np.median(H[iy - 1:iy + 2, ix - 1:ix + 2][k & (o == top)]))
        H, own, known = Hn, On, Kn
    return H, own, known


def _shadow_bound(H, own, known, x0, y0, res, cam, table_z):
    """cells nobody saw: the camera line grazing the object in front of them (as MjProbe.camera_heightmap);
    vectorised over the unseen cells (same result as _shadow_bound_loop)"""
    ny, nx = H.shape
    Hu = np.full((ny, nx), -1.0)
    iy, ix = np.nonzero(~known)
    if not len(iy):
        return Hu
    c = np.asarray(cam, float)
    cxy, zc = c[:2], float(c[2])
    P = np.column_stack([x0 + (ix + 0.5) * res, y0 + (iy + 0.5) * res])
    D = cxy[None, :] - P
    Dp = np.linalg.norm(D, axis=1)
    U = D / np.maximum(Dp, 1e-9)[:, None]
    bound = np.full(len(P), -np.inf)
    alive = np.ones(len(P), bool)
    for s_ in np.arange(res, 0.30, res):
        Q = P + U * s_
        jx = np.floor((Q[:, 0] - x0) / res).astype(int)
        jy = np.floor((Q[:, 1] - y0) / res).astype(int)
        alive &= (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
        if not alive.any():
            break
        jxa, jya = np.where(alive, jx, 0), np.where(alive, jy, 0)
        hit = alive & known[jya, jxa] & (own[jya, jxa] >= 0)
        if hit.any():
            Dq = Dp - s_
            zl = zc - (zc - H[jya, jxa]) * Dp / np.maximum(Dq, 1e-6)
            bound = np.where(hit, np.maximum(bound, zl), bound)
    ok = np.isfinite(bound) & (bound > table_z)
    Hu[iy[ok], ix[ok]] = bound[ok]
    return Hu


def _shadow_bound_loop(H, own, known, x0, y0, res, cam, table_z):
    """cells nobody saw: the camera line grazing the object in front of them (as MjProbe.camera_heightmap)"""
    ny, nx = H.shape
    Hu = np.full((ny, nx), -1.0)
    c = np.asarray(cam, float)
    cxy, zc = c[:2], float(c[2])
    for iy, ix in zip(*np.nonzero(~known)):
        p = np.array([x0 + (ix + 0.5) * res, y0 + (iy + 0.5) * res])
        Dp = float(np.linalg.norm(cxy - p))
        u = (cxy - p) / max(Dp, 1e-9)
        bound = None
        for s_ in np.arange(res, 0.30, res):
            q = p + u * s_
            jx, jy = int(math.floor((q[0] - x0) / res)), int(math.floor((q[1] - y0) / res))
            if not (0 <= jx < nx and 0 <= jy < ny):
                break
            if known[jy, jx] and own[jy, jx] >= 0:
                Dq = Dp - s_
                z_line = zc - (zc - float(H[jy, jx])) * Dp / max(Dq, 1e-6)
                bound = z_line if bound is None else max(bound, z_line)
        if bound is not None and bound > table_z:
            Hu[iy, ix] = bound
    return Hu


def build(depth, K, T_base_cam, masks: Sequence[np.ndarray], names: Sequence[str], table_z: float,
          bounds=DEFAULT_BOUNDS, res=RES_M, stride=STRIDE_PX, joint_origins=(), robot_boxes=(), shadows=True,
          fence_poly=None, base_exclude_m=BASE_EXCLUDE_M, leak_margin_m=None):
    """-> (G49.HeightMap with .known / .Hu / .noisy, {name: world points (N, 3)}, stats)
    V4.13.2: unmasked high points outside the fence polygon, near the base or just outside the robot mask (arm
    points the hand-eye error moved out of it) are not obstacles; leak_margin_m None = from the fitted table tilt"""
    import NERO_V49_Geometry as G49
    names = [str(n) for n in names]
    depth, n_flying = remove_flying_pixels(depth, K)
    P, (vv, uu) = backproject(depth, K, T_base_cam, stride)
    n_all = len(P)
    keep = robot_keep_mask(P, joint_origins, robot_boxes) if (len(joint_origins) or len(robot_boxes)) else np.ones(n_all, bool)
    n_robot = int((~keep).sum())
    L = label_image(masks, np.asarray(depth).shape)
    lab = L[vv, uu]
    plane = fit_table_plane(P[keep & (lab < 0)], table_z)
    if plane is not None:                             # level the points: heights above the local table
        a_, b_, c_ = plane["abc"]
        P = P.copy()
        P[:, 2] = P[:, 2] - (a_ * P[:, 0] + b_ * P[:, 1] + c_) + float(table_z)
    # V4.13.2 NOT OBSTACLES (unmasked points only): outside the fence, at the base, arm points just outside the mask
    # only points high enough to become obstacles (table points stay: they mark cells as seen)
    unm = (lab < 0) & (P[:, 2] - float(table_z) > FREE_MIN_H_M)
    drop = np.zeros(n_all, bool)
    n_fence = n_base = n_leak = 0
    if fence_poly is not None:
        try:
            Pf = np.asarray(fence_poly, float).reshape(-1, 2)
            if len(Pf) >= 3:
                out_f = unm & ~in_polygon(P[:, :2], Pf)
                n_fence = int((out_f & keep).sum())
                drop |= out_f
        except Exception:
            pass
    if base_exclude_m:
        nb_ = unm & (np.hypot(P[:, 0], P[:, 1]) < float(base_exclude_m))
        n_base = int((nb_ & keep & ~drop).sum())
        drop |= nb_
    if len(joint_origins) or len(robot_boxes):
        if leak_margin_m is None:
            # the calibration error at the arm: table tilt over ~0.8 m camera range, plus the base margin
            tilt = float((plane or {}).get("tilt_deg") or 0.0)
            leak_margin_m = LEAK_MARGIN_M + min(LEAK_MARGIN_MAX_M - LEAK_MARGIN_M, 0.8 * math.tan(math.radians(tilt)))
        lm = float(leak_margin_m)
        near = ~robot_keep_mask(P, joint_origins, robot_boxes, link_r=ROBOT_LINK_RADIUS_M + lm,
                                box_margin=ROBOT_BOX_MARGIN_M + lm)
        tall = ~robot_keep_mask(P, joint_origins, robot_boxes, link_r=ROBOT_LINK_RADIUS_M + LEAK_TALL_R_M,
                                box_margin=ROBOT_BOX_MARGIN_M + LEAK_TALL_R_M) & (P[:, 2] - float(table_z) > LEAK_TALL_H_M)
        lk = unm & keep & (near | tall) & ~drop
        n_leak = int(lk.sum())
        drop |= lk
    keep = keep & ~drop
    x0, x1, y0, y1 = bounds
    nx, ny = int(math.ceil((x1 - x0) / res)), int(math.ceil((y1 - y0) / res))
    ix = np.floor((P[:, 0] - x0) / res).astype(int)
    iy = np.floor((P[:, 1] - y0) / res).astype(int)
    inb = keep & (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny) & (P[:, 2] > table_z - 0.03) & (P[:, 2] < table_z + 0.6)
    P, lab, ix, iy = P[inb], lab[inb], ix[inb], iy[inb]
    h = P[:, 2] - table_z
    known = np.zeros((ny, nx), bool)
    known[iy, ix] = True
    obj = (lab >= 0) & (h > OBJ_MIN_H_M)
    free = (lab < 0) & (h > FREE_MIN_H_M)
    hi = obj | free
    H = np.full((ny, nx), float(table_z))
    own = np.full((ny, nx), -1, int)
    UNK = len(names)                                  # unmasked high point (resolved below)
    o_lab = np.where(obj, lab, UNK)
    order = np.argsort(P[hi, 2])                      # ascending: the highest point of a cell is written last
    sel = np.nonzero(hi)[0][order]
    H[iy[sel], ix[sel]] = P[sel, 2]
    own[iy[sel], ix[sel]] = o_lab[sel]
    H, own, known = _fill_holes(H, own, known)
    # unmasked high cells -> connected "unidentified" obstacles; tiny specks (flying pixels at edges) dropped
    names_all = list(names)
    n_rim = 0
    if (own == UNK).any() and len(names):           # an object's own rim (outside its 1 px eroded mask): unmasked
        cv2 = _cv2()                                # high cells next to it, not lower than it by > 10 mm, join it
        for _pass in range(2):
            Ho = np.where((own >= 0) & (own < UNK), H, -1e6).astype(np.float32)
            nb_max = cv2.dilate(Ho, np.ones((3, 3), np.uint8))
            nb_own = np.full(own.shape, -1, int)
            for k in range(len(names)):
                mk = cv2.dilate(((own == k) & (H >= nb_max - 1e-6)).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                nb_own[mk & (nb_own < 0)] = k
            join = (own == UNK) & (nb_own >= 0) & (H >= nb_max - 0.010)
            if not join.any():
                break
            own[join] = nb_own[join]
            n_rim += int(join.sum())
    unk = own == UNK
    n_edge = 0
    if unk.any():
        cv2 = _cv2()
        n_c, comp = cv2.connectedComponents(unk.astype(np.uint8), connectivity=8)
        named_cells = ((own >= 0) & (own < UNK)).astype(np.uint8)
        near_named = cv2.dilate(named_cells, np.ones((5, 5), np.uint8)) > 0          # within 2 cells of an object
        for c_ in range(1, n_c):
            m = comp == c_
            n_m = int(m.sum())
            # flying pixels at an object's silhouette (depth between the object and the background, outside the
            # mask): a small patch hugging a named object is dropped, not turned into an obstacle
            edge = n_m < EDGE_SPECK_MAX_CELLS and bool((m & near_named).any())
            if n_m >= UNID_MIN_CELLS and not edge:
                names_all.append(f"unidentified_{len(names_all) - len(names) + 1}")
                own[m] = len(names_all) - 1
            else:
                n_edge += int(edge)
                H[m], own[m] = float(table_z), -1
    hm = G49.HeightMap(x0, y0, res, H, own, names_all, table_z)
    hm.known = known
    hm.Hu = (_shadow_bound(H, own, known, x0, y0, res, np.asarray(T_base_cam, float)[:3, 3], table_z) if shadows
             else np.full((ny, nx), -1.0))
    hm.noisy = True
    pts = {n: P[obj & (lab == k)] for k, n in enumerate(names)}
    stats = {"table_plane": None if plane is None else {k: v for k, v in plane.items() if k != "abc"},
             "points": n_all, "robot_points_removed": n_robot, "cells_seen": int(known.sum()),
             "cells_unseen": int((~known).sum()), "unidentified": names_all[len(names):],
             "edge_specks_dropped": n_edge, "flying_pixels_removed": n_flying, "rim_cells_joined": n_rim,
             "outside_fence_points": n_fence, "near_base_points": n_base, "robot_leak_points": n_leak,
             "robot_leak_margin_mm": None if leak_margin_m is None else round(float(leak_margin_m) * 1000.0, 1),
             "masks_wrong_size": [names[k] for k, m in enumerate(masks)
                                  if np.asarray(m).shape[:2] != np.asarray(depth).shape[:2]]}
    return hm, pts, stats


def fit_table_plane(Q, table_z, band_m=0.020, inlier_m=0.004, min_points=500):
    """least-squares plane z = a x + b y + c through the unmasked points near the table height (two refits with
    inliers); a hand-eye error of a few tenths of a degree tilts the table by mm over its width, and an object's
    mask rim would otherwise pick up table points.  -> {"abc", "tilt_deg", "offset_mm_at_center", "rms_mm",
    "points"} or None (too few points)"""
    Q = np.asarray(Q, float)
    if len(Q) < min_points:
        return None
    sel = np.abs(Q[:, 2] - float(table_z)) <= band_m
    abc = None
    for tol in (band_m, 0.008, inlier_m):
        if abc is not None:
            sel = np.abs(Q[:, 2] - (Q[:, 0] * abc[0] + Q[:, 1] * abc[1] + abc[2])) <= tol
        if int(sel.sum()) < min_points:
            return None
        A = np.column_stack([Q[sel, 0], Q[sel, 1], np.ones(int(sel.sum()))])
        abc, *_ = np.linalg.lstsq(A, Q[sel, 2], rcond=None)
    r = Q[sel, 2] - (Q[sel, 0] * abc[0] + Q[sel, 1] * abc[1] + abc[2])
    cx, cy = float(np.median(Q[sel, 0])), float(np.median(Q[sel, 1]))
    return {"abc": [float(v) for v in abc], "tilt_deg": round(math.degrees(math.atan(math.hypot(abc[0], abc[1]))), 3),
            "offset_mm_at_center": round((abc[0] * cx + abc[1] * cy + abc[2] - float(table_z)) * 1000.0, 2),
            "rms_mm": round(float(np.sqrt(np.mean(r * r))) * 1000.0, 2), "points": int(sel.sum())}


def side_fn_from_points(pts: Dict[str, np.ndarray], cam_xy, band_m=0.004, lateral_m=0.006):
    """the side profile from the measured points of each object, only for the sides the camera faces (outer) or sees
    through the opening (inner), like the simulation's real-like camera (ProbeVision._side_fn)"""
    cam_xy = np.asarray(cam_xy, float)

    def fn(oid, ctr, yaw, levels, reach, floor_z):
        P = pts.get(oid)
        a = math.radians(yaw)
        dirs = {"+a": (math.cos(a), math.sin(a)), "-a": (-math.cos(a), -math.sin(a)),
                "+b": (-math.sin(a), math.cos(a)), "-b": (math.sin(a), -math.cos(a))}
        to_cam = cam_xy - np.asarray(ctr, float)[:2]
        to_cam /= max(float(np.linalg.norm(to_cam)), 1e-9)
        rows = []
        for z in levels:
            row = {"z_above_table_mm": None, "outer_half_width_mm": {}, "inner_half_width_mm": {}}
            Q = None if P is None or not len(P) else P[np.abs(P[:, 2] - z) <= band_m]
            for k, (ux, uy) in dirs.items():
                outer = inner = None
                if Q is not None and len(Q):
                    rel = Q[:, :2] - np.asarray(ctr, float)[:2]
                    along = rel @ np.array([ux, uy])
                    perp = np.abs(rel @ np.array([-uy, ux]))
                    sel = along[(perp <= lateral_m) & (along > 0)]
                    facing = ux * to_cam[0] + uy * to_cam[1]
                    if len(sel) >= 2 and facing > 0.2:
                        outer = round(float(np.percentile(sel, 95)) * 1000.0, 1)
                    if len(sel) >= 2 and facing < -0.2 and floor_z is not None and z > floor_z + 0.003:
                        inner = round(float(np.percentile(sel, 10)) * 1000.0, 1)
                row["outer_half_width_mm"][k] = outer
                row["inner_half_width_mm"][k] = inner
            rows.append(row)
        return rows
    return fn


def depth_coverage(hm, name, size_mm):
    """cells of the object in the map / the area its detection mask suggests (an ellipse in the size box): low on
    dark, shiny or transparent objects where the D435i returns holes; None without a size"""
    try:
        sa, sb = [float(v) / 1000.0 for v in (size_mm or [])[:2]]
    except Exception:
        return None
    area = math.pi / 4.0 * sa * sb
    if area <= 1e-6:
        return None
    return float(len(hm.cells_of(name))) * hm.res * hm.res / area


def paint_box(hm, name, center_xy, size_mm, yaw_deg, top_z):
    """an object the masks named but the depth did not show (too few cells): its YOLOE box as a solid block, so the
    collision checks still see it (the old from_boxes behaviour, per object)"""
    k = hm.index_of(name)
    if k < 0:
        hm.names.append(name)
        k = len(hm.names) - 1
    sx, sy = [float(v) / 2000.0 for v in (size_mm or [40.0, 40.0])[:2]]
    yaw = math.radians(float(yaw_deg or 0.0))
    ys, xs = np.mgrid[0:hm.ny, 0:hm.nx]
    X, Y = hm.x0 + (xs + 0.5) * hm.res, hm.y0 + (ys + 0.5) * hm.res
    u = (X - center_xy[0]) * math.cos(yaw) + (Y - center_xy[1]) * math.sin(yaw)
    v = -(X - center_xy[0]) * math.sin(yaw) + (Y - center_xy[1]) * math.cos(yaw)
    m = (np.abs(u) <= sx) & (np.abs(v) <= sy) & (float(top_z) > hm.H)
    hm.H[m], hm.owner[m] = float(top_z), k
    if hasattr(hm, "known"):
        hm.known[m] = True
    return int(m.sum())


# V4.13.2 FOOTPRINT CLIP: a measured footprint much larger than the detection (or its centre far off) took cells of
# something next to it (the user's 11:39 run: cup wall pixels / arm points joined the cup) -> cells beyond the
# detection's reach become a separate unidentified obstacle
CLIP_SIZE_RATIO = 1.3
CLIP_MARGIN_M = 0.008


def footprint_suspect(g, det_center_xy, det_size_mm):
    """-> text why the measured footprint does not fit the detection, or None"""
    try:
        ds = max(float(v) for v in (det_size_mm or [])[:2]) / 1000.0
    except Exception:
        return None
    if ds <= 0.005:
        return None
    gs = max(float(v) for v in g.get("size_mm") or [0, 0]) / 1000.0
    off = float(np.linalg.norm(np.asarray(g["center_xyz_m"][:2], float) - np.asarray(det_center_xy[:2], float)))
    why = []
    if gs > CLIP_SIZE_RATIO * ds + CLIP_MARGIN_M:
        why.append(f"measured size {gs * 1000:.0f} mm > {CLIP_SIZE_RATIO:g} x detection {ds * 1000:.0f} mm")
    if off > 0.3 * ds + CLIP_MARGIN_M:
        why.append(f"measured centre {off * 1000:.0f} mm from the detection centre")
    return "; ".join(why) or None


def clip_footprint(hm, name, center_xy, det_size_mm, new_name):
    """cells of `name` farther than half the detection size (+ margin) from the detection centre -> `new_name`
    (appended to hm.names).  -> number of cells moved"""
    k = hm.index_of(name)
    if k < 0:
        return 0
    r = max(float(v) for v in (det_size_mm or [40.0, 40.0])[:2]) / 2000.0 * 1.15 + CLIP_MARGIN_M
    iy, ix = np.nonzero(hm.owner == k)
    X, Y = hm.x0 + (ix + 0.5) * hm.res, hm.y0 + (iy + 0.5) * hm.res
    far = np.hypot(X - float(center_xy[0]), Y - float(center_xy[1])) > r
    if not far.any() or far.all():
        return 0
    if new_name not in hm.names:
        hm.names.append(new_name)
    hm.owner[iy[far], ix[far]] = hm.names.index(new_name)
    return int(far.sum())


def match_ids(new: List[Dict[str, Any]], prev: Dict[str, Dict[str, Any]]) -> Dict[int, str]:
    """V4.13 STABLE IDS: index in `new` -> object id.  Same label: nearest previous object first (greedy, any
    distance - a placed object keeps its id); new objects get the next free number of their label.
    new[i] needs "slug" and "xy"; prev: id -> {"slug", "xy"}."""
    out: Dict[int, str] = {}
    used = set()
    pairs = []
    for i, n in enumerate(new):
        for oid, p in prev.items():
            if p["slug"] == n["slug"]:
                pairs.append((float(np.linalg.norm(np.asarray(n["xy"]) - np.asarray(p["xy"]))), i, oid))
    for _d, i, oid in sorted(pairs):
        if i in out or oid in used:
            continue
        out[i], _ = oid, used.add(oid)
    taken = set(prev) | set(out.values())
    for i, n in enumerate(new):
        if i in out:
            continue
        k = 1
        while f"{n['slug']}_{k}" in taken:
            k += 1
        out[i] = f"{n['slug']}_{k}"
        taken.add(out[i])
    return out


def joint_origins(fast, q) -> List[np.ndarray]:
    """base and every joint origin of the NERO chain (FastArm's own URDF chain)"""
    T = np.eye(4)
    out = [np.zeros(3)]
    for Tf, ax, k in fast.steps:
        T = T @ Tf
        if ax is not None:
            out.append(T[:3, 3].copy())
            M = np.eye(4)
            M[:3, :3] = fast._rot(ax, q[k])
            T = T @ M
    return out                                       # the gripper itself: its boxes (robot_boxes), not a capsule


def render_topview(hm, path, fence_poly=None, title="", scale=3):
    """V4.13.2 TOP VIEW per look: the height map seen from above (brightness = height, a colour per object, ids at
    the centres, unidentified obstacles red, the fence polygon) -> path; for the task record"""
    cv2 = _cv2()
    H = np.asarray(hm.H, float) - float(hm.table_z)
    own = np.asarray(hm.owner, int)
    ny, nx = H.shape
    v = np.clip(H / 0.25, 0.0, 1.0)
    img = np.zeros((ny, nx, 3), np.float32)
    img[:] = 0.15
    known = getattr(hm, "known", None)
    if known is not None:
        img[np.asarray(known, bool)] = 0.30
    rng = np.random.default_rng(7)
    cols = {}
    for k, n in enumerate(hm.names):
        cols[k] = (np.array([0.2, 0.2, 1.0]) if str(n).startswith("unidentified")
                   else rng.uniform(0.35, 1.0, 3))
        m = own == k
        img[m] = (0.35 + 0.65 * v[m])[:, None] * cols[k][None, :]
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    # robot at the top: image rows = x index flipped (x largest = the base side at the top), columns = y
    img = np.ascontiguousarray(img.transpose(1, 0, 2)[::-1])
    img = cv2.resize(img, (ny * scale, nx * scale), interpolation=cv2.INTER_NEAREST)

    def px(x, y):
        return int((y - hm.y0) / hm.res * scale), int((x - hm.x0) / hm.res * scale)

    nrow = img.shape[0]

    def pr(x, y):                                   # final image pixel (col, row): base (x = 0) at the top
        c, r = px(x, y)
        return c, nrow - 1 - r
    if fence_poly is not None:
        try:
            Pf = np.asarray(fence_poly, float).reshape(-1, 2)
            cv2.polylines(img, [np.array([pr(x, y) for x, y in Pf], np.int32).reshape(-1, 1, 2)], True,
                          (0, 200, 255), 1)
        except Exception:
            pass
    cv2.circle(img, pr(0.0, 0.0), int(BASE_EXCLUDE_M / hm.res * scale), (200, 200, 200), 1)
    for k, n in enumerate(hm.names):
        iy, ix = np.nonzero(own == k)
        if not len(iy):
            continue
        cx = hm.x0 + (ix.mean() + 0.5) * hm.res
        cy = hm.y0 + (iy.mean() + 0.5) * hm.res
        hmax = float(H[iy, ix].max()) * 1000.0
        c, r = pr(cx, cy)
        cv2.putText(img, f"{n} {hmax:.0f}mm", (c - 30, r), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    if title:
        bar = np.zeros((22, img.shape[1], 3), np.uint8)
        cv2.putText(bar, str(title).encode("ascii", "replace").decode()[:90], (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1)
        img = np.vstack([bar, img])
    cv2.imwrite(path, img)
    return path
