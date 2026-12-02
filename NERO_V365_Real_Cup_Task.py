#!/usr/bin/env python3
"""NERO V3.65 REAL CUP TASK - the simulation's stack_cups_so101 skills and parameters on the real NERO.

One brain, two bodies: the SAME CupSkills class (NERO_V362_Cup_Skills: observe_scene / plan_cup_stack / pick_cup /
place_cup_into / verify_stack / return_to_safe_pose), the same skill knobs (active cup skill, CS by default), the
same SO-101 gripper profile (NERO_V364: grasp frame with the 7 mm ring and the 45 deg roll, fixed jaw outside, 2 mm
clearance, descent along the wall, low release + sidestep) and the same LLM tool contract.  Only the body differs:

  RealIO (this module)           simulation (BackendIO / TwinIO)
  -----------------------------  -------------------------------------------------------------
  eyes   fixed D435i (Camera tab stream + hand-eye calibration T_base_cam) -> V3.66: the Camera tab's YOLOE
         object pipeline + cup axis / silhouette height (NERO_V366_Real_Cup_Yolo; no colour fallback)
  arm    joint paths through MoveIt /execute_trajectory (NERO_V313 joint path, fence-checked):
         straight segments = strict-continuity IK points (like the twin), joint moves = linear joint interpolation
  hand   SO-101 jaw on an STS3215 bus servo (NERO_V365_STS3215_Gripper): position control + torque limit clamp

Run modes (safety ladder, AGENTS.md section 8): 1 plan preview (camera + plan, the arm does not move),
2 hover dry run (pregrasp above the source cup -> up -> above the target, gripper never closes, no descent),
3 execute (the full task; scripted sequence or the LLM agent).  The start posture is the safe pose the task
returns to.  Nothing here writes into the release folder (settings: NERO_CALIB_DIR/real_cup_task.json).
"""
import json
import math
import os
import queue
import threading
import time

import numpy as np

VERSION = "V4.3"
MARKER = "V3.65 NERO REAL CUP TASK"
CALIB_DIR = os.environ.get("NERO_CALIB_DIR") or os.path.expanduser("~/Downloads/cameracalib")
SETTINGS_NAME = "real_cup_task.json"
MODES = (("plan", "① 视觉规划预览（机械臂不动）"), ("hover", "② 悬停预演（不下探、不合夹爪）"),
         ("execute", "③ 实机执行（抓杯 → 放杯）"))
DEFAULT_CFG = {
    "joint_vmax_deg_s": 12.0,       # joint moves (linear joint interpolation)
    "line_vmax_mm_s": 20.0,         # straight segments near the cups (descent / lift / lowering)
    "path_step_mm": 3.0,            # IK point spacing of a straight segment
    "joint_step_deg": 2.0,          # point spacing of a joint move
    "settle_s": 0.4,
    "tcp_tol_mm": 6.0,              # a motion is OK when the measured TCP ends this close to the goal
    "hover_dwell_s": 3.0,
    "clamp_torque_pct": None,       # None = from the skill's clamp force (STS3215 torque limit)
    "lift_settle_s": 0.5,           # real gripper: no CONNECT hold swing -> short settle only
    # V3.67 REAL GRIPPER GEOMETRY + SAFETY (real arm only; the simulation keeps its SO-101 profile)
    "clearance_mm": 8.0,            # fixed jaw -> outer cup wall during the descent (simulation: 2 mm)
    "align_rotate_mm": 60.0,        # arrive this high above the pregrasp, rotate in place to the grasp angle
    "descent_stop_mm": 10.0,        # two-stage descent: stop with the fingertips this far above the rim
    "seat_mm": None, "ring_mm": None, "roll_deg": None,      # None = NERO_V364 MOUNT (estimate)
    "tip_corr_mm": [0.0, 0.0, 0.0],  # fingertip correction in the SO-101 gripper frame (4-pose touch calibration)
    # V3.71 ARRIVE AND SETTLE: a motion ends when the arm is really at the goal and still (not when the trajectory
    # time is over); the V3.70 real log: at 4X the arm was still 80 deg away when the next step started
    "arrive_timeout_min_s": 5.0,    # waiting time for the arrival: max(this, 3 x planned time + 2 s), <= 60 s
    "still_deg": 0.3,               # "still" = every joint moved less than this within still_window_s
    "still_window_s": 0.2,
    "safe_z_m": 0.22,               # V3.71 RECOVER: straight up to this TCP height after a failed motion / fence detour
    "nested_dz_mm": None,           # V3.71 STACK VERIFY: measured base-to-base height of a nested real pair (None = not measured)
}
# V3.69 SPEED MULTIPLIER: 1X = the base speeds of the fields; joint moves scale fully up to JOINT_CAP, straight
# segments near the cups (descent / lift / lowering) only up to LINE_CAP; settle / dwell times shrink
SPEED_CHOICES = ("1X", "2X", "3X", "4X", "5X", "10X")
JOINT_CAP_DEG_S = 72.0
LINE_CAP_MM_S = 60.0


def apply_speed(cfg, mult):
    """V3.69 SPEED MULTIPLIER -> new motion cfg (joint / line speeds, settle, hover dwell) and a description"""
    k = max(1.0, float(mult))
    c = dict(cfg)
    c["joint_vmax_deg_s"] = round(min(JOINT_CAP_DEG_S, float(cfg["joint_vmax_deg_s"]) * k), 1)
    c["line_vmax_mm_s"] = round(min(LINE_CAP_MM_S, float(cfg["line_vmax_mm_s"]) * k), 1)
    c["settle_s"] = round(max(0.15, float(cfg.get("settle_s", DEFAULT_CFG["settle_s"])) / k), 2)
    c["hover_dwell_s"] = round(max(1.0, float(cfg.get("hover_dwell_s", DEFAULT_CFG["hover_dwell_s"])) / k), 1)
    c["speed_mult"] = k
    capped = [n for n, v, b in (("关节", c["joint_vmax_deg_s"], float(cfg["joint_vmax_deg_s"]) * k),
                                ("直线", c["line_vmax_mm_s"], float(cfg["line_vmax_mm_s"]) * k)) if v < b - 1e-6]
    desc = (f"{k:g}X：关节 {c['joint_vmax_deg_s']} °/s · 直线 {c['line_vmax_mm_s']} mm/s · 停稳 {c['settle_s']} s"
            + (f"（{'/'.join(capped)}已到上限）" if capped else ""))
    return c, desc


MOUNT_LIMITS = {"seat_mm": (20.0, 60.0), "ring_mm": (0.0, 30.0), "roll_deg": (-180.0, 180.0)}
EXAMPLES = (("cup_1 → cup_2", "Stack cup_1 into cup_2"), ("cup_2 → cup_1", "Put cup_2 into cup_1"))
TASK_SCENES = (
    ("stack_cups", "① 叠杯子 stack_cups"),
    ("fill_egg_holder", "② 鸡蛋入蛋托 fill_egg_holder"),
    ("sort_items", "③ 物品分类 sort_items"),
    ("tidy_desk", "④ 桌面整理 tidy_desk（听懂弦外之音 · 原装夹爪）"),       # V4.8.3 TIDY DESK
    ("general_pick_place", "⑤ General pick&place（通用抓放 · H1 V1 · LLM实时规划）"),  # V4.8.9 / V4.13 H1 V1
)
SCENE_DEFAULT_PROMPTS = {
    "stack_cups": "cup",
    "fill_egg_holder": "egg, egg carton",
    "sort_items": "banana, apple, mouse, marker",
    "tidy_desk": "banana, apple, crumpled paper, cookie pack, toy block, marker pen, computer mouse",
    "general_pick_place": "egg, cup, apple, bottle, mug, bowl, remote control, tray, storage box",   # V4.13 household
}
SCENE_EXAMPLES = {
    "stack_cups": EXAMPLES,
    "fill_egg_holder": (("egg_1 → slot_1", "Put egg_1 into slot_1"), ("全部入托", "Place all eggs into empty carton slots")),   # V4.6.8: 全部入托 = fill the carton egg by egg
    "sort_items": (("水果→红 其余→蓝", "Put the fruit into the red bin and everything else into the blue bin"),
                   ("item_1 → red", "Put item_1 into red")),
    # V4.8.3 TIDY DESK: the user describes the situation, the intent layer decides
    "tidy_desk": (("妈妈要来", "我妈妈一会儿要来"), ("要开会", "等下要开会，帮我腾个地方"),
                  ("孩子要来", "孩子一会儿来玩"), ("清垃圾", "把垃圾扔了，别的别动")),
    "general_pick_place": (("egg → cup", "pick up the egg and put it into the cup"),
                           ("apple → bowl", "put the apple into the bowl"),              # V4.13 household items
                           ("remote → box", "put the remote control into the storage box"),
                           ("bottle → tray", "put the bottle onto the tray"),
                           ("自由抓放", "把桌面上的物体抓起放到指定目标里")),
}


def load_settings(path=None):
    p = path or os.path.join(CALIB_DIR, SETTINGS_NAME)
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except Exception:
        return {}


MOUNT_REV = "V3.76"
# roll change of each mount revision (settings saved without "mount_rev" = before V3.75, the old ring at -45 deg)
_ROLL_STEP = {None: -45.0, "V3.75": -90.0}          # -> -90 = moving jaw on top (user's choice A)


def migrate_geometry_v375(geo, log=None):
    """V3.75 NEW ADAPTER RING + V3.76 SO-101 STANDARD ORIENTATION: the saved roll belongs to the mount model of the
    version that saved it.  Before V3.75 (no "mount_rev"): old ring, -45 deg -> -90 = -45; V3.75 (model 0 deg, which
    the user corrected: the SO-101 opens up / down, moving jaw on top) -> -90.  The fingertip correction
    was measured on another mount model -> reset to 0 (old value kept under "pre_<rev>"); seat / ring thickness kept.
    -> (new geometry dict, list of change lines)"""
    g = dict(geo or {})
    rev = g.get("mount_rev")
    if not g or rev == MOUNT_REV:
        return g, []
    step = _ROLL_STEP.get(rev, 0.0)
    lines = []
    old = {k: g.get(k) for k in ("roll_deg", "tip_corr_mm", "ring_mm", "seat_mm", "mount_rev")}
    if g.get("roll_deg") is not None and step:
        r = float(g["roll_deg"]) + step
        g["roll_deg"] = round((r + 180.0) % 360.0 - 180.0, 2)
        lines.append(f"偏转 {float(old['roll_deg']):+.1f}° → {g['roll_deg']:+.1f}°"
                     + ("（新转接环 + SO-101 标准方向：动指在上、上下开合）" if rev is None else "（SO-101 标准方向：上下开合、动指在上，V3.75 差了 90°）"))
    tc = [float(v) for v in (g.get("tip_corr_mm") or [0.0, 0.0, 0.0])]
    if any(abs(v) > 1e-9 for v in tc):
        g["tip_corr_mm"] = [0.0, 0.0, 0.0]
        lines.append(f"指尖修正 {tc} mm 清零（是按旧的安装模型测的，请重新做 4 姿态碰点）")
    g["pre_v375" if rev is None else f"pre_{MOUNT_REV.lower().replace('.', '')}"] = old
    g["mount_rev"] = MOUNT_REV
    if log and lines:
        log("[INFO] [V3.76 REAL] SO-101 安装方向已更新：" + "；".join(lines) + "；转接环厚度仍按 "
            f"{old['ring_mm'] if old['ring_mm'] is not None else 7.0} mm，请实测后填写。")
    return g, lines


def migrate_geometry_v391(geo, log=None):
    """V3.91 SO-101 -90 DEG STANDARD ORIENTATION FIX: earlier incremental migration from a tuned pre-V3.75/V3.75 roll
    left roll_deg at -30.0 deg in real_cup_task.json (60 deg off the real SO-101 standard mount where J7=0 opens up/down
    with the moving jaw on top = -90.0 deg).  Auto-correct -30.0 deg -> -90.0 deg once and persist."""
    g = dict(geo or {})
    if not g or g.get("v391_roll_checked"):
        return g, []
    lines = []
    if g.get("roll_deg") is not None and abs(float(g["roll_deg"]) - (-30.0)) < 1e-3:
        g["pre_v391_roll_deg"] = float(g["roll_deg"])
        g["roll_deg"] = -90.0
        lines.append("偏转 -30.0° → -90.0°（J7=0 上下开合、动爪在上标准方向，修正历史迁移 60° 偏差）")
        if log:
            log("[INFO] [V3.91 REAL] 检测到历史迁移残留的夹爪偏转 -30.0° → 已自动修正为 -90.0°（J7=0 上下开合、动爪在上）")
    g["v391_roll_checked"] = True
    return g, lines


def save_settings(d, path=None):
    p = path or os.path.join(CALIB_DIR, SETTINGS_NAME)
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(d, f, ensure_ascii=False, indent=2)
        return True
    except Exception:
        return False


def yolo_device(log=None):
    """V3.69 YOLOE DEVICE: 'cuda:0' when torch sees CUDA (forced - ultralytics was observed on the CPU: ~1 s per
    frame), else None (CPU) with the reason in the log"""
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            if log:
                log(f"[OK] [V3.69 REAL] YOLOE 用 GPU：cuda:0（{name}）")
            return "cuda:0"
        why = f"torch {torch.__version__} 看不到 CUDA（torch.cuda.is_available() = False）" + gpu_hint(torch)
    except Exception as exc:
        why = f"torch 不可用：{exc}"
    if log:
        log(f"[WARN] [V3.69 REAL] YOLOE 只能用 CPU（每帧约 1 s）：{why}")
    return None


def gpu_hint(torch=None):
    """V3.71 GPU REASON: what usually hides the GPU - CUDA_VISIBLE_DEVICES, no NVIDIA driver (nvidia-smi), driver
    too old for the torch CUDA build"""
    import shutil
    import subprocess
    parts = []
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None:
        parts.append(f"环境变量 CUDA_VISIBLE_DEVICES='{cvd}'（控制台从 start_nero.sh 启动会清掉它）")
    cu = getattr(getattr(torch, "version", None), "cuda", None) if torch is not None else None
    if cu:
        parts.append(f"torch 编译的 CUDA {cu}")
    smi = shutil.which("nvidia-smi")
    if not smi:
        parts.append("找不到 nvidia-smi（NVIDIA 驱动没装好或没加载）")
    else:
        try:
            r = subprocess.run([smi, "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True,
                               text=True, timeout=3.0)
            out = (r.stdout or r.stderr or "").strip().splitlines()
            parts.append(f"nvidia-smi：{out[0][:120]}" if out else f"nvidia-smi 无输出（rc={r.returncode}）")
        except Exception as exc:
            parts.append(f"nvidia-smi 失败：{str(exc)[:80]}")
    return ("；" + "；".join(parts) + "。下一步：在同一终端跑 nvidia-smi 和 python3 -c \"import torch;print(torch.cuda.is_available())\""
            "（驱动没加载就重启 / 检查 prime-select）") if parts else ""


def gripper_is_agx():
    """V4.8.1: the NERO AgxGripper is the selected gripper (config/gripper.json, all pages)"""
    try:
        import NERO_V48_Gripper as GG
        return GG.is_agx()
    except Exception:
        return False


def real_mount(cfg=None):
    """V3.67 REAL GRIPPER GEOMETRY: (T_l7_gripper, T_tcp_grasp, mount dict) of the real SO-101 - the NERO_V364 model
    with the measured seat / ring / roll and a fingertip correction (gripper frame) instead of the estimates"""
    import NERO_V364_SO101_Gripper as G
    c = dict(DEFAULT_CFG, **(cfg or {}))
    if gripper_is_agx():                  # V4.8.1: "gripper frame" = the AgxGripper grasp frame (T_gripper_grasp = I)
        import NERO_V481_Agx_Geom as AG
        return AG.T_l7_grasp(), AG.T_tcp_grasp(), {"seat_mm": 31.0, "ring_mm": 6.0, "roll_deg": 0.0,
                                                  "tip_corr_mm": [0.0, 0.0, 0.0], "gripper": "agx_gripper",
                                                  "tip_from_flange_mm": AG.tip_from_flange_mm()}
    seat = G.MOUNT["seat_x_m"] * 1000.0 if c.get("seat_mm") is None else float(c["seat_mm"])
    ring = G.MOUNT["ring_m"] * 1000.0 if c.get("ring_mm") is None else float(c["ring_mm"])
    roll = G.MOUNT["roll_deg"] if c.get("roll_deg") is None else float(c["roll_deg"])
    R_nom = G._rx(-G.MOUNT["roll_deg"]) @ G.R_l7_gripper()
    T_l7g = np.eye(4)
    T_l7g[:3, :3] = G._rx(roll) @ R_nom
    T_l7g[:3, 3] = [(seat + ring) / 1000.0, 0.0, G.MOUNT["axis_z_m"]]
    T_gg = G.T_gripper_grasp().copy()
    tc = [float(v) for v in (c.get("tip_corr_mm") or [0.0, 0.0, 0.0])]
    T_gg[:3, 3] = T_gg[:3, 3] + np.asarray(tc) / 1000.0
    T_tg = np.linalg.inv(G.T_L7_TCP) @ T_l7g @ T_gg
    return T_l7g, T_tg, {"seat_mm": round(seat, 2), "ring_mm": round(ring, 2), "roll_deg": round(roll, 2),
                         "tip_corr_mm": [round(v, 2) for v in tc]}


def model_fixed_tip_l7(cfg=None, tip_corr=True):
    """fixed-jaw fingertip (pad end-face centre) in link7 for the current mount (for the 4-pose touch calibration)"""
    import NERO_V364_SO101_Gripper as G
    c = dict(DEFAULT_CFG, **(cfg or {}))
    if not tip_corr:
        c["tip_corr_mm"] = [0.0, 0.0, 0.0]
    T_l7g, _T, _m = real_mount(c)
    tip = np.array([G.PAD_FIXED_CENTRE[0], 0.0, G.PAD_FIXED_CENTRE[2] - G.PAD_HALF[2]])
    tip = tip + np.asarray(c.get("tip_corr_mm") or [0, 0, 0], float) / 1000.0
    return (T_l7g[:3, :3] @ tip + T_l7g[:3, 3]), T_l7g


def tip_corr_from_touch(tcp_in_flange_m, cfg=None, max_mm=25.0):
    """V3.67: the 4-pose touch calibration (Camera tab, done with the FIXED-jaw fingertip) gives the real tip in link7;
    the difference to the model tip (without correction), in the gripper frame = the fingertip correction"""
    p_model, T_l7g = model_fixed_tip_l7(cfg, tip_corr=False)
    d = T_l7g[:3, :3].T @ (np.asarray(tcp_in_flange_m, float) - p_model) * 1000.0
    if float(np.linalg.norm(d)) > max_mm:
        return None, [round(float(v), 1) for v in d]
    return [round(float(v), 2) for v in d], [round(float(v), 1) for v in d]


def real_profile(CK, lift_settle_s=0.5, cfg=None):
    """the simulation's SO-101 profile on the real gripper: short settle (no CONNECT hold), and V3.67 real geometry /
    safety: measured mount, clearance (default 8 mm), align-rotate-descend, two-stage descent, wide plan search"""
    c = dict(DEFAULT_CFG, **{k: v for k, v in (cfg or {}).items() if v is not None})
    if gripper_is_agx():
        return agx_real_profile(CK, lift_settle_s, c)
    p = CK.so101_profile()
    _T_l7g, T_tg, m = real_mount(c)
    return CK.GripperProfile("so101", T_tg, p.open_mm,
                             f"SO-101 gripper on a {m['ring_mm']:.0f} mm ring, roll {m['roll_deg']:+.0f} deg · real STS3215",
                             approach_clearance_m=float(c["clearance_mm"]) / 1000.0,
                             approach_along_wall=p.approach_along_wall, flips=p.flips,
                             release_gap_max_mm=p.release_gap_max_mm, lift_settle_s=lift_settle_s,
                             release_tilt_max_deg=p.release_tilt_max_deg,
                             align_rotate_m=float(c["align_rotate_mm"]) / 1000.0,
                             descent_stop_above_rim_m=(None if c.get("descent_stop_mm") in (None, "")
                                                       else float(c["descent_stop_mm"]) / 1000.0),
                             wide_search_below_deg=8.0,
                             # V3.68: lenient pick (clamp + lift, then judge), fast plan (30 deg wide step, 10 s
                             # budget, start from the last good rim angles)
                             lenient_pick=True, wide_step_deg=30, plan_time_budget_s=15.0, remember_angles=True,
                             # V3.69: clear view before verifying, the camera decides whether the cup is held
                             clear_view_before_verify=True, camera_decides_grip=True,
                             # V3.71: re-check the held cup above the target, stack verify by cluster, perception
                             # retry, recover after a failed motion
                             recheck_held_before_place=True, stack_by_cluster=True, perception_retries=2,
                             recover_after_motion_failure=True,
                             nested_dz_real_mm=(None if c.get("nested_dz_mm") in (None, "") else float(c["nested_dz_mm"])))


def agx_real_profile(CK, lift_settle_s=0.5, c=None):
    """V4.8.1: the OFFICIAL gripper profile of the simulation (V3.61-V3.63 cup stacking was developed with this
    gripper: symmetric jaws, both pinch flips, vertical approach with the wall tilt) + the same real-arm options as
    the SO-101 real profile"""
    import NERO_V481_Agx_Geom as AG
    c = dict(DEFAULT_CFG, **(c or {}))
    base = CK.OFFICIAL_PROFILE
    return CK.GripperProfile("agx_gripper", AG.T_tcp_grasp(), base.open_mm,
                             (f"NERO AgxGripper + Softfin (Fin-Ray) · pyAgxArm · fin tips {AG.tip_from_flange_mm():.0f} mm "
                              f"past the flange, grasp line {AG.SOFTFIN_GRASP_FROM_TIP_MM:.0f} mm inside the tips"
                              if AG.variant() == "softfin" else
                              f"NERO AgxGripper (official) · pyAgxArm · tips {AG.tip_from_flange_mm():.0f} mm past the flange"),
                             approach_clearance_m=0.0, approach_along_wall=False, flips=base.flips,
                             release_gap_max_mm=None, lift_settle_s=lift_settle_s, release_tilt_max_deg=0.0,
                             align_rotate_m=float(c["align_rotate_mm"]) / 1000.0,
                             descent_stop_above_rim_m=(None if c.get("descent_stop_mm") in (None, "")
                                                       else float(c["descent_stop_mm"]) / 1000.0),
                             wide_search_below_deg=8.0, lenient_pick=True, wide_step_deg=30, plan_time_budget_s=15.0,
                             remember_angles=True, clear_view_before_verify=True, camera_decides_grip=True,
                             recheck_held_before_place=True, stack_by_cluster=True, perception_retries=2,
                             recover_after_motion_failure=True,
                             nested_dz_real_mm=(None if c.get("nested_dz_mm") in (None, "") else float(c["nested_dz_mm"])))


def time_joint_path(path, vmax_joint_rad, tcp_pts=None, vmax_lin=None, ramp_frac=0.2, ramp_gain=1.5):
    """time stamps (from 0) for a joint path: each segment as slow as its largest joint step / TCP step needs,
    softer start and stop (the first / last ramp_frac of the path up to (1 + ramp_gain) x slower)"""
    P = np.asarray(path, float)
    n = len(P)
    d = []
    for i in range(1, n):
        dt = float(np.max(np.abs(P[i] - P[i - 1]))) / max(vmax_joint_rad, 1e-6)
        if tcp_pts is not None and vmax_lin:
            dt = max(dt, float(np.linalg.norm(np.asarray(tcp_pts[i]) - np.asarray(tcp_pts[i - 1]))) / vmax_lin)
        d.append(max(dt, 0.02))
    tot = sum(d) or 1.0
    t, acc, out = 0.0, 0.0, [0.0]
    for di in d:
        s = (acc + di / 2.0) / tot
        f = 1.0 + ramp_gain * max(0.0, 1.0 - s / ramp_frac, 1.0 - (1.0 - s) / ramp_frac)
        acc += di
        t += di * f
        out.append(round(t, 4))
    return out


class StopRequested(Exception):
    pass


# ================================================================================================ real IO
class RealIO:
    """CupSkills IO on the real NERO.  arm: object with q() -> 7 joint angles (rad) or None, model (joint names /
    limits), exec_path(path, times, label) -> result dict; gripper: SO101RealGripper (connected) or None;
    camera_fn() -> dict(rgb, depth, K, T_base_cam, z_table, workspace)."""
    name = "real"

    def __init__(self, arm, gripper, camera_fn, log=print, cfg=None, motion_allowed=True, wrist_fn=None):
        import NERO_V362_Cup_Skills as CK
        self.CK = CK
        self.arm, self.grip, self.camera_fn, self.log = arm, gripper, camera_fn, log
        self.wrist_fn = wrist_fn
        self.cfg = dict(DEFAULT_CFG, **{k: v for k, v in (cfg or {}).items() if v is not None})
        self.fast = CK.FastArm()
        self.stop_ev = threading.Event()
        self.motion_allowed = bool(motion_allowed)
        self.home_q = None
        self.prof = real_profile(CK, float(self.cfg["lift_settle_s"]), self.cfg)
        self.T_l7g = real_mount(self.cfg)[0]
        try:
            import NERO_V364_SO101_Gripper as _G
            if self.arm is not None and isinstance(self.arm, PipelineArm):
                # V4.5 FINGERTIP Z GUARD: the fence z check uses the LOWEST SO-101 fingertip (fixed or moving jaw,
                # any opening), not the pad centre 10 mm above it (V4.4 let the tips reach z_table - 2 mm)
                self.arm.so101_tool_T = so101_tip_tool_T(self.T_l7g).tolist()
                self.arm.so101_tool_z_min_above_table_m = TIP_EXEC_GUARD_M
        except Exception:
            pass
        self.motion_log = []
        self.perc_times = []                           # V3.68: perception durations (task summary)
        self.joint_cap_deg_s = None                    # V3.71 SPEED CAP: real joint speed learned from slow arrivals
        self.on_perception = None                      # V3.71 LIVE OVERLAY: called with every perception result
        self.vision = None                             # V3.74 LLM VISION REVIEW (NERO_V374_Vision_Review.VisionReviewer)
        self.table_offset_mm = None                    # V3.74 TABLE OFFSET CHECK: fitted table - fence z_table
        self._table_warned = False
        CK.STOP_HOOK.update(fn=self.stop_ev.is_set, exc=StopRequested)   # V4.13.3: every IK search sees the stop

    # -- basics
    def emit(self, s):
        self.log(s)

    def check_stop(self):
        if self.stop_ev.is_set():
            raise StopRequested("stopped by the user")

    def sleep(self, s):
        t_end = time.time() + max(0.0, float(s))
        while time.time() < t_end:
            if self.stop_ev.is_set():
                return
            time.sleep(min(0.05, max(0.0, t_end - time.time())))

    def pose_mode(self):
        return "camera"                         # the real arm has no simulator truth

    def gripper_profile(self):
        return self.prof

    def current_q(self):
        q = self.arm.q()
        if q is None:
            raise RuntimeError("no joint feedback from the real arm (step 5/6 not green?)")
        return [float(v) for v in q]

    def tcp_pose(self):
        T = self.fast.fk(np.asarray(self.current_q(), float))
        return [float(v) for v in T[:3, 3]], self.CK.R_to_quat_xyzw(T[:3, :3])

    def cup_pose(self, cup):
        raise RuntimeError("the real arm has no ground truth: cup poses come from the fixed D435i")

    def safety_trips(self):
        return 0

    def latch_pending(self):
        return False

    def clear_latch(self, label=""):
        return True, "no safety latch on the real arm (use the hardware e-stop)"

    # -- motion
    def _refuse(self, label, why, refused=True):
        return {"ok": False, "refused": refused, "label": label, "why": why, "error": why}

    def joint_vmax_deg_s(self):
        """V3.71 SPEED CAP: the speed the paths are timed with = speed setting, capped by the learned real speed"""
        v = float(self.cfg["joint_vmax_deg_s"])
        return min(v, self.joint_cap_deg_s) if self.joint_cap_deg_s else v

    def wait_still(self, timeout_s=3.0, goal=None, tol_mm=None):
        """V3.71 ARRIVE AND SETTLE: wait until the joints are still (and, with a goal, the TCP is within tol of it)
        -> (ok, q, why)"""
        win = float(self.cfg["still_window_s"])
        lim = math.radians(float(self.cfg["still_deg"]))
        tol = float(self.cfg["tcp_tol_mm"] if tol_mm is None else tol_mm) / 1000.0
        T_goal = None if goal is None else self.fast.fk(np.asarray(goal, float))
        t_end = time.time() + float(timeout_s)
        q_prev, t_prev, q = None, None, None
        why = "no joint feedback"
        while True:
            q = self.arm.q()
            now = time.time()
            if q is not None:
                at = True
                if T_goal is not None:
                    err = float(np.linalg.norm(self.fast.fk(np.asarray(q, float))[:3, 3] - T_goal[:3, 3]))
                    at = err <= tol
                    why = f"TCP {err * 1000:.1f} mm from the goal"
                if q_prev is None or now - t_prev >= win:
                    if q_prev is not None:
                        still = max(abs(a_ - b_) for a_, b_ in zip(q, q_prev)) < lim
                        if still and at:
                            return True, q, None
                        if not still:
                            why = (why + " · " if T_goal is not None else "") + "arm still moving"
                    q_prev, t_prev = q, now
            if now >= t_end or self.stop_ev.is_set():
                return False, q, why
            time.sleep(0.03)

    def _strict_check(self, q, goal):
        """V4.6 STRICT ARRIVAL: position, orientation and every joint (for placement-critical moves)."""
        T_goal = self.fast.fk(np.asarray(goal, float))
        T_act = self.fast.fk(np.asarray(q, float))
        err_mm = float(np.linalg.norm(T_act[:3, 3] - T_goal[:3, 3])) * 1000.0
        Rd = T_goal[:3, :3].T @ T_act[:3, :3]
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(Rd)) - 1.0) / 2.0))))
        jerr = max(abs(math.degrees(a - b)) for a, b in zip(q, goal))
        ok = err_mm <= STRICT_POS_MM and ang <= STRICT_ROT_DEG and jerr <= STRICT_JOINT_DEG
        return ok, round(err_mm, 2), round(ang, 2), round(jerr, 2)

    def _execute(self, label, path, tcp_pts, vmax_lin, slow, strict=False):
        """time + execute a joint path; V3.71: start only with a still arm, then wait until the arm is REALLY at the
        path end and still (timeout from the planned time); a slow arrival teaches the real joint speed cap"""
        if not self.motion_allowed:
            return {"ok": False, "label": label, "error": "MOTION_NOT_ALLOWED in this run mode"}
        if self.stop_ev.is_set():
            return {"ok": False, "label": label, "error": "STOPPED_BY_USER"}
        ok0, q0, why0 = self.wait_still(3.0)
        if not ok0:
            return {"ok": False, "label": label, "error": f"ARM_NOT_STILL before {label}: {why0}"}
        if q0 is not None and max(abs(a_ - b_) for a_, b_ in zip(q0, path[0])) > math.radians(1.0):
            path = [list(q0)] + [list(p_) for p_ in path[1:]]     # start exactly where the arm is
        f = max(1.0, float(slow or 1.0))
        vj = self.joint_vmax_deg_s()
        times = time_joint_path(path, math.radians(vj) / f, tcp_pts, (vmax_lin / f) if vmax_lin else None)
        t0 = time.time()
        r = dict(self.arm.exec_path(path, times, label) or {"ok": False, "error": "no result"})
        rec = {"label": label, "points": len(path), "planned_s": times[-1], "elapsed_s": round(time.time() - t0, 2),
               "ok": bool(r.get("ok")), "error": r.get("error"), "joint_vmax_deg_s": round(vj / f, 1)}
        self.motion_log.append(rec)
        if not r.get("ok"):
            return {"ok": False, "label": label, "error": r.get("error"), "fence_violation": r.get("fence_violation")}
        wait = min(60.0, max(float(self.cfg["arrive_timeout_min_s"]), 3.0 * times[-1] + 2.0) - (time.time() - t0))
        arrived, q, why = self.wait_still(max(0.5, wait), goal=path[-1])
        self.sleep(float(self.cfg["settle_s"]))
        t_arr = time.time() - t0
        rec["arrived_s"] = round(t_arr, 2)
        self._learn_speed(label, times[-1], t_arr, vj / f, arrived)
        q = self.arm.q() or q
        if q is None:
            return {"ok": False, "label": label, "error": "no joint feedback after the motion"}
        T_goal = self.fast.fk(np.asarray(path[-1], float))
        T_act = self.fast.fk(np.asarray(q, float))
        err = float(np.linalg.norm(T_act[:3, 3] - T_goal[:3, 3]))
        jerr = max(abs(math.degrees(a - b)) for a, b in zip(q, path[-1]))
        ok = err * 1000.0 <= float(self.cfg["tcp_tol_mm"]) and arrived
        strict_info = None
        if ok and strict:
            # V4.6: the TCP-only 6 mm check let a wrist joint 10 deg short pass (the held egg is several cm off the
            # wrist axis); placement-critical moves need position, orientation and every joint. One corrective move.
            s_ok, e_mm, e_deg, e_j = self._strict_check(q, path[-1])
            strict_info = {"pos_mm": e_mm, "rot_deg": e_deg, "joint_deg": e_j, "corrected": False}
            if not s_ok:
                self.emit(f"[INFO] [V4.6 STRICT] {label}：到位误差 {e_mm:.1f} mm / {e_deg:.2f}° / 关节 {e_j:.2f}° "
                          f"（要求 ≤ {STRICT_POS_MM} mm / {STRICT_ROT_DEG}° / {STRICT_JOINT_DEG}°）→ 小幅修正一次")
                rc = self._joint_line(f"{label} (V4.6 strict correction)", np.asarray(q, float), np.asarray(path[-1], float), slow)
                q2 = self.arm.q() or q
                s_ok, e_mm, e_deg, e_j = self._strict_check(q2, path[-1])
                strict_info = {"pos_mm": e_mm, "rot_deg": e_deg, "joint_deg": e_j, "corrected": True,
                               "correction_ok": bool(rc.get("ok"))}
                q = q2
            if not s_ok:
                ok = False
                why = f"V4.6 STRICT: {e_mm:.1f} mm / {e_deg:.2f}° / joint {e_j:.2f}° after one correction"
            err = strict_info["pos_mm"] / 1000.0
            jerr = strict_info["joint_deg"]
        return {"ok": ok, "label": label, "tcp_error_mm": round(err * 1000, 1), "joint_error_deg": round(jerr, 2),
                "strict": strict_info,
                "kind": r.get("kind", "path"), "arrived_s": round(t_arr, 2), "planned_s": round(times[-1], 2),
                "error": None if ok else (f"ARM_NOT_AT_GOAL: {why} {t_arr:.1f} s after the start (planned "
                                          f"{times[-1]:.1f} s) - the arm did not reach the goal"
                                          if not (strict and strict_info) else f"ARM_NOT_PRECISE: {why}")}

    def _learn_speed(self, label, planned_s, t_arr, v_used, arrived):
        """V3.71 SPEED CAP: the arm needed much longer than planned -> its real joint speed is lower than the speed
        setting (NERO driver speed_percent) -> time the following paths with the measured speed"""
        if planned_s < 1.0 or t_arr <= planned_s * 1.3 + 0.5:
            return
        ratio = t_arr / planned_s
        cap = round(max(2.0, v_used / ratio), 1)
        if self.joint_cap_deg_s is None or cap < self.joint_cap_deg_s - 0.5:
            self.joint_cap_deg_s = cap
            self.emit(f"[WARN] [V3.71 REAL] 机械臂实际比设定慢：{label} 计划 {planned_s:.1f} s，实际 {t_arr:.1f} s"
                      f"{'' if arrived else '（还没到位）'} → 之后的运动按实测关节速度 {cap:.1f} °/s 定时间。"
                      "原因：实机参数 speed_percent 限制了真实速度；想更快请先调高 speed_percent（重启驱动）再用高速度档")

    def move_up_to_safe(self, label, z=None):
        """V3.71 RECOVER: straight up (path-checked) to the safe TCP height; nothing to do when already there"""
        p, q = self.tcp_pose()
        zz = float(self.cfg["safe_z_m"] if z is None else z)
        if p[2] >= zz - 0.005:
            return {"ok": True, "skipped": True}
        return self.move_line(label, [p[0], p[1], zz], q, 0.05)

    def recover_after_failure(self, label):
        """V3.71 RECOVER: after a failed motion - wait for the arm to stop, then straight up to the safe height, so
        the next tool starts from a clean posture (V3.70: the next task started next to the cups and clipped a wall)"""
        ok, _q, why = self.wait_still(8.0)
        if not ok:
            self.emit(f"[WARN] [V3.71 REAL] {label}：机械臂 8 s 内没停稳（{why}）→ 不再自动移动，请检查")
            return {"ok": False, "error": why}
        r = self.move_up_to_safe(f"V3.71 recover after {label}")
        self.emit(f"[{'OK' if r.get('ok') else 'WARN'}] [V3.71 REAL] 运动失败后收尾：已停稳"
                  + ("，已在安全高度" if r.get("skipped") else
                     ("，竖直升到安全高度" if r.get("ok") else f"，竖直上升没执行：{r.get('error') or r.get('why')}")))
        return r

    def cartesian_path(self, xyz, quat):
        """straight TCP segment from the current pose: strict-continuity IK points (like TwinIO) -> (q list, tcp list)"""
        CK = self.CK
        q_now = np.asarray(self.current_q(), float)
        T0 = self.fast.fk(q_now)
        p0, p1 = T0[:3, 3].copy(), np.asarray(xyz, float)
        q0, q1 = np.array(CK.R_to_quat_xyzw(T0[:3, :3])), np.array(quat, float)
        if q0 @ q1 < 0:
            q1 = -q1
        ang = 2 * math.acos(min(1.0, abs(float(q0 @ q1))))
        step = float(self.cfg["path_step_mm"]) / 1000.0
        n = max(2, int(math.ceil(max(np.linalg.norm(p1 - p0) / step, ang / math.radians(1.0)))))
        qs, ps, qp = [list(q_now)], [p0], list(q_now)
        for i in range(1, n + 1):
            u = i / n
            qq = q0 * (1 - u) + q1 * u
            qq /= np.linalg.norm(qq)
            p = p0 + u * (p1 - p0)
            r = self.fast.ik([qp], p, CK.quat_xyzw_to_R(qq), iters=30)
            if r[0] is None:
                return None, None, f"Cartesian corridor only {100.0 * (i - 1) / n:.1f}% (IK continuity broke)"
            qp = list(r[0])
            qs.append(qp)
            ps.append(p)
        return qs, ps, ""

    def move_line(self, label, xyz, quat, speed=0.05, slow=None, strict=False):
        try:
            qs, ps, why = self.cartesian_path(xyz, quat)
        except Exception as exc:
            return self._refuse(label, f"no joint feedback: {exc}")
        if qs is None:
            return self._refuse(label, why)
        chk = self.CK.check_joint_path(qs)
        if not chk["ok"]:
            return dict(self._refuse(label, chk["why"]), path_check=chk)
        vlin = min(float(speed), float(self.cfg["line_vmax_mm_s"]) / 1000.0)
        r = self._execute(label, qs, ps, vlin, slow, strict=strict)
        r["path_check"] = chk
        r["kind"] = "line"
        return r

    def move_joints(self, label, q, slow=None, speed=None, detour=False):
        try:
            q0 = np.asarray(self.current_q(), float)
        except Exception as exc:
            return {"ok": False, "label": label, "error": str(exc)}
        q1 = np.asarray(q, float)
        chk = self.CK.check_joint_path([list(q0), list(q1)], jump_deg=1e9)
        if not chk["ok"]:
            return {"ok": False, "label": label, "error": f"joint goal rejected: {chk['why']}"}
        r = self._joint_line(label, q0, q1, slow)
        if not r.get("ok") and (r.get("fence_violation") or "FENCE" in str(r.get("error") or "")) and not detour:
            # V3.71 FENCE DETOUR: the straight joint path clips the fence (V3.70: 69 mm < 70 mm from a wall) ->
            # straight up to the safe height first, then the joint path from there; if already high or still grazing
            # a side wall (e.g. M2-M3 wall during wrist rotation), pull 35 mm inward toward workspace centre first
            up = self.move_up_to_safe(f"{label} (V3.71 detour up)")
            if up.get("ok") and not up.get("skipped"):
                self.emit(f"[INFO] [V3.71 REAL] {label}：关节直线路径擦到围栏 → 先竖直升到安全高度再过去")
                r2 = self.move_joints(label, q, slow=slow, speed=speed, detour=True)
                r2["detour"] = "up first"
                if r2.get("ok"):
                    return r2
                r = r2
            try:
                p_now, q_quat = self.tcp_pose()
                center_xy = np.array([-0.34, 0.0], float)
                vec_in = center_xy - np.asarray(p_now[:2], float)
                dist_in = float(np.linalg.norm(vec_in))
                if dist_in > 0.015:
                    step_in = min(0.045, dist_in * 0.5) * (vec_in / dist_in)
                    p_safe = [float(p_now[0] + step_in[0]), float(p_now[1] + step_in[1]),
                              max(float(p_now[2]), float(self.cfg["safe_z_m"]))]
                    rin = self.move_line(f"{label} (V3.91 detour inward)", p_safe, q_quat, 0.05)
                    if rin.get("ok"):
                        self.emit(f"[INFO] [V3.91 REAL] {label}：靠近围栏边界 → 先向工作区中心内收 {np.linalg.norm(step_in)*1000:.0f} mm 再执行关节路径")
                        r3 = self.move_joints(label, q, slow=slow, speed=speed, detour=True)
                        r3["detour"] = "inward first"
                        return r3
            except Exception:
                pass
        return r

    def _joint_line(self, label, q0, q1, slow):
        n = max(2, int(math.ceil(math.degrees(float(np.max(np.abs(q1 - q0)))) / float(self.cfg["joint_step_deg"]))))
        path = [list(q0 + (q1 - q0) * (i / n)) for i in range(n + 1)]
        r = self._execute(label, path, None, None, slow)
        r["kind"] = "joints"
        return r

    def move_pose(self, label, xyz, quat, speed=0.10, slow=None):
        q = self.CK.ik_from(self.current_q(), xyz, self.CK.quat_xyzw_to_R(quat))
        if q is None:
            return {"ok": False, "label": label, "error": "no IK"}
        return self.move_joints(label, q, slow=slow)

    def go_home(self, label):
        """back to the posture the task started from (known collision-free), first 80 mm up if low"""
        try:
            p, q = self.tcp_pose()
            if p[2] < 0.25:
                self.move_line(f"{label} up", [p[0], p[1], p[2] + 0.08], q, 0.05)
            if self.home_q is not None:
                r = self.move_joints(f"{label} start posture", self.home_q)
                return {"ok": bool(r.get("ok")), "error": r.get("error")}
            return {"ok": True}
        except Exception as exc:
            return {"ok": False, "error": str(exc)[:300]}

    def clear_view(self, attempt, label):
        """V3.69 CLEAR VIEW VERIFY: attempt 0 = back to the start posture (out of the fixed camera's view of the cups);
        attempt 1 = additionally 100 mm straight up from there"""
        if attempt == 0:
            r = self.go_home(f"V3.69 clear view for {label}")
        else:
            p, q = self.tcp_pose()
            r = self.move_line(f"V3.69 clear view (higher) for {label}", [p[0], p[1], p[2] + 0.10], q, 0.05)
        self.emit(f"[INFO] [V3.69 REAL] 验证前让开视线（第 {attempt + 1} 次）：{'OK' if r.get('ok', True) else r.get('error')}")
        return r

    # -- gripper (virtual opening mm = simulation backend units, 2000 * q1)
    def _agx(self):
        return getattr(self.grip, "kind", "so101") == "agx_gripper"

    def gripper_open(self, mm):
        import NERO_V365_STS3215_Gripper as GR
        if not self.motion_allowed or self.grip is None:
            return {"opening_mm": round(float(mm), 1), "skipped": True}
        if self._agx():                       # V4.8: the backend's opening mm IS the AgxGripper's opening
            r = self.grip.open_gap(float(mm))
            g = r.get("gap_mm")
            # V4.8.2: a gripper that did not open stops the task (the egg pick used to descend with closed fingers)
            if r.get("error") or g is None or float(g) < min(float(mm), float(getattr(self.grip, "stroke_mm", 100.0))) - 5.0:
                raise RuntimeError(f"NERO 原装夹爪没有张开到 {float(mm):.0f} mm（{r.get('error') or f'只到 {g} mm'}）"
                                   "→ 任务停止，机械臂不再下探")
            return {"opening_mm": g, "gap_mm": g, "ok": r.get("ok"), "error": r.get("error")}
        r = self.grip.open_deg(GR.open_deg_for_virtual_mm(mm))
        a = r.get("open_deg")
        return {"opening_mm": round(GR.virtual_mm_for_open_deg(a), 1) if a is not None else None,
                "gap_mm": r.get("gap_mm"), "ok": r.get("ok"), "error": r.get("error")}

    def clamp_pct(self, force_n):
        import NERO_V365_STS3215_Gripper as GR
        v = self.cfg.get("clamp_torque_pct")
        return float(v) if v not in (None, "") else GR.clamp_torque_pct(force_n)

    def gripper_clamp(self, force_n, settle_s=None):
        import NERO_V365_STS3215_Gripper as GR
        if not self.motion_allowed or self.grip is None:
            return {"contact_left": False, "contact_right": False, "left_N": 0.0, "right_N": 0.0, "hold_active": False,
                    "opening_mm": None, "error": "gripper not available in this run mode"}
        if self._agx():                       # V4.8: force setting 0.5..3.0 from the requested N (force_level)
            import NERO_V48_Gripper as GG
            lv = GG.force_level(float(force_n))
            r = self.grip.clamp(force=lv)
            held = bool(r.get("held"))
            # V4.13: no per-pad sensing on the AgxGripper - both contact flags = "stopped on something"; the facts
            # say how the fingers ended (stalled on an object / reached closed / timeout) and how far they closed
            return {"contact_left": held, "contact_right": held, "left_N": float(force_n) if held else 0.0,
                    "right_N": float(force_n) if held else 0.0, "hold_active": held, "held": held,
                    "opening_mm": r.get("gap_mm"), "gap_mm": r.get("gap_mm"), "fingers_stopped": r.get("how"),
                    "closed_by_mm": r.get("closed_by_mm"), "force_setting": lv, "force_reading": r.get("force"),
                    "servo_errors": r.get("errors"), "error": r.get("error"),
                    "contact_note": "the AgxGripper has no pad contact sensors: both contact flags = the fingers stopped "
                                    "on something before closing", "force_note": "AgxGripper force setting (uncalibrated unless 力控标定)"}
        pct = self.clamp_pct(force_n)
        r = self.grip.clamp(pct)
        held = bool(r.get("held"))
        est = round(pct / 100.0 * self.grip.cfg["stall_torque_nm"] / GR.lever_m(), 1) if held else 0.0
        a = r.get("open_deg")
        return {"contact_left": held, "contact_right": held, "left_N": est, "right_N": est, "hold_active": held,
                "opening_mm": round(GR.virtual_mm_for_open_deg(a), 1) if a is not None else None,
                "gap_mm": r.get("gap_mm"), "torque_limit_pct": pct, "load_pct": r.get("load_pct"),
                "current_ma": r.get("current_ma"), "servo_errors": r.get("errors"), "force_note":
                "estimated from the torque limit (STS3215 has no force sensor)"}

    def gripper_state(self):
        import NERO_V365_STS3215_Gripper as GR
        st = self.grip.status() if (self.grip is not None and self.grip.connected) else None
        held = bool(self.grip.held) if self.grip is not None else False
        if self._agx():                                                # V4.8
            gap = st["gap_mm"] if st else None
            lc = getattr(self.grip, "last_clamp", None) or {}
            # V4.13: still holding = held at the clamp and the fingers have not closed toward 0 since (an object
            # that slips out lets the position-controlled fingers close on to ~0; a soft object - a paper cup - may
            # be squeezed a few mm more under the held force without being lost)
            cg = lc.get("gap_mm")
            # V4.13.2 THIN-WALL HOLD (user real run 2026-12-02 11:39): a 2 mm cup wall pinched at a 1.79 mm gap read
            # as "lost" at < 1.5 mm after the lift (0.3 mm more squeeze) and the cup was let go in the air.  Lost =
            # the fingers closed on to ~0 (< 0.6 mm; empty closed reads ~0.15 mm) or by half of a wider clamp gap
            lost_below = None if cg is None else max(0.6, min(0.5 * float(cg), float(cg) - 3.0))
            still = bool(held and gap is not None and lost_below is not None and float(gap) >= lost_below)
            return {"opening_mm": gap, "gap_mm": gap, "hold_active": still, "held": still,
                    "contact_left": still, "contact_right": still, "force_mode": held,
                    "gap_at_clamp_mm": lc.get("gap_mm"), "connected": st is not None}
        return {"opening_mm": round(GR.virtual_mm_for_open_deg(st["open_deg"]), 1) if st else None,
                "gap_mm": st["gap_mm"] if st else None, "hold_active": held, "contact_left": held,
                "contact_right": held, "force_mode": held, "connected": st is not None}

    def save_snapshot(self, tag, res=None):
        """V3.67 FAILURE SNAPSHOT of the last camera capture (NERO_CALIB_DIR/real_cup_logs) -> path or None"""
        import NERO_V366_Real_Cup_Yolo as YC
        cam = getattr(self, "last_cam", None)
        if not cam:
            return None
        try:
            path = YC.save_snapshot(cam, res if res is not None else getattr(self, "last_perception", None), tag)
            self.emit(f"[INFO] [V3.67 REAL CUP] 识别快照已保存：{path}")
            return path
        except Exception as exc:
            self.emit(f"[WARN] [V3.67 REAL CUP] 快照没保存：{exc}")
            return None

    # -- eyes
    def gripper_boxes(self, z_shift=0.0, tight=False):
        """oriented box around the active gripper (SO-101 + ring, or V4.8.8 AgxGripper/Softfin + wrist bracket)
        for robot self-filter of the cup perception; V3.67/V4.8.8 tight=True: jaw/finger outline down to fingertips
        for image occlusion & held_geometry tests."""
        import NERO_V364_SO101_Gripper as G
        try:
            T_tcp = self.fast.fk(np.asarray(self.current_q(), float))
        except Exception:
            return []
        T_l7 = T_tcp @ np.linalg.inv(self.CK.T_L7_TCP)
        is_twin_so101 = getattr(getattr(self, "grip", None), "__class__", type(None)).__name__ == "TwinGripper"
        if not is_twin_so101 and (getattr(getattr(self, "prof", None), "name", "") == "agx_gripper" or gripper_is_agx()):
            try:
                import NERO_V481_Agx_Geom as AG
                st = self.gripper_state() if hasattr(self, "gripper_state") else {}
                gap = float((st or {}).get("gap_mm") or (st or {}).get("opening_mm") or 60.0)
                tm = AG.AgxToolModel(opening_mm=gap)
                shift_vec = np.array([0.0, 0.0, float(z_shift)])
                out = []
                for name, c_l7, R_l7, h in tm.boxes:
                    if tight and name not in ("finger_a", "finger_b"):
                        continue
                    c_b = T_l7[:3, :3] @ np.asarray(c_l7, float) + T_l7[:3, 3] - shift_vec
                    R_b = T_l7[:3, :3] @ np.asarray(R_l7, float)
                    out.append((c_b, R_b, np.asarray(h, float).copy()))
                if out:
                    return out
            except Exception:
                pass
        Tg = T_l7 @ self.T_l7g                         # V3.67: the measured mount
        if tight:
            c = Tg[:3, :3] @ np.array([0.005, 0.0, -0.045]) + Tg[:3, 3]
            return [(c, Tg[:3, :3], np.array([0.040, 0.030, 0.060]))]
        c = Tg[:3, :3] @ np.array([0.012, 0.0, -0.05]) + Tg[:3, 3] - np.array([0.0, 0.0, z_shift])
        return [(c, Tg[:3, :3], np.array([0.055, 0.04, 0.075]))]

    def cup_path_validator(self, q_waypoints, z_table=0.0):
        """V4.8.8: Real-robot tool-collision (wrist camera bracket/adapter vs table) + polygon fence pre-check
        for CupSkills.plan_cup_stack. Active on real PipelineArm or when enable_cup_fence_check is True."""
        if not (isinstance(getattr(self, "arm", None), PipelineArm) or getattr(self, "enable_cup_fence_check", False)):
            return True
        try:
            obs = getattr(self, "last_perception", None) or {}
            cam = getattr(self, "last_cam", None) or {}
            zt_obs = dict(obs)
            if zt_obs.get("fence_z_table_m") is None and cam.get("z_table") is not None:
                zt_obs["fence_z_table_m"] = float(cam["z_table"])
            if zt_obs.get("table_z_m") is None:
                zt_obs["table_z_m"] = float(z_table)
            zt, _src, _err = conservative_table_z(zt_obs, try_harder=True)
            zt = max(float(z_table), float(zt))
            import NERO_V4613_Tool_Collision as TC
            tm = getattr(self, "_cup_tool_cache", None)
            if tm is None:
                tm = self._cup_tool_cache = TC.make_tool_model()
            if tm is not None and tm.ok:
                Ti = np.linalg.inv(self.CK.T_L7_TCP)
                for q in q_waypoints:
                    ok_t, _dz, _part = tm.clear_of_table(self.fast.fk(np.asarray(q, float)) @ Ti, zt)
                    if not ok_t:
                        return False
            import NERO_V315_Consistency_Safety as CS
            cache = getattr(self, "_cup_fence_cache", None)
            if cache is None:
                U = CS.load_sim_urdf()
                ws = CS.load_workspace()
                f_cfg = dict((ws or {}).get("fence") or {})
                f_cfg["margin"] = max(float(f_cfg.get("margin", 0.04)), 0.04)
                f_cfg["link_radius"] = max(float(f_cfg.get("link_radius", 0.03)), 0.03)
                so101_T = so101_tip_tool_T(self.T_l7g).tolist()
                cache = self._cup_fence_cache = (U, f_cfg, so101_T)
            U, f_cfg0, so101_T = cache
            f_cfg = dict(f_cfg0, tool_z_min_override=float(zt) + TIP_PLAN_CLEAR_M)
            viol = CS.path_fence_check(U, self.fast.joints, self.fast.joints,
                                       [list(map(float, q)) for q in q_waypoints], "base_link", f_cfg, so101_T)
            if viol:
                return False
        except Exception:
            return True
        return True

    def wrist_snapshot(self):
        """V3.87: Return current wrist camera frame + calibrated intrinsics K + Eye-in-Hand calib_eih when ready."""
        if self.wrist_fn is None:
            return None
        return self.wrist_fn()

    def perceive(self, tag):
        """V3.66 REAL CUP YOLOE PERCEPTION: fixed D435i -> the Camera tab's YOLOE object pipeline (same detector, model,
        prompt resolution, depth fusion, locate_objects) + cup axis / silhouette height / kind (NERO_V366).
        No colour fallback: YOLOE unavailable -> the perception raises, the skill aborts (PERCEPTION_UNAVAILABLE)."""
        import NERO_V366_Real_Cup_Yolo as YC
        t_p = time.perf_counter()
        cam = self.camera_fn()
        try:
            res = YC.perceive_cups_yolo(cam, robot_boxes=self.gripper_boxes(),
                                        hull_boxes=self.gripper_boxes(tight=True))
        except YC.YoloCupUnavailable as exc:
            self.emit(f"[FAIL] [V3.66 REAL CUP YOLOE] YOLOE 不可用：{exc} → 任务终止（不改用颜色法）")
            raise
        self.last_perception, self.last_cam = res, cam
        self._table_check(res, cam)
        vis_line = self._vision_review(tag, res, cam)
        # V3.68 FAST PERCEPTION: snapshots only when a run fails (the task record keeps before / after images)
        dt = time.perf_counter() - t_p
        self.perc_times.append(dt)
        self.emit(f"[V3.66 REAL CUP YOLOE] {tag} | table z {res['table_z_m'] * 1000:+.0f} mm | YOLOE {res['n_2d']} 个 | "
                  + YC.summary(res) + f" | {dt:.2f} s（{YC.timing_text(res)}）"
                  + (f" · {res.get('device')}" if res.get("device") else ""))
        if vis_line:
            self.emit(vis_line)
        if self.on_perception is not None:            # V3.71 LIVE OVERLAY: the monitor shows what the task sees
            try:
                self.on_perception(res)
            except Exception:
                pass
        return res

    def perceive_eggs(self, tag):
        """V3.93 REAL EGG + 6-SLOT CARTON PERCEPTION: uses NERO_V384_Object_Tracker.locate_eggs_and_carton +
        MultiFrameTracker on the fixed D435i stream (supports fine-tuned egg_garage / egg_carton_车库 models)."""
        import NERO_V347_Yolo_Perception as YP
        import NERO_V366_Real_Cup_Yolo as YC
        import NERO_V384_Object_Tracker as TR384
        t_p = time.perf_counter()
        cam = self.camera_fn()
        ycfg = dict(cam.get("yolo") or {})
        if not ycfg:
            raise YC.YoloCupUnavailable("YOLOE 未配置（Camera调试 → 视觉定位）")
        if ycfg.get("error"):
            raise YC.YoloCupUnavailable(ycfg["error"])
        det = ycfg.get("detector")
        if det is None:
            raise YC.YoloCupUnavailable("YOLOE 不可用：缺少检测器")
        rgb = np.asarray(cam["rgb"])
        depths = [np.asarray(d, np.float32) for d in (cam.get("depths") or [])]
        if not depths:
            raise RuntimeError("没有深度帧")
        prompts = ycfg.get("prompts") or ["egg", "egg carton"]
        if len(prompts) == 1 and prompts[0].strip().lower() == "cup":
            prompts = ["egg", "egg carton"]
        conf = float(ycfg.get("conf", 0.25))
        try:
            d2 = det.detect(rgb, ycfg.get("mode", "text"), ycfg["path"], prompts=prompts, conf=conf)
        except YP.YoloUnavailable as exc:
            raise YC.YoloCupUnavailable(str(exc))
        depth = YP.fuse_depth(depths, d2) if len(depths) > 1 else depths[0]
        if getattr(self, "_egg_tracker", None) is None:
            self._egg_tracker = TR384.MultiFrameTracker()
        zt_in = cam.get("z_table")
        all_rows, jdiag = TR384.locate_eggs_and_carton(
            d2, rgb, depth, dict(cam["K"]), np.asarray(cam["T_base_cam"], float),
            table_z=zt_in, fence_poly=cam.get("fence_poly"),
            calib_note=cam.get("calib_note"), tracker=self._egg_tracker)
        zt = float(jdiag.get("ground_z_m") if jdiag.get("ground_z_m") is not None else (zt_in or 0.0))
        eggs = []
        holder_row = None
        slot_rows = []
        dets = []
        cups_compat = []

        def _row_contour(r_row):
            bx = (r_row.get("yolo") or {}).get("box")
            for dm in d2:
                if dm.get("mask") is not None and bx and sum(abs(a - b) for a, b in zip(bx, [round(v) for v in dm["box"]])) <= 8:
                    return YC._contour(dm["mask"])
            if bx and len(bx) == 4:
                x0, y0, x1, y1 = [int(round(v)) for v in bx]
                return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
            return []

        for r in all_rows:
            did = str(r.get("det_id") or "")
            if did.startswith("egg_") and r.get("xyz_m") is not None and r.get("status") != "rejected":
                c = [float(v) for v in r["xyz_m"]]
                ax = r.get("axis_world") or [1.0, 0.0, 0.0]
                long_yaw_deg = math.degrees(math.atan2(float(ax[1]), float(ax[0])))
                grasp_yaw_deg = ((long_yaw_deg + 90.0 + 180.0) % 360.0) - 180.0
                sz = r.get("size_mm") or [55.0, 42.0]
                e_dict = dict(
                    r,
                    det_id=did,
                    kind="egg",
                    center_base=c,
                    base_xyz_m=[c[0], c[1], zt],
                    rim_xyz_m=[c[0], c[1], c[2]],
                    grasp_yaw_deg=round(grasp_yaw_deg, 1),
                    width_m=float(min(sz)) / 1000.0,
                    length_m=float(max(sz)) / 1000.0,
                    height_mm=r.get("height_mm") or round(float(min(sz)), 1),
                    conf=float((r.get("yolo") or {}).get("conf", 1.0)),
                    contour=_row_contour(r),
                )
                try:                                     # V4.8.4 BLUNT END from the mask outline on the table plane
                    e_dict["blunt_dir_xy"] = egg_blunt_dir(e_dict["contour"], dict(cam["K"]),
                                                           np.asarray(cam["T_base_cam"], float), c[2],
                                                           [float(ax[0]), float(ax[1])])
                except Exception:
                    e_dict["blunt_dir_xy"] = None
                eggs.append(e_dict)
                dets.append(e_dict)
                cups_compat.append(e_dict)
            elif did == "holder" and r.get("xyz_m") is not None:
                holder_row = r
            elif did.startswith("slot_") and r.get("xyz_m") is not None:
                slot_rows.append(r)

        carton = None
        if holder_row is not None:
            cb = [float(v) for v in holder_row["xyz_m"]]
            slots_norm = []
            for s in slot_rows:
                sc = [float(v) for v in s["xyz_m"]]
                sid_num = int(s.get("slot_index") or str(s["det_id"]).split("_")[-1])
                occ = bool(s.get("occupied"))
                s_entry = dict(
                    s,
                    slot_id=sid_num,
                    det_id=f"slot_{sid_num}",
                    center_base=sc,
                    occupied=occ,
                    kind="slot_occ" if occ else "slot_free",
                    base_xyz_m=[sc[0], sc[1], zt],
                    rim_xyz_m=sc,
                    height_mm=s.get("height_mm") or 25.0,
                    conf=float((s.get("yolo") or {}).get("conf", 1.0)),
                )
                slots_norm.append(s_entry)
                cups_compat.append(s_entry)
            carton = dict(
                holder_row,
                det_id="carton",
                kind="carton",
                center_base=cb,
                base_xyz_m=[cb[0], cb[1], zt],
                rim_xyz_m=cb,
                yaw_deg=float(holder_row.get("yaw_deg", 0.0)),
                slots=slots_norm,
                free_slots=[s["slot_id"] for s in slots_norm if not s["occupied"]],
                occupied_slots=[s["slot_id"] for s in slots_norm if s["occupied"]],
                conf=float((holder_row.get("yolo") or {}).get("conf", 1.0)),
                contour=_row_contour(holder_row),
            )
            dets.append(carton)

        out = {
            "ok": True, "scene": "fill_egg_holder", "table_z_m": round(zt, 4),
            "fence_z_table_m": (None if zt_in is None else round(float(zt_in), 4)),   # V4.5 conservative table height
            "n_2d": len(d2), "eggs": eggs, "carton": carton, "diag": jdiag,
            "dets": dets, "cups": cups_compat,
            "device": (getattr(det, "info", {}) or {}).get("device") or getattr(det, "device", None),
        }
        self.last_perception, self.last_cam = out, cam
        self._table_check(out, cam)
        dt = time.perf_counter() - t_p
        self.perc_times.append(dt)
        egg_txt = " ".join(
            f"{e['det_id']}@({e['center_base'][0]:+.3f},{e['center_base'][1]:+.3f},{e['center_base'][2]:+.3f}) "
            f"yaw={e.get('grasp_yaw_deg', 0):.0f}°"
            for e in eggs
        ) or "无鸡蛋"
        if carton:
            free_ids = carton["free_slots"]
            occ_ids = carton["occupied_slots"]
            cart_txt = (f"蛋托@({carton['center_base'][0]:+.3f},{carton['center_base'][1]:+.3f}) "
                        f"yaw={carton.get('yaw_deg', 0):.0f}° 空孔={free_ids} 已占={occ_ids}")
        else:
            cart_txt = "未识别到蛋托"
        self.emit(f"[V3.93 REAL EGG YOLOE] {tag} | table z {zt * 1000:+.0f} mm | YOLOE {len(d2)} 个 | {egg_txt} | {cart_txt} | {dt:.2f} s")
        tpl = (holder_row or {}).get("template")
        if tpl:                                       # V4.6.6 FIXED CARTON TEMPLATE: how the slots were found
            per = tpl.get("bowl_per_slot_mm")
            cov = tpl.get("depth_cov")
            self.emit(f"[V4.6.6 CARTON] 固定模板 {tpl['rows']}×{tpl['cols']}，槽距 {tpl['pitch_mm'][0]:.0f}×{tpl['pitch_mm'][1]:.0f} mm · "
                      + (f"蛋托轮廓深度覆盖 {cov * 100:.0f}%（内缩后 {tpl.get('inner_pts', 0)} 点）· " if cov is not None else "")
                      + f"{tpl['how']} · 每槽碗深 {per if per is not None else '-'} mm · 外框 {tpl['outer_box_mm'][0]:.0f}×"
                      f"{tpl['outer_box_mm'][1]:.0f} mm · 模板中心相对外框中心 {tpl['centre_vs_box_mm']} mm · "
                      f"诊断图 {tpl.get('diag_png') or '-'}")
        if self.on_perception is not None:
            try:
                self.on_perception(out)
            except Exception:
                pass
        return out

    def perceive_sort_items(self, tag):
        """V3.93 REAL SORT ITEMS PERCEPTION: fixed D435i + YOLOE -> 3D tabletop objects for RealSortSkills."""
        import NERO_V347_Yolo_Perception as YP
        import NERO_V366_Real_Cup_Yolo as YC
        t_p = time.perf_counter()
        cam = self.camera_fn()
        ycfg = dict(cam.get("yolo") or {})
        if not ycfg:
            raise YC.YoloCupUnavailable("YOLOE 未配置（Camera调试 → 视觉定位）")
        if ycfg.get("error"):
            raise YC.YoloCupUnavailable(ycfg["error"])
        det = ycfg.get("detector")
        if det is None:
            raise YC.YoloCupUnavailable("YOLOE 不可用：缺少检测器")
        rgb = np.asarray(cam["rgb"])
        depths = [np.asarray(d, np.float32) for d in (cam.get("depths") or [])]
        if not depths:
            raise RuntimeError("没有深度帧")
        prompts = ycfg.get("prompts") or ["banana", "apple", "mouse", "marker"]
        conf = float(ycfg.get("conf", 0.25))
        try:
            d2 = det.detect(rgb, ycfg.get("mode", "text"), ycfg["path"], prompts=prompts, conf=conf)
        except YP.YoloUnavailable as exc:
            raise YC.YoloCupUnavailable(str(exc))
        depth = YP.fuse_depth(depths, d2) if len(depths) > 1 else depths[0]
        zt_in = cam.get("z_table")
        objs, diag = YP.locate_objects(d2, depth, dict(cam["K"]), np.asarray(cam["T_base_cam"], float),
                                       table_z=zt_in, fence_poly=cam.get("fence_poly"), calib_note=cam.get("calib_note"))
        zt = float(diag.get("ground_z_m") if diag.get("ground_z_m") is not None else (zt_in or 0.0))
        dets, cups_compat = [], []
        for o in objs:
            if o.get("status") == "rejected" or not o.get("xyz_m"):
                continue
            c = [float(v) for v in o["xyz_m"]]
            oname = str(o.get("obj_name") or (o.get("yolo") or {}).get("name") or "item")
            bx = (o.get("yolo") or {}).get("box")
            contour = []
            for dm in d2:
                if dm.get("mask") is not None and bx and sum(abs(a - b) for a, b in zip(bx, [round(v) for v in dm["box"]])) <= 8:
                    contour = YC._contour(dm["mask"])
                    break
            it = dict(
                o,
                det_id=f"item_{len(dets) + 1}",
                kind=oname,
                center_base=c,
                base_xyz_m=[c[0], c[1], zt],
                rim_xyz_m=c,
                height_mm=o.get("height_mm") or round(max(15.0, (c[2] - zt) * 1000.0), 1),
                conf=float((o.get("yolo") or {}).get("conf", 1.0)),
                contour=contour,
            )
            dets.append(it)
            cups_compat.append(it)
        out = {
            "ok": True, "scene": "sort_items", "table_z_m": round(zt, 4),
            "fence_z_table_m": (None if zt_in is None else round(float(zt_in), 4)),
            "n_2d": len(d2),
            "items": dets, "dets": dets, "cups": cups_compat, "diag": diag,
            "device": (getattr(det, "info", {}) or {}).get("device") or getattr(det, "device", None),
        }
        self.last_perception, self.last_cam = out, cam
        self._table_check(out, cam)
        dt = time.perf_counter() - t_p
        self.perc_times.append(dt)
        txt = " ".join(f"{d['det_id']}:{d['kind']}@({d['rim_xyz_m'][0]:+.3f},{d['rim_xyz_m'][1]:+.3f})" for d in dets) or "无物品"
        self.emit(f"[V3.93 REAL SORT YOLOE] {tag} | {txt} | {dt:.2f} s")
        if self.on_perception is not None:
            try:
                self.on_perception(out)
            except Exception:
                pass
        return out

    def perceive_general(self, tag, prompts=None, use_finetuned=True):
        """V4.8.9 GENERAL PICK&PLACE PERCEPTION: fixed D435i + dynamic YOLOE prompts (combined fine-tuned + base)."""
        import NERO_V347_Yolo_Perception as YP
        import NERO_V366_Real_Cup_Yolo as YC
        import re
        import NERO_V483_Tidy as TD
        import NERO_V413_Real_HeightMap as RHM
        t_p = time.perf_counter()
        cam = self.camera_fn()
        ycfg = dict(cam.get("yolo") or {})
        if not ycfg:
            raise YC.YoloCupUnavailable("YOLOE 未配置（Camera调试 → 视觉定位）")
        if ycfg.get("error"):
            raise YC.YoloCupUnavailable(ycfg["error"])
        det = ycfg.get("detector")
        if det is None:
            raise YC.YoloCupUnavailable("YOLOE 不可用：缺少检测器")
        rgb = np.asarray(cam["rgb"])
        depths = [np.asarray(d, np.float32) for d in (cam.get("depths") or [])]
        if not depths:
            raise RuntimeError("没有深度帧")
        p_list = list(prompts) if prompts else (ycfg.get("prompts") or ["object"])
        conf = float(ycfg.get("conf", 0.25))
        m_path = ycfg["path"]
        if not use_finetuned and ";" in str(m_path):
            m_path = str(m_path).split(";")[0]
        try:
            d2 = det.detect(rgb, "text", m_path, prompts=p_list, conf=conf)
        except YP.YoloUnavailable as exc:
            raise YC.YoloCupUnavailable(str(exc))
        depth = YP.fuse_depth(depths, d2) if len(depths) > 1 else depths[0]
        zt_in = cam.get("z_table")
        objs, diag = YP.locate_objects(d2, depth, dict(cam["K"]), np.asarray(cam["T_base_cam"], float),
                                       table_z=zt_in, fence_poly=cam.get("fence_poly"), calib_note=cam.get("calib_note"))
        zt = float(diag.get("ground_z_m") if diag.get("ground_z_m") is not None else (zt_in or 0.0))
        dets, cups_compat, ents = [], [], []
        for o in objs:
            if o.get("status") == "rejected" or not o.get("xyz_m"):
                continue
            c = [float(v) for v in o["xyz_m"]]
            oname = str(o.get("obj_name") or (o.get("yolo") or {}).get("name") or "object").strip().lower()
            slug = re.sub(r"[^a-z0-9]+", "_", oname).strip("_") or "obj"
            bx = (o.get("yolo") or {}).get("box")
            contour, mask = [], None
            for dm in d2:
                if dm.get("mask") is not None and bx and sum(abs(a - b) for a, b in zip(bx, [round(v) for v in dm["box"]])) <= 8:
                    contour, mask = YC._contour(dm["mask"]), dm["mask"]
                    break
            ents.append({"o": o, "c": c, "oname": oname, "slug": slug, "xy": c[:2], "contour": contour, "mask": mask})
        # V4.13 STABLE IDS: the same object keeps its id from look to look (nearest previous object of its label)
        ids = RHM.match_ids(ents, getattr(self, "_gp_ids", None) or {})
        for i, e in enumerate(ents):
            o, c, oname, contour = e["o"], e["c"], e["oname"], e["contour"]
            oid = ids[i]
            h_mm = float(o.get("height_mm") or max(15.0, (c[2] - zt) * 1000.0))
            top_z = zt + h_mm / 1000.0
            yaw_deg = None
            try:
                yaw_deg = TD.yaw_from_contour(contour, dict(cam.get("K") or {}), cam.get("T_base_cam"), c[2])
            except Exception:
                yaw_deg = None
            it = dict(
                o,
                det_id=oid,
                kind=oname,
                center_xyz_m=c,
                center_base=c,
                base_xyz_m=[c[0], c[1], zt],
                rim_xyz_m=[c[0], c[1], top_z],
                top_z_m=round(top_z, 4),
                yaw_deg=0.0 if yaw_deg is None else round(float(yaw_deg), 1),
                height_mm=round(h_mm, 1),
                conf=float((o.get("yolo") or {}).get("conf", 1.0)),
                contour=contour,
            )
            dets.append(it)
            cups_compat.append(it)
        named = list(zip(dets, ents))
        hm, rel, hm_stats = None, None, None
        try:                                              # V4.13 REAL HEIGHT MAP (NERO_V413_Real_HeightMap)
            hm, rel, hm_stats = self._general_heightmap(cam, depths, dets, [e["mask"] for e in ents], zt)
        except Exception as exc:
            hm_stats = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            self.emit(f"[WARN] [V4.13 REAL HEIGHT MAP] 高度图失败，退回检测框（实心盒）：{hm_stats['error']}")
        # the id memory keeps the measured centres (after the height map), named objects only
        self._gp_ids = {it["det_id"]: {"slug": e["slug"], "xy": it["center_xyz_m"][:2]} for it, e in named}
        out = {
            "ok": True, "scene": "general_pick_place", "table_z_m": round(zt, 4),
            "fence_z_table_m": (None if zt_in is None else round(float(zt_in), 4)),
            "n_2d": len(d2), "objects": dets, "dets": dets, "cups": cups_compat, "diag": diag,
            "device": (getattr(det, "info", {}) or {}).get("device") or getattr(det, "device", None),
        }
        if hm is not None:                                # V4.13: H1 uses the measured map, not boxes
            out["heightmap"], out["relations"], out["heightmap_stats"] = hm, rel, hm_stats
        self.last_perception, self.last_cam = out, cam
        self._table_check(out, cam)
        self._calib_check(out)                            # V4.13.2 (warning only)
        self._save_topview(out, cam, tag)
        dt = time.perf_counter() - t_p
        self.perc_times.append(dt)
        txt = " ".join(f"{d['det_id']}@({d['center_xyz_m'][0]:+.3f},{d['center_xyz_m'][1]:+.3f}) h{d['height_mm']:.0f}"
                       for d in dets) or "无物体"
        self.emit(f"[V4.8.9 GENERAL YOLOE] {tag} | table z {zt * 1000:+.0f} mm | {txt} | {dt:.2f} s")
        if self.on_perception is not None:
            try:
                self.on_perception(out)
            except Exception:
                pass
        return out

    def reset_object_memory(self):
        """V4.13: a new task starts with fresh object ids (V4.13.2: and a fresh calibration median)"""
        self._gp_ids = {}
        self._calib_hist = []
        self._calib_warned = None

    def _general_heightmap(self, cam, depths, dets, masks, zt):
        """V4.13 REAL HEIGHT MAP: fused depth + masks -> G49 height map; each det gets the measured descriptor
        (footprint, cross sections, side profile, open cavity); the robot's own points are removed first.
        -> (hm, relations, stats); dets are updated in place."""
        import NERO_V308_Camera_Perception as P8
        import NERO_V413_Real_HeightMap as RHM
        import NERO_V49_Geometry as G49
        depth = P8.temporal_fuse(depths) if len(depths) > 1 else depths[0]
        origins, boxes = [], []
        try:
            q = self.current_q()
            origins = RHM.joint_origins(self.fast, q)
            boxes = self.gripper_boxes()
        except Exception as exc:
            self.emit(f"[WARN] [V4.13 REAL HEIGHT MAP] 没有关节反馈，不能从深度里去掉机械臂自身：{exc}")
        names = [d["det_id"] for d in dets]
        okm = [m if m is not None else np.zeros(np.asarray(depth).shape[:2], bool) for m in masks]
        hm, pts, stats = RHM.build(depth, dict(cam["K"]), np.asarray(cam["T_base_cam"], float), okm, names, zt,
                                   bounds=RHM.bounds_with_fence(cam.get("fence_poly")),
                                   joint_origins=origins, robot_boxes=boxes,
                                   fence_poly=cam.get("fence_poly"))          # V4.13.2 fence / base / arm-leak crop
        side = RHM.side_fn_from_points(pts, np.asarray(cam["T_base_cam"], float)[:3, 3][:2])
        descs, painted, clipped = [], [], []
        for d in dets:
            g = G49.describe(hm, d["det_id"], zt, side)
            why = RHM.footprint_suspect(g, d["center_xyz_m"], d.get("size_mm")) if g is not None else None
            if why:                                       # V4.13.2 FOOTPRINT CLIP
                extra = f"unidentified_{len(stats.get('unidentified') or []) + 1}"
                while extra in hm.names:
                    extra += "b"
                n_cl = RHM.clip_footprint(hm, d["det_id"], d["center_xyz_m"][:2], d.get("size_mm"), extra)
                if n_cl:
                    stats.setdefault("unidentified", []).append(extra)
                    clipped.append(d["det_id"])
                    self.emit(f"[WARN] [V4.13.2 REAL HEIGHT MAP] {d['det_id']} 的深度轮廓和检测框对不上（{why}）→ "
                              f"超出检测框的 {n_cl} 格分出去，当作未识别障碍 {extra}")
                    g = G49.describe(hm, d["det_id"], zt, side)
            cov = RHM.depth_coverage(hm, d["det_id"], d.get("size_mm"))
            if g is None or (cov is not None and cov < RHM.MIN_DEPTH_COVERAGE):
                # seen by YOLOE, too few depth cells (holes on dark / shiny / transparent objects): the detection box
                # is added as a solid block, so the object is not taken for smaller than it is
                top = max(float(d["top_z_m"]), float(g["top_z_m"]) if g else -1.0)
                RHM.paint_box(hm, d["det_id"], d["center_xyz_m"][:2], d.get("size_mm"), d.get("yaw_deg"), top)
                painted.append(d["det_id"])
                g = G49.describe(hm, d["det_id"], zt, None)
            if g is not None:
                descs.append((d, g))
        unid = []
        for n in stats.get("unidentified") or []:
            g = G49.describe(hm, n, zt, None)
            if g is not None:
                g["label"] = "unidentified"
                g["note"] = "high points outside every detection mask (not the robot): an obstacle the detector did not name"
                unid.append(g)
        G49.bottoms_in_openings([g for _d, g in descs] + unid, zt)
        for d, g in descs:
            g["label"] = d["kind"]
            g["measurement"] = ("fixed D435i depth: unseen sides not measured, bottom not measured (table or the floor "
                                "of the opening it is in)" + ("; too few depth points (holes in the depth image): the "
                                                              "detection box is added as a solid block"
                                                              if d["det_id"] in painted else ""))
            for k in ("center_xyz_m", "top_z_m", "bottom_z_m", "height_mm", "axis_a_yaw_deg", "size_mm", "size_axes",
                      "top_surface_segments_mm", "open_cavity", "side_profile", "_outline_ab", "_footprint_fill",
                      "measurement"):
                if k in g:
                    d[k] = g[k]
            if d["det_id"] in painted:                     # a fact the LLM gets (the compact description keeps it)
                d["depth_incomplete"] = ("few depth points on this object (dark / shiny / transparent?): its "
                                         "footprint includes the detection box as a solid block")
            d["yaw_deg"] = g.get("axis_a_yaw_deg", d.get("yaw_deg"))
            c = d["center_xyz_m"]
            d["center_base"], d["rim_xyz_m"] = c, [c[0], c[1], d["top_z_m"]]
            d["base_xyz_m"] = [c[0], c[1], d["bottom_z_m"]]
        for g in unid:
            g["det_id"], g["kind"] = g["object_id"], "unidentified"
            dets.append(g)
        stats["box_fallback"] = painted
        stats["footprint_clipped"] = clipped
        if stats.get("masks_wrong_size"):
            self.emit(f"[WARN] [V4.13 REAL HEIGHT MAP] 掩膜和深度图尺寸不一致（{', '.join(stats['masks_wrong_size'])}）："
                      "这些物体只能用检测框，深度图和彩色图要对齐")
        tp = stats.get("table_plane") or {}
        if tp and float(tp.get("tilt_deg") or 0.0) > 0.5:
            self.emit(f"[WARN] [V4.13 REAL HEIGHT MAP] 相机看到的桌面相对机械臂基座倾斜 {tp['tilt_deg']:.2f}°"
                      f"（中心偏 {tp.get('offset_mm_at_center')} mm）：手眼标定或桌面 z 可能有偏差，高度已按局部桌面计算")
        rel = G49.relations([g for _d, g in descs] + unid)
        if stats.get("robot_leak_points") or stats.get("near_base_points") or stats.get("outside_fence_points"):
            self.emit(f"[INFO] [V4.13.2 REAL HEIGHT MAP] 不当障碍的高点：围栏外 {stats.get('outside_fence_points', 0)}，"
                      f"基座 15 cm 内 {stats.get('near_base_points', 0)}，机械臂掩膜外 "
                      f"{stats.get('robot_leak_margin_mm')} mm 内（手眼误差漏出的机械臂点）{stats.get('robot_leak_points', 0)}")
        self.emit(f"[INFO] [V4.13 REAL HEIGHT MAP] 桌面倾斜 {tp.get('tilt_deg', '-')}°，{stats['points']} 点，去掉机械臂 {stats['robot_points_removed']}，"
                  f"看不到的格子 {stats['cells_unseen']}，未识别障碍 {len(unid)}，飞点去掉 {stats.get('flying_pixels_removed', 0)} 像素"
                  f" / 边缘碎片 {stats.get('edge_specks_dropped', 0)} 片"
                  + (f"，用检测框代替：{', '.join(painted)}" if painted else ""))
        return hm, rel, stats

    def _calib_check(self, out):
        """V4.13.2 CALIBRATION CHECK (warning only, never blocks): median over the looks of this task of the table
        tilt seen by the camera and the table offset vs the fence z_table; the estimated position error at the
        objects goes into the perception result (and the failure facts)"""
        st = out.get("heightmap_stats") or {}
        tp = st.get("table_plane") or {}
        if tp.get("tilt_deg") is None and getattr(self, "table_offset_mm", None) is None:
            return None
        hist = self.__dict__.setdefault("_calib_hist", [])
        hist.append((tp.get("tilt_deg"), getattr(self, "table_offset_mm", None)))
        del hist[:-7]
        tilts = [float(a) for a, _b in hist if a is not None]
        offs = [float(b) for _a, b in hist if b is not None]
        tilt = float(np.median(tilts)) if tilts else None
        off = float(np.median(offs)) if offs else None
        xy_mm = None if tilt is None else round(800.0 * math.tan(math.radians(tilt)), 1)
        chk = {"table_tilt_deg_median": None if tilt is None else round(tilt, 2),
               "table_offset_mm_median": None if off is None else round(off, 1), "looks": len(hist),
               "est_position_error_mm": xy_mm,
               "basis": "the table seen by the fixed camera vs the robot base frame (hand-eye calibration); about "
                        "0.8 m camera range assumed; a warning only"}
        bad = (xy_mm is not None and xy_mm > 8.0) or (off is not None and abs(off) > 8.0)
        chk["status"] = "check_calibration" if bad else "ok"
        worst = max(xy_mm or 0.0, abs(off or 0.0))
        last = self.__dict__.get("_calib_warned")
        if bad and (last is None or worst > last + 5.0):      # once per task, again only when 5 mm worse
            self._calib_warned = worst
            self.emit(f"[WARN] [V4.13.2 CALIB] 标定提醒（不拦截）：{len(hist)} 次识别的中位数 桌面倾斜 {tilt}°、桌面偏 {off} mm → "
                      f"物体位置可能偏约 {xy_mm} mm、高度偏约 {off} mm。抓不准时先在 Camera调试页复核手眼标定")
        out["calibration_check"] = chk
        return chk

    def _save_topview(self, out, cam, tag):
        """V4.13.2 TOP VIEW: the height map with object ids, one image per look, into the task record folder"""
        d = getattr(self, "topview_dir", None)
        hm = out.get("heightmap")
        if not d or hm is None:
            return None
        try:
            import NERO_V413_Real_HeightMap as RHM
            n = self.__dict__.setdefault("_topview_n", [0])
            n[0] += 1
            safe = "".join(ch if ch.isalnum() else "_" for ch in str(tag))[:40]
            path = os.path.join(d, f"look_{n[0]:02d}_{safe}_top.png")
            return RHM.render_topview(hm, path, fence_poly=(cam or {}).get("fence_poly"),
                                      title=f"look {n[0]} {tag} | table z {out.get('table_z_m')} m")
        except Exception as exc:
            self.emit(f"[WARN] [V4.13.2 TOP VIEW] 俯视图没保存：{exc}")
            return None

    def _table_check(self, res, cam):
        """V3.74 TABLE OFFSET CHECK: the table plane fitted next to the cups vs the safety fence z_table.  A large
        offset means the hand-eye calibration (or the fence height) is off: grasp heights are off by the same amount"""
        zt = (cam or {}).get("z_table")
        if zt is None or res.get("table_z_m") is None:
            return
        off = (float(res["table_z_m"]) - float(zt)) * 1000.0
        self.table_offset_mm = round(off, 1)
        if abs(off) > 5.0 and not self._table_warned:
            self._table_warned = True
            self.emit(f"[WARN] [V3.74 REAL] 识别到的桌面比安全区设定的桌面 {'低' if off < 0 else '高'} {abs(off):.0f} mm："
                      "主相机手眼标定或安全区桌面高度可能偏了，抓取高度会偏同样多。下一步：Camera调试页复核手眼标定"
                      "（标记边长填实测 38 mm），或在安全区编辑器核对桌面高度" + ("；超过 10 mm 时先别跑 ③" if abs(off) > 10.0 else ""))

    def _vision_review(self, tag, res, cam):
        """V3.74 LLM VISION REVIEW at the key perceptions -> one log line (or None)"""
        if self.vision is None or not res.get("dets") or not self.vision.wanted(tag):
            return None
        import NERO_V374_Vision_Review as VR
        rv = self.vision.review(cam["rgb"], res["dets"], context=str(tag))
        if not rv.get("ok"):
            return None
        notes = VR.apply_review(res, rv)
        items = " ".join(f"{k} {v.get('what')}" + (" 在夹爪里" if v.get("in_gripper") else "")
                         for k, v in sorted((rv.get("items") or {}).items()))
        when = "（沿用上次）" if rv.get("cached") else f"{rv.get('elapsed_s', 0)} s"
        return (f"[V3.74 VISION] {tag} | {rv.get('model')} {when} | {items}"
                + (f" | 和几何不一致：{'；'.join(notes)}" if notes else "")
                + (f" | {rv.get('scene')}" if rv.get("scene") else ""))


# ================================================================================================ multi-scene skills (V3.92)
EGG_PRE_M = 0.065
EGG_LIFT_M = 0.110
EGG_RELEASE_ABOVE_SLOT_M = 0.020
# V4.8.4 GRIP NEARER THE MIDDLE: with the stock AgxGripper jaws the egg is let go 6 mm higher (its lower tip ~1 mm
# below the cell rim, it settles into the 6-13 mm deep cell) - the fingers then clear the carton with a ~15 mm end
# offset instead of 24 mm; the Softfin fins are 25.8 mm wide and need only a few mm
EGG_RELEASE_ABOVE_SLOT_AGX_M = 0.026
EGG_SWEEP_CLEAR_M = 0.015         # V4.8.4: the held egg stays >= 15 mm above the carton / standing eggs while carried
EGG_SWEEP_CELL_R_M = 0.028        # around every empty cell centre (cell + half the wall to the next cell)
EGG_SWEEP_EGG_R_M = 0.022         # a standing egg (its own column)
EGG_SWEEP_EGG_CLEAR_M = 0.010     # the held egg stays >= 10 mm above a standing egg's top
EGG_TRANSIT_ABOVE_TOP_M = 0.035   # transit height: the egg's lowest point this far above the carton top
CARTON_TABLE_MAX_DIFF_M = 0.015   # V4.8.5: the carton is put on the measured table when it is <= 15 mm below zt
IK_EXTRA_RANDOM_SEEDS = 24        # V4.8.5: after the 5 usual seeds, 16 structured + this many fixed random seeds
IK_EXTRA_MAX_J1_DEG = 120.0       # ... a solution may not swing the base more than this from the current joints
EGG_OPEN_MM = 56.0
EGG_CLAMP_N = 4.2
EGG_MIN_HELD_GAP_MM = 14.0
EGG_MAX_HELD_GAP_MM = 52.0
EGG_HELD_CENTER_Y_M = 0.0085      # V4.3 constant - WRONG (an egg pushed onto the fixed jaw has its centre ~20 mm away);
                                  # V4.5 measures the held-egg offset at the pick instead (plan["egg_in_G_m"])

# ---- V4.5 EGG PLACE ACCURACY + FINGERTIP Z SAFETY
MARKER_V45 = "V4.5 EGG PLACE ACCURACY + FINGERTIP Z SAFETY"
TIP_PLAN_CLEAR_M = 0.005          # planning: lowest fingertip >= table + 5 mm
TIP_EXEC_GUARD_M = 0.003          # execution fence (all SO-101 tasks): lowest fingertip >= z_table + 3 mm (sort: 4 mm)
TABLE_DISAGREE_MAX_M = 0.015      # camera table vs fence z_table differ more than this -> refuse (calibration problem)
TABLE_DISAGREE_TRY_HARDER_M = 0.025   # V4.6.12 (user option A): with Try harder 15-25 mm only warns
EGG_SLOW_LAST_M = 0.015           # two-stage descent: last 15 mm slowly
PLAN_MARGIN_HEADROOM_DEG = 1.0    # planned straight lines keep 1 deg more joint margin than execution requires
EGG_SLOW_SPEED = 0.010
EGG_WRIST_LOOK_ABOVE_M = 0.120    # pre-orient wrist look: grasp origin this high above the slot, gripper pointing down
EGG_WRIST_MAX_SHIFT_M = 0.015
# ---- V4.6 EGG PLACE ACCURACY II (camera agreement, off-centre grasp, strict arrival, pre-pick slot look)
MARKER_V46 = "V4.6 EGG CAMERA AGREEMENT + STRICT ARRIVAL"
MARKER_V466 = "V4.6.6 FIXED CARTON TEMPLATE LOG"
MARKER_V462 = "V4.6.2 TEACH BAR + GRAVITY COMP + FULL-WIDTH LOG"
MARKER_V461 = "V4.6.1 MEASURED HELD GAP + WRIST LOG ONLY"
STRICT_POS_MM, STRICT_ROT_DEG, STRICT_JOINT_DEG = 2.0, 1.0, 0.5
EGG_WRIST_SMALL_MM = 6.0          # wrist vs main camera <= this: shift the grasp directly (V4.3 behaviour)
EGG_WRIST_CONFIRM_MM = 25.0       # 6..25 mm: look again from the corrected position; accept when both agree
EGG_WRIST_AGREE_MM = 4.0
MARKER_V468 = "V4.6.8 FILL CARTON + VERIFY BY RISE + TRY HARDER"
MARKER_V469 = "V4.6.9 VERIFY BY EGG COUNT + LONG-AXIS WARNING + DEPTH COVERAGE"
EGG_IN_CARTON_FRAC = 0.55         # an egg closer than this x pitch to a slot centre stands in the carton (not a source)
VERIFY_EGG_NEAR_FRAC = 0.50       # verify: an egg within this x pitch of the slot centre = placed
VERIFY_RISE_GAIN_MM = 15.0        # verify: cup middle this much higher than before the place = placed
JAW_CLEAR_M = 0.006               # place: jaw tip >= egg radius + this from an egg already standing next to the slot
JAW_REACH_M = 0.027               # jaw tip distance from the held egg's centre along the closing axis
FILL_MAX_FAILS = 3                # fill the carton: stop after this many eggs that could not be placed
MARKER_V4613 = "V4.6.13 ADAPTER + WRIST CAMERA TABLE CLEARANCE IN PLANNING"
MARKER_V4612 = "V4.6.12 TABLE HEIGHT 15-25 MM WARN WITH TRY HARDER"
MARKER_V4610 = "V4.6.10 VERIFY BY RELEASE POSITION + TRY HARDER VERIFY + UNCONFIRMED CONTINUE"
VERIFY_RAISE_M = 0.10             # V4.6.10: look k (k >= 1) from k x this higher (joint-space move if the line fails)
VERIFY_SOURCE_GONE_M = 0.025      # V4.6.10: no egg this close to where the egg was picked = it left the table
VERIFY_STRAY_EGG_M = 0.09         # V4.6.10: a table egg this close to the release point after a failed verify = fell out
EGG_LONG_AXIS_GAP_MM = 36.0       # V4.6.9: a clamp reading wider than this = the egg was gripped along its long axis
EGG_OFFCENTRE_TOL_MM = 8.0        # clamped tip gap < egg width - this -> gripped off the equator (V4.5 run: 24 mm)
SLOT_WRIST_MAX_MM = 30.0
SLOT_LOOK_POSES = ((0.0, 0.0, 0.14), (0.0, 0.0, 0.18), (0.025, 0.0, 0.16), (-0.025, 0.0, 0.16),
                   (0.0, 0.025, 0.16), (0.0, -0.025, 0.16))
# V4.13.3 EGG PLAN SPEED (live demo 2026-12-02 14:30: 60 s per plan, 250 s once): every (pitch, yaw) candidate of
# every slot asked the cuRobo server first (one RPC, up to 0.65 s) - ~170 refused candidates per slot.  The same
# layout plans in 1.5 s with FastIK alone.  Now: FastIK first for every candidate; cuRobo only for candidates FastIK
# cannot solve, within a small time budget per plan; the insertion that worked last is tried first; a hard cap on
# the whole plan (the stop button ends it at once anyway).
EGG_CUROBO_BUDGET_S = 6.0
EGG_PLAN_BUDGET_S = 40.0
_EGG_LAST_PLACE = {}              # profile name -> (pitch_deg, place yaw relative to the slot direction)
EGG_PITCH_ORDER = (-90.0, 90.0, -85.0, 85.0, -80.0, 80.0, -75.0, 75.0, -70.0, 70.0, -65.0)


def so101_tip_drop_m():
    """Lowest SO-101 fingertip below the grasp-frame origin along the approach axis, over the whole jaw range.
    Fixed jaw tip: TIP_BEYOND_GRASP_M (10 mm). The moving jaw pivots about its hinge, its tip swings ~1.5 mm deeper
    around 10 deg of jaw angle (NERO_V364 geometry)."""
    import NERO_V362_Cup_Skills as CK
    import NERO_V364_SO101_Gripper as G
    if gripper_is_agx():                                           # V4.8.1: both tips at the same depth
        import NERO_V481_Agx_Geom as AG
        return AG.tip_drop_m()
    fixed_tip_z = G.PAD_FIXED_CENTRE[2] - G.PAD_HALF[2]                 # gripper frame (z up the gripper, tips < 0)
    h = np.asarray(G.HINGE_POS, float)
    r = np.array([-G.PAD_FACE_X, 0.0, fixed_tip_z]) - h
    deepest = fixed_tip_z
    for th in np.linspace(G.JAW["theta_min"], G.JAW["theta_max"], 221):
        z = h[2] + r[0] * math.sin(th) + r[2] * math.cos(th)
        deepest = min(deepest, z)
    extra = max(0.0, fixed_tip_z - deepest)
    return float(CK.TIP_BEYOND_GRASP_M) + float(extra)


def so101_tip_tool_T(T_l7g):
    """link7 -> lowest fingertip point (grasp frame shifted along its approach axis z_G by so101_tip_drop_m())."""
    import NERO_V364_SO101_Gripper as G
    T = np.asarray(T_l7g, float) @ (np.eye(4) if gripper_is_agx() else G.T_gripper_grasp())   # V4.8.1
    S = np.eye(4)
    S[2, 3] = so101_tip_drop_m()
    return T @ S


def conservative_table_z(obs, try_harder=False):
    """V4.5: camera-fitted table height vs the safety fence z_table -> the HIGHER one (tips stay clear of both).
    V4.6.12: with Try harder a difference of 15-25 mm is a warning (source text starts with "WARN"), not a refusal;
    the grasp still uses the higher table, so the fingertips cannot hit the table.
    -> (zt, source text, error or None)"""
    zc = (obs or {}).get("table_z_m")
    zf = (obs or {}).get("fence_z_table_m")
    if zc is None and zf is None:
        return 0.0, "默认 0", None
    if zc is None or zf is None:
        z = float(zc if zc is not None else zf)
        return z, ("相机桌面" if zc is not None else "安全区 z_table"), None
    zc, zf = float(zc), float(zf)
    if try_harder and TABLE_DISAGREE_MAX_M < abs(zc - zf) <= TABLE_DISAGREE_TRY_HARDER_M:
        return max(zc, zf), (f"WARN 相机桌面比安全区 z_table {'高' if zc > zf else '低'} {abs(zc - zf) * 1000:.0f} mm"
                             f"（Try harder：15–25 mm 只警告），取较高者"), None
    if abs(zc - zf) > TABLE_DISAGREE_MAX_M:
        return max(zc, zf), "不一致", (f"相机测得的桌面比安全区 z_table {'高' if zc > zf else '低'} {abs(zc - zf) * 1000:.0f} mm"
                                       f"（> {TABLE_DISAGREE_MAX_M * 1000:.0f} mm）：手眼标定或安全区桌面高度有问题，先复核再夹蛋")
    return max(zc, zf), ("相机桌面" if zc >= zf else "安全区 z_table") + f"（两者差 {abs(zc - zf) * 1000:.1f} mm，取较高者）", None


def egg_open_mm():
    """V4.8.1: the egg pre-grasp opening (SO-101: virtual mm of the simulation; AgxGripper: real mm)"""
    if gripper_is_agx():
        import NERO_V481_Agx_Geom as AG
        return AG.EGG_OPEN_MM
    return EGG_OPEN_MM


def egg_long_axis_gap_mm():
    if gripper_is_agx():
        import NERO_V481_Agx_Geom as AG
        return AG.EGG_LONG_AXIS_GAP_MM
    return EGG_LONG_AXIS_GAP_MM


def egg_blunt_dir(contour, K, T_base_cam, z_plane, axis_xy, min_rel_diff=0.05):
    """V4.8.4 BLUNT END: the egg's outline (mask contour, image px) projected onto the horizontal plane through the egg
    centre; the widths across the long axis at +-25 % of the length are compared -> unit xy vector towards the blunt
    (wider) end, or None when the two ends differ by less than min_rel_diff (round / unclear / 3D-printed symmetric)"""
    if not contour or len(contour) < 8 or not K:
        return None
    T = np.asarray(T_base_cam, float)
    pts = []
    for u, v in contour:
        d = T[:3, :3] @ np.array([(u - K["ppx"]) / K["fx"], (v - K["ppy"]) / K["fy"], 1.0])
        if abs(d[2]) < 1e-9:
            continue
        s_ = (float(z_plane) - T[2, 3]) / d[2]
        if s_ > 0:
            pts.append((T[:3, 3] + s_ * d)[:2])
    if len(pts) < 8:
        return None
    P = np.asarray(pts)
    a = np.asarray(axis_xy, float)
    if float(np.linalg.norm(a)) < 1e-9:
        return None
    a = a / np.linalg.norm(a)
    n = np.array([-a[1], a[0]])
    c = P.mean(axis=0)
    sa, sn = (P - c) @ a, (P - c) @ n
    L = float(sa.max() - sa.min())
    if L < 0.02:
        return None

    def width_at(frac):
        sel = np.abs(sa - frac * L) < 0.12 * L
        return float(sn[sel].max() - sn[sel].min()) if int(sel.sum()) >= 2 else None
    wp, wm = width_at(0.25), width_at(-0.25)
    if wp is None or wm is None or max(wp, wm) <= 0:
        return None
    if abs(wp - wm) / max(wp, wm) < float(min_rel_diff):
        return None
    d = a if wp > wm else -a
    return [round(float(d[0]), 4), round(float(d[1]), 4)]


def egg_place_grasp_origin(tip_target, R_rel_g, egg_in_G, half_len_m):
    """V4.5: grasp-frame origin that puts the held egg's LOWER TIP on `tip_target`.
    egg_in_G = egg centre in the grasp frame measured at the pick; the egg long axis is x_G."""
    R = np.asarray(R_rel_g, float)
    ax = R[:, 0]
    down = ax if ax[2] <= 0.0 else -ax
    centre = np.asarray(tip_target, float) - float(half_len_m) * down
    return centre - R @ np.asarray(egg_in_G, float)


def parse_task_eggs(task):
    """'Put egg_1 into slot_1' / 'egg_2 -> slot_12' -> (source_egg, target_slot)"""
    import re
    t = str(task or "").lower()
    me = re.findall(r"egg_?(\d+)", t)
    ms = re.findall(r"slot_?(\d+)", t)
    src = f"egg_{me[0]}" if me else "egg_1"
    dst = f"slot_{ms[0]}" if ms else "slot_1"
    return src, dst


def is_fill_all_task(task):
    """V4.6.8: 'Place all eggs into empty carton slots' / '把所有鸡蛋放进蛋托' / 'fill the carton' -> True.
    V4.6.10: also plural wording - 'Put the eggs into the empty slots, one by one.', 'eggs', 'slots', 逐个 / 依次"""
    import re
    t = str(task or "").lower()
    if any(k in t for k in ("all egg", "all the egg", "every egg", "each egg", "fill the carton", "fill carton",
                            "one by one", "one after another", "remaining egg", "rest of the egg",
                            "所有", "全部", "每个鸡蛋", "放满", "装满", "逐个", "依次", "一个一个", "剩下的", "鸡蛋都")):
        return True
    return bool(re.search(r"\beggs\b", t) or re.search(r"\bslots\b", t))


class RealEggSkills:
    """V4.3 REAL EGG -> CARTON SKILLS:
    1. True egg-equator grasp height (`zt + 18.5 mm` pad center, `zt + 8.5 mm` fingertip bottom) + SO-101 tool_T fence alignment.
    2. Strict egg hold verification (`18.0 mm <= gap_mm <= 52.0 mm`) at clamp, after lift, and before insertion — never
       translates or inserts when the jaws closed on empty air.
    3. Explicit `orient_for_slot` wrist pitch (`+-70..90 deg` around `y_G`) so the held egg's 55 mm long axis (`x_G`)
       is rotated from horizontal to vertical (perpendicular to the table) before lowering into the carton slot."""
    STAGES = ("IDLE", "OBSERVED", "PLANNED", "HOLDING", "ORIENTED", "PLACED", "VERIFIED")
    # V4.5 EGG PLACE ACCURACY + FINGERTIP Z SAFETY:
    #   - the held-egg centre in the grasp frame is MEASURED at the pick and reused at the place; the egg's LOWER TIP
    #     (not its centre) is aimed at the slot centre -> jaw offset (~12 mm in V4.3/4.4) and tilt (~7 mm) cancel;
    #   - pitch -90 / +90 (egg truly vertical) is tried first;
    #   - before rotating the egg, a top-down wrist-camera look at the slot corrects the slot position (<= 15 mm);
    #   - grasp: pad centre at the egg equator, lowest fingertip >= table + 5 mm (checked analytically + fence with the
    #     fingertip as tool point), table = higher of camera table / fence z_table, last 15 mm of descent slow.

    def __init__(self, io, knobs=None, skill=None):
        import NERO_V362_Cup_Skills as CK
        import NERO_V364_SO101_Gripper as G
        import NERO_V372_Sort_Skills as SK72
        self.CK = CK
        self.G = G
        self.SK72 = SK72
        self.io = io
        self.prof = io.gripper_profile()
        import NERO_V481_Agx_Geom as AG                              # V4.8.1 NERO AgxGripper: end grasp + upright insert
        self.AG = AG
        self.agx = getattr(self.prof, "name", "") == "agx_gripper"
        self.skill = skill or {"code": "EG", "short_name": "Egg Into Holder (SO-101)", "source": "real_v43"}
        self.knobs = dict(knobs or CK.CUP_KNOB_DEFAULTS)
        self.stage = "IDLE"
        self.held = None
        self.plan = None
        self.cam = {}
        self.last_obs = None
        self._fast = CK.FastArm()
        self._slot_looked = False          # V4.6: pre-pick wrist slot look done for this scene
        self._slot_wrist_shift = None
        self._egg_wrist_shift = None

    def _Abort(self, reason, info=None):
        err = self.CK.CupSkills._Abort(reason, info or {})
        return err

    def _res(self, tool, ok, verification=None, reason=None, nxt=None, **extra):
        v = dict(verification or {})
        if reason:
            v["reason"] = reason
        out = {"ok": bool(ok), "tool": tool, "state_after": {"stage": self.stage, "held": self.held},
               "physical_verification": v, "recommended_next_actions": list(nxt or [])}
        if reason:
            out["reason"] = reason
        out.update(extra)
        self.io.emit(f"[{'OK' if ok else 'FAIL'}] [V4.3 EGG] {tool}: " + (reason or "done")
                     + (f" | {json.dumps(v, ensure_ascii=False)[:260]}" if v else ""))
        return out

    # ------------------------------------------------------------------ V4.8.4 egg helpers
    def _carton_base_z(self, zt):
        """V4.8.5: the table the CARTON stands on = the camera-measured table (the same camera found the cells).
        zt (the higher of camera table / fence z_table) stays for the fingertip / body clearance; with it the carton was
        taken 9-11 mm too high (user, 11-11 / 11-12: fence z_table 10 mm above the measured table) -> the end-grasp
        offset came out 23 mm instead of ~14 mm and the egg slipped out of the pads."""
        zc = (getattr(self, "last_obs", None) or {}).get("table_z_m")
        if zc is None:
            return float(zt)
        zc = float(zc)
        return zc if 0.0 <= float(zt) - zc <= CARTON_TABLE_MAX_DIFF_M else float(zt)

    def _egg_release_above_m(self):
        return EGG_RELEASE_ABOVE_SLOT_AGX_M if self.agx else EGG_RELEASE_ABOVE_SLOT_M

    def _egg_offset_mm(self):
        """end-grasp offset of this plan (V4.8.4: the smallest the carton allows; V4.8.1 fixed 24 mm)"""
        v = getattr(self, "_egg_offset_cur", None)
        return float(self.AG.EGG_OFFSET_MM if v is None else v)

    def _egg_points(self, q, egg_in_G, half_len_m, n=7):
        T = self._fast.fk(np.asarray(q, float)) @ np.linalg.inv(self.prof.T_grasp_tcp)
        Rg, pa = T[:3, :3], T[:3, 3]
        c = pa + Rg @ np.asarray(egg_in_G, float)
        return [c + Rg[:, 0] * s_ for s_ in np.linspace(-float(half_len_m), float(half_len_m), n)]

    def _egg_obstacles(self, zt):
        """cells of the carton as vertical columns: (xy, top z) - carton top, or a standing egg's top"""
        out = []
        for k, e in self.cam.items():
            if k.startswith("slot_"):
                out.append((np.asarray(e["rim"][:2], float), self._carton_base_z(zt) + self.AG.CARTON_TOP_ABOVE_TABLE_M,
                            EGG_SWEEP_CELL_R_M, EGG_SWEEP_CLEAR_M))
                if e.get("occupied"):
                    out.append((np.asarray(e["rim"][:2], float), self._carton_base_z(zt) + 0.065, EGG_SWEEP_EGG_R_M,
                                EGG_SWEEP_EGG_CLEAR_M))
        for q in getattr(self, "eggs_in_carton", []) or []:
            out.append((np.asarray(q[:2], float), self._carton_base_z(zt) + 0.065, EGG_SWEEP_EGG_R_M, EGG_SWEEP_EGG_CLEAR_M))
        return out

    def _egg_sweep_ok(self, q_list, egg_in_G, half_len_m, zt, r_egg=0.021, n=12):
        """V4.8.4 HELD EGG SWEEP: the egg (a capsule along x_G) along the joint moves q_list[0] -> q_list[1] -> ...
        stays above the table and >= EGG_SWEEP_CLEAR_M above the carton cells / standing eggs.
        -> (ok, worst clearance mm, where)"""
        obst = self._egg_obstacles(zt)
        worst = (1e9, None)
        for a, b in zip(q_list[:-1], q_list[1:]):
            qa, qb = np.asarray(a, float), np.asarray(b, float)
            for k in range(n + 1):
                for P in self._egg_points(qa + (qb - qa) * (k / float(n)), egg_in_G, half_len_m):
                    low = float(P[2]) - r_egg
                    d_t = low - (float(zt) + 0.004)
                    if d_t < worst[0]:
                        worst = (d_t, "桌面")
                    for xy, top, r_o, clr in obst:
                        if float(np.linalg.norm(P[:2] - xy)) < r_o + r_egg:
                            d = low - (top + clr)
                            if d < worst[0]:
                                worst = (d, "蛋托 / 已放的鸡蛋")
        return worst[0] >= 0.0, round(worst[0] * 1000.0, 1), worst[1]

    def _plan_transit(self, gc, sc, egg_in_G, half_len_m, zt):
        """V4.8.4: lift -> above the cell with the egg turned upright.  The V4.8.1 single joint move turned the wrist
        while moving and swept the hanging egg (52 mm below the pads with the end grasp) over the carton.
        Tries: direct joint move / joint move to a higher point above the cell + straight down / turn upright in place
        above the pick point, carry high, straight down.  -> (steps, note) or (None, why)"""
        q_lift, q_above = list(gc["q_lift"]), list(sc["q_above"])
        ok, worst, where = self._egg_sweep_ok([q_lift, q_above], egg_in_G, half_len_m, zt)
        if ok:
            return [], f"直接转过去（鸡蛋最低处离障碍 {worst:.0f} mm）"
        p_above, R_rel = np.asarray(sc["p_above"], float), sc["R_rel"]
        low_above = min(float(P[2]) for P in self._egg_points(q_above, egg_in_G, half_len_m)) - 0.021
        top = max([t for _xy, t, _r, _c in self._egg_obstacles(zt)]
                  + [self._carton_base_z(zt) + self.AG.CARTON_TOP_ABOVE_TABLE_M])
        dz = max(0.04, top + EGG_TRANSIT_ABOVE_TOP_M - low_above)
        p_hi = p_above + np.array([0.0, 0.0, dz])
        p_lift = np.asarray(gc["p_lift"], float)
        p_rot = np.array([p_lift[0], p_lift[1], max(float(p_lift[2]), float(p_hi[2]))])
        tried = [f"直接：{where}只剩 {worst:.0f} mm"]
        for mode in ("high", "rotate_first"):
            q_hi = None
            try:
                import NERO_V487_CuRobo_IK as C487
                q_hi, _ = C487.solve_pose(self._fast, q_above, p_hi, R_rel)
            except Exception:
                q_hi = None
            if q_hi is None:
                r_hi = self._fast.ik([q_above], p_hi, R_rel, iters=30)
                if not r_hi or r_hi[0] is None:
                    tried.append("高处 IK 无解")
                    break
                q_hi = list(r_hi[0])
            down = self._line_qs(q_hi, p_hi, p_above, R_rel)
            if not down:
                tried.append("高处竖直下降 IK 断开")
                break
            chain = [q_lift, q_hi]
            steps = [{"label": "carry the upright egg high above the cell", "kind": "joints", "q": q_hi}]
            if mode == "rotate_first":
                r_r = self._fast.ik([q_hi, q_lift], p_rot, R_rel, iters=30)
                if not r_r or r_r[0] is None:
                    tried.append("原地竖蛋 IK 无解")
                    continue
                q_rot = list(r_r[0])
                chain = [q_lift, q_rot, q_hi]
                steps = [{"label": "turn the egg upright above the pick point", "kind": "joints", "q": q_rot}] + steps
            ok, worst, where = self._egg_sweep_ok(chain, egg_in_G, half_len_m, zt)
            ok_l, worst_l, _w = self._egg_sweep_ok(down, egg_in_G, half_len_m, zt, n=1) if ok else (False, None, None)
            jchk = self.CK.check_joint_path(chain + down[1:], jump_deg=1e9)
            if ok and ok_l and jchk.get("ok") and self._check_path_fence(chain + down[1:], zt):
                steps.append({"label": "straight down above the cell", "kind": "line", "p": p_above, "R": R_rel})
                return steps, (f"经高处（+{dz * 1000:.0f} mm）" + ("、先原地竖起鸡蛋" if mode == "rotate_first" else "")
                               + f"：鸡蛋最低处离障碍 {min(worst, worst_l):.0f} mm")
            tried.append(f"{mode}：" + (f"{where} {worst:.0f} mm" if not ok else "关节 / 围栏"))
        return None, "；".join(tried)

    def _safe_grasp_z_v45(self, zt: float, egg_width_m: float = 0.042) -> float:
        """V4.5: pad centre (grasp origin) at the egg equator, raised if needed so the LOWEST fingertip (either jaw,
        any opening) stays >= TIP_PLAN_CLEAR_M above the table."""
        equator = float(zt) + 0.5 * float(egg_width_m)
        return max(equator, float(zt) + so101_tip_drop_m() + TIP_PLAN_CLEAR_M)

    def _safe_grasp_z(self, zt: float, target_tip_above_table_m: float = 0.0085) -> float:
        """Compute grasp-frame Z (SO-101 rubber pad center) so that:
        - Physical SO-101 fingertips (`TIP_BEYOND_GRASP_M = 10 mm` below pad center) sit `target_tip_above_table_m`
          (`8.5 mm`) above `table_z`, placing the `20 mm` tall rubber pad center at `zt + 18.5 mm` (`2.5 mm` below the
          `21 mm` equator of a lying 42 mm egg) so the jaws firmly pinch the egg's equator without scraping the table."""
        return float(zt) + float(self.CK.TIP_BEYOND_GRASP_M) + float(target_tip_above_table_m)

    def _is_egg_held(self, clamp_res=None, state_res=None):
        """Strictly verify whether an egg (short axis ~40-44 mm) is held between the SO-101 jaws.
        Rejects empty clamps (`gap_mm < 18.0 mm`, where `SO101RealGripper.clamp` sets `hold_active=True` due to the
        0.3 mm paper-cup wall threshold) as well as unclosed jaws (`gap_mm > 52.0 mm`)."""
        st = dict(state_res if state_res is not None else (self.io.gripper_state() or {}))
        cl = dict(clamp_res or {})
        gap_mm = st.get("gap_mm") if st.get("gap_mm") is not None else cl.get("gap_mm")
        if gap_mm is not None and self.agx:                            # V4.8.1: the AgxGripper reads the egg width
            g = float(gap_mm)
            lo, hi = self.AG.egg_held_gap_mm()                          # V4.8.4: Softfin wraps -> lower
            if g < lo:
                return False, g, f"两指开口 {g:.1f} mm < {lo:.0f} mm（鸡蛋宽约 42 mm：空夹 / 没夹到）"
            if g > hi:
                return False, g, f"两指开口 {g:.1f} mm > {hi:.0f} mm（没合拢到鸡蛋上）"
            return True, g, f"两指开口 {g:.1f} mm 在鸡蛋夹持范围 [{lo:.0f}, {hi:.0f}] mm"
        if gap_mm is not None:
            g = float(gap_mm)
            if g < EGG_MIN_HELD_GAP_MM:
                return False, g, f"夹爪指尖缝隙 {g:.1f} mm < {EGG_MIN_HELD_GAP_MM:.0f} mm（鸡蛋宽约 42 mm，当前为空夹闭合/未抓起）"
            if g > EGG_MAX_HELD_GAP_MM:
                return False, g, f"夹爪指尖缝隙 {g:.1f} mm > {EGG_MAX_HELD_GAP_MM:.0f} mm（夹爪未合拢到鸡蛋表面）"
            return True, g, f"夹爪指尖缝隙 {g:.1f} mm 处于鸡蛋有效夹持范围 [{EGG_MIN_HELD_GAP_MM:.0f}, {EGG_MAX_HELD_GAP_MM:.0f}] mm"
        held_flag = bool(cl.get("hold_active") or st.get("hold_active"))
        return held_flag, None, ("hold_active=True (无舵机缝隙遥测)" if held_flag else "hold_active=False")

    def _top_grasp_tcp(self, point_xyz, yaw_deg, half_width_m: float = 0.0):
        """Top-down grasp frame -> TCP pose (p_tcp, R_tcp) for picking a horizontally lying egg from the table.
        In this frame, `x_G` is along the egg's 55 mm long axis (horizontal), `y_G` is the jaw closing axis (across
        the egg's 42 mm short axis), and `z_G = [0, 0, -1]` points straight down."""
        R_g = self.SK72.grasp_R(math.radians(float(yaw_deg)))
        yG = R_g[:, 1]
        p_a = np.asarray(point_xyz, float).copy()
        if half_width_m > 0.0:
            p_a = p_a - (float(half_width_m) + self.SK72.FIXED_PAD_GAP_M - self.G.WALL_HALF) * yG
        return self.prof.tcp_from_grasp(p_a, R_g)

    def _slot_vertical_grasp_R(self, yaw_deg: float, pitch_deg: float = -85.0) -> np.ndarray:
        """Construct the grasp frame orientation `R_rel` for inserting the held egg into a carton slot:
        Starts from `grasp_R(yaw_deg)` (where `x_G` is the egg's 55 mm long axis and `y_G` is the jaw closing axis)
        and pitches around `y_G` by `pitch_deg` (target -85..+90 deg) so that `x_G` (the egg's long axis) becomes
        VERTICAL (`[0, 0, +-1]`, perpendicular to the table) while `y_G` stays horizontal pinching the egg's waist."""
        R0 = self.SK72.grasp_R(math.radians(float(yaw_deg)))
        th = math.radians(float(pitch_deg))
        c, s = math.cos(th), math.sin(th)
        Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], float)
        return R0 @ Ry

    def _slot_vertical_tcp(self, point_xyz, yaw_deg: float, pitch_deg: float = -85.0, held_center_y_m: float = EGG_HELD_CENTER_Y_M):
        """Compute `(p_tcp, R_tcp, R_rel_g)` for vertical-egg slot insertion so that the HELD EGG'S TRUE CENTER
        (located at `+held_center_y_m` along `y_G` from the SO-101 fixed jaw face) and lower tip align directly over
        the slot center `point_xyz`."""
        R_rel_g = self._slot_vertical_grasp_R(yaw_deg, pitch_deg)
        yG = R_rel_g[:, 1]
        xG = R_rel_g[:, 0]
        p_a = np.asarray(point_xyz, float).copy()
        if held_center_y_m > 0.0:
            p_a = p_a - float(held_center_y_m) * yG
        p_tcp, R_tcp = self.prof.tcp_from_grasp(p_a, R_rel_g)
        return p_tcp, R_tcp, R_rel_g

    def _init_fence_checker(self, zt: float):
        if not hasattr(self, "_urdf_fence_cache"):
            try:
                import NERO_V315_Consistency_Safety as CS
                U = CS.load_sim_urdf()
                ws = CS.load_workspace()
                f_cfg = dict((ws or {}).get("fence") or {})
                # Enforce at least the real-robot 70 mm wall clearance (40 mm margin + 30 mm link_radius) during planning
                f_cfg["margin"] = max(float(f_cfg.get("margin", 0.04)), 0.04)
                f_cfg["link_radius"] = max(float(f_cfg.get("link_radius", 0.03)), 0.03)
                T_l7g, _, _ = real_mount(getattr(self.io, "cfg", None))
                so101_T = so101_tip_tool_T(T_l7g).tolist()      # V4.5: lowest fingertip, not the pad centre
                self._urdf_fence_cache = (CS, U, f_cfg, so101_T)
            except Exception:
                self._urdf_fence_cache = None
        return self._urdf_fence_cache

    def _tool_model(self):
        """V4.6.13: the printed adapter + wrist camera cradle + ArUco plate (NERO_V4613_Tool_Collision), once"""
        if not hasattr(self, "_tool_cache"):
            try:
                import NERO_V4613_Tool_Collision as TC
                self._tool_cache = TC.make_tool_model()             # V4.8.1: SO-101 adapter or AgxGripper + bracket
                self.io.emit(f"[{'INFO' if self._tool_cache.ok else 'WARN'}] [V4.6.13 TOOL] {self._tool_cache.note}")
            except Exception as exc:
                self._tool_cache = None
                self.io.emit(f"[WARN] [V4.6.13 TOOL] 转接环 / 相机支架碰撞模型没加载：{exc}")
        return self._tool_cache if (self._tool_cache is not None and self._tool_cache.ok) else None

    def _tool_clear(self, qs, zt):
        """V4.6.13: every joint state in qs keeps the adapter / camera boxes above the table -> (ok, worst)"""
        tm = self._tool_model()
        if tm is None:
            return True, None
        Ti = np.linalg.inv(self.CK.T_L7_TCP)
        worst = None
        for q in qs:
            ok, dz, part = tm.clear_of_table(self._fast.fk(np.asarray(q, float)) @ Ti, zt)
            if worst is None or dz < worst[0]:
                worst = (dz, part)
            if not ok:
                return False, worst
        return True, worst

    def _check_path_fence(self, q_waypoints, zt: float) -> bool:
        """Verify that every waypoint and interpolated joint step along `q_waypoints` stays strictly inside the
        workspace polygon fence (including `link3` / `link2~link3` against the `M1-M2` side wall).
        V4.6.13: also the printed adapter, the wrist camera cradle / lens and the ArUco plate stay >= clearance above
        the table (self._fence_why says which check failed)."""
        self._fence_why = None
        dense = []
        for idx in range(len(q_waypoints) - 1):
            qa = np.asarray(q_waypoints[idx], float)
            qb = np.asarray(q_waypoints[idx + 1], float)
            for k in range(5):
                dense.append(qa + (qb - qa) * (k / 4.0))
        ok_t, worst = self._tool_clear(dense or [np.asarray(q, float) for q in q_waypoints], zt)
        if not ok_t:
            self._fence_why = ("tool", worst)
            return False
        cache = self._init_fence_checker(zt)
        if not cache:
            return True
        CS, U, f_cfg0, so101_T = cache
        f_cfg = dict(f_cfg0)
        f_cfg["tool_z_min_override"] = float(zt) + TIP_PLAN_CLEAR_M      # V4.5: per call (zt may change)
        pts = []
        for idx in range(len(q_waypoints) - 1):
            qa = np.asarray(q_waypoints[idx], float)
            qb = np.asarray(q_waypoints[idx + 1], float)
            n_seg = 24 if idx == 0 else 3            # V4.8.4: the first (joint) move as densely as the execution
            for k in range(n_seg + (1 if idx == len(q_waypoints) - 2 else 0)):
                pts.append(list(qa + (qb - qa) * (k / float(n_seg))))
        viol = CS.path_fence_check(U, self._fast.joints, self._fast.joints, pts, "base_link", f_cfg, so101_T)
        if viol:
            self._fence_why = ("fence", None)
            return False
        # Also verify against live RealPipeline safety_fn if attached
        arm = getattr(self.io, "arm", None)
        pipe = getattr(arm, "pipe", None) if arm is not None else None
        model = getattr(arm, "model", None) if arm is not None else None
        if pipe is not None and model is not None and hasattr(pipe, "fence_goal_check"):
            for qw in q_waypoints[1:]:
                ok_g, _txt, _v = pipe.fence_goal_check(model, qw, tool_T=so101_T, tool_z_min_above_table_m=TIP_PLAN_CLEAR_M)
                if not ok_g:
                    self._fence_why = ("fence", None)
                    return False
        return True

    def _fast_ik_chain(self, waypoints, q_seed):
        """V4.8.7: Default cuRobo GPU IK chain solver with automatic fallback to 45-seed FastArm IK."""
        try:
            import NERO_V487_CuRobo_IK as C487
            qs_cu, chk_cu = C487.solve_chain(self._fast, self.CK.check_joint_path, waypoints, q_seed,
                                             max_j1_deg=IK_EXTRA_MAX_J1_DEG)
            if qs_cu and chk_cu:
                self._last_ik_solver = "curobo"
                return qs_cu, chk_cu
        except Exception:
            pass
        p0 = waypoints[0][1]
        a1 = math.atan2(float(p0[1]), float(p0[0]))
        a1 = a1 + math.pi if a1 < 0 else a1 - math.pi
        seeds = [
            [a1, 0.2, 0.0, 0.8, 0.0, 0.4, 0.0],
            [a1, 0.2, 0.0, 0.8, 0.0, -0.3, 0.0],
            list(q_seed),
            [a1, 0.55, 0.0, 1.4, 0.0, 0.4, 0.9],
            [a1, 0.55, 0.0, 1.4, 0.0, -0.3, -0.9],
        ]
        def chain_from(sd):
            r0 = self._fast.ik([sd], waypoints[0][1], waypoints[0][2], iters=35)
            if not r0 or r0[0] is None:
                return None, None
            qs = [list(r0[0])]
            qp = qs[0]
            for _name, p, R in waypoints[1:]:
                r = self._fast.ik([qp], p, R, iters=30)
                if not r or r[0] is None:
                    return None, None
                qp = list(r[0])
                qs.append(qp)
            chk = self.CK.check_joint_path(qs, jump_deg=1e9)
            return (qs, chk) if chk.get("ok") else (None, None)
        for sd in seeds:
            qs, chk = chain_from(sd)
            if qs:
                self._last_ik_solver = "fast_ik_45seeds"
                return qs, dict(chk, ik_solver="fast_ik_45seeds")
        # V4.8.5 MORE ARM POSTURES: the 7-DoF arm has many postures for one gripper pose; the 5 seeds above miss the
        # ones with the elbow / wrist turned (user 11-12: an egg at yaw -139 deg -> "IK 无解" for all 6 grasp
        # directions; 300 random seeds found all 6 with 11-20 deg joint margin).  Structured + fixed random seeds;
        # among the solutions: a normal joint margin first, then the one closest to the current joints.
        best, best_key = (None, None), None
        q0 = np.asarray(q_seed, float)
        for sd in self._extra_ik_seeds(a1):
            qs, chk = chain_from(sd)
            if not qs or abs(float(qs[0][0]) - float(q0[0])) > math.radians(IK_EXTRA_MAX_J1_DEG):
                continue
            key = (-int(float(chk.get("min_margin_deg", 0.0)) >= 6.0), float(np.linalg.norm(np.asarray(qs[0]) - q0)))
            if best_key is None or key < best_key:
                best, best_key = (qs, dict(chk, extra_seed=True, ik_solver="fast_ik_45seeds")), key
        if best[0] is not None:
            self._last_ik_solver = "fast_ik_45seeds"
        return best

    def _extra_ik_seeds(self, a1):
        if getattr(self, "_ik_seed_cache", None) is None:
            import itertools
            L = np.asarray(self.CK.JOINT_LIMITS, float)
            out = [[0.0, j2, j3, 1.6, j5, -0.3, j7]
                   for j2, j3, j5, j7 in itertools.product((0.4, 1.1), (-1.2, 1.2), (-1.3, 1.3), (-1.1, 1.1))]
            rng = np.random.default_rng(485)
            out += [list(rng.uniform(L[:, 0] * 0.85, L[:, 1] * 0.85)) for _ in range(IK_EXTRA_RANDOM_SEEDS)]
            self._ik_seed_cache = out
        return [[a1] + sd[1:] if i < 16 else sd for i, sd in enumerate(self._ik_seed_cache)]

    def _line_qs(self, q_start, p0, p1, R, step_m=0.003):
        """V4.5: IK along the straight line p0 -> p1 (fixed orientation), like RealIO.cartesian_path -> qs or None.
        Planning checks the same points the execution will check (V4.4 checked only the end points)."""
        p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
        n = max(2, int(math.ceil(float(np.linalg.norm(p1 - p0)) / step_m)))
        qs, qp = [list(q_start)], list(q_start)
        for i in range(1, n + 1):
            r = self._fast.ik([qp], p0 + (p1 - p0) * (i / n), R, iters=30)
            if not r or r[0] is None:
                return None
            qp = list(r[0])
            qs.append(qp)
        return qs

    def observe_scene(self, **_):
        res = self.io.perceive_eggs("observe_scene")
        self.last_obs = res
        self._slot_looked, self._slot_wrist_shift, self._egg_wrist_shift = False, None, None   # V4.6: new scene
        self.cam = {}
        eggs_out = []
        # V4.6.8 FILL CARTON: an egg standing in the carton (close to a slot centre) is not a source egg
        slot_xy = [np.asarray(s_["center_base"][:2], float) for s_ in ((res.get("carton") or {}).get("slots") or [])]
        pm = (res.get("carton") or {}).get("pitch_mm") or [47.0, 47.0]
        lim = EGG_IN_CARTON_FRAC * min(float(pm[0]), float(pm[1])) / 1000.0
        src_eggs, self.eggs_in_carton = [], []
        for e in res.get("eggs") or []:
            c_ = np.asarray(e["center_base"][:2], float)
            if (slot_xy and min(float(np.linalg.norm(c_ - q)) for q in slot_xy) < lim) or self._near_placed(c_):
                self.eggs_in_carton.append([float(v) for v in e["center_base"]])
            else:
                src_eggs.append(e)
        for i, e in enumerate(src_eggs):
            eid = f"egg_{i + 1}"
            c = [float(v) for v in e["center_base"]]
            w_m = float(e.get("width_m", 0.042))
            l_m = float(e.get("length_m", 0.055))
            self.cam[eid] = {"rim": np.array(c, float), "base": np.array([c[0], c[1], res["table_z_m"]], float),
                             "in_stack": "egg", "yaw_deg": float(e.get("grasp_yaw_deg", 0.0)),
                             "width_m": w_m, "length_m": l_m, "raw": e,
                             "blunt_dir": e.get("blunt_dir_xy")}       # V4.8.4
            eggs_out.append({"id": eid, "center_xyz_m": [round(v, 4) for v in c],
                             "grasp_yaw_deg": round(float(e.get("grasp_yaw_deg", 0.0)), 1),
                             "width_mm": round(w_m * 1000.0, 1)})
        carton = res.get("carton")
        slots_out = []
        if carton:
            for s in carton.get("slots") or []:
                sid = f"slot_{s['slot_id']}"
                sc = [float(v) for v in s["center_base"]]
                occ = bool(s.get("occupied"))
                if not occ and self._near_placed(sc, carton):     # V4.6.10: an egg this task put there
                    occ = True
                self.cam[sid] = {"rim": np.array(sc, float), "base": np.array([sc[0], sc[1], res["table_z_m"]], float),
                                 "in_stack": "slot_occ" if occ else "slot_free",
                                 "yaw_deg": float(carton.get("yaw_deg", 0.0)), "occupied": occ, "raw": s}
                slots_out.append({"id": sid, "slot_id": s["slot_id"], "center_xyz_m": [round(v, 4) for v in sc],
                                  "occupied": occ})
        if self.stage == "IDLE":
            self.stage = "OBSERVED"
        return self._res("observe_scene", True,
                         {"eggs": len(eggs_out), "carton_found": carton is not None,
                          "eggs_in_carton": len(self.eggs_in_carton),
                          "free_slots": [s["id"] for s in slots_out if not s["occupied"]]},
                         nxt=["plan_egg_place"],
                         scene={"eggs": eggs_out, "carton": carton, "slots": slots_out})

    def _near_placed(self, xy, carton=None):
        """V4.6.10: True when an egg placed earlier in this task (verified or unconfirmed) stands at xy"""
        pm = (carton or {}).get("pitch_mm") or [46.0, 47.0]
        lim = VERIFY_EGG_NEAR_FRAC * min(float(pm[0]), float(pm[1])) / 1000.0
        p = np.asarray(xy, float)[:2]
        return any(float(np.linalg.norm(p - np.asarray(q, float))) < lim for q in getattr(self, "placed_xy", []) or [])

    def _resolve_pair(self, source_egg="egg_1", target_slot="slot_1"):
        if not self.last_obs:
            self.observe_scene()
        if source_egg not in self.cam:
            eggs = [k for k in sorted(self.cam, key=lambda x: int(x.split("_")[-1]) if x.split("_")[-1].isdigit() else 99) if k.startswith("egg_")]
            if eggs:
                source_egg = eggs[0]
        if target_slot not in self.cam or self.cam[target_slot].get("occupied"):
            free = [k for k in sorted(self.cam, key=lambda x: int(x.split("_")[-1]) if x.split("_")[-1].isdigit() else 99)
                    if k.startswith("slot_") and not self.cam[k].get("occupied")]
            if free and (target_slot not in self.cam or target_slot == "slot_1"):
                target_slot = free[0]
        return source_egg, target_slot

    def _plan_grasp_candidates(self, egg, zt: float, q_seed):
        c_egg = np.asarray(egg["rim"], float).copy()      # measured 3D egg centre
        p_egg = c_egg.copy()
        # V4.5: SO-101 pad centre at the egg equator; lowest fingertip >= table + 5 mm (was: pad 2.5 mm below the
        # equator, fixed-jaw tip 8.5 mm, no tip check at all)
        p_egg[2] = self._safe_grasp_z_v45(zt, float(egg.get("width_m", 0.042)))
        half_w = 0.5 * float(egg.get("width_m", 0.042))
        yaw0 = float(egg.get("yaw_deg", 0.0))
        tip_drop = so101_tip_drop_m()
        cands = []
        self._last_grasp_reject = None
        why_n = {}                                         # V4.8.5: why each grasp direction was refused

        def rej(key):
            why_n[key] = why_n.get(key, 0) + 1
        # V4.8.1 AgxGripper: the 56 mm wide pads must hold only the egg's upper END (long axis = x_G, egg centre
        # EGG_OFFSET_MM along x_G, on the side away from the wrist camera) so the lower part sticks out below the
        # pads into the cell while the camera bracket points up -> long axis aligned
        dyaws = (0.0, 180.0, -12.0, 12.0, 168.0, -168.0) if self.agx else (0.0, 180.0, -30.0, 30.0, 90.0, -90.0)
        for dyaw in dyaws:
            gyaw = (yaw0 + dyaw + 180.0) % 360.0 - 180.0
            R_gr = self.SK72.grasp_R(math.radians(float(gyaw)))
            if self.agx:                      # pads on the egg's end; the egg sticks out AWAY from the camera side
                p_a = p_egg - self.AG.egg_side() * (self._egg_offset_mm() / 1000.0) * R_gr[:, 0]
            else:
                p_a = p_egg - (half_w + self.SK72.FIXED_PAD_GAP_M - self.G.WALL_HALF) * R_gr[:, 1]   # grasp origin
            p_g, R_g = self.prof.tcp_from_grasp(p_a, R_gr)
            tip_z = float(p_a[2]) - tip_drop                         # z_G points straight down
            if tip_z < float(zt) + TIP_PLAN_CLEAR_M - 1e-6:
                self._last_grasp_reject = f"指尖离桌 {(tip_z - zt) * 1000:.1f} mm < {TIP_PLAN_CLEAR_M * 1000:.0f} mm"
                rej("指尖离桌面太近")
                continue
            tm_pre = self._tool_model()
            if tm_pre is not None:
                T_g_tcp = np.eye(4)
                T_g_tcp[:3, :3], T_g_tcp[:3, 3] = R_g, p_g
                ok_tm, dz_tm, part_tm = tm_pre.clear_of_table(T_g_tcp @ np.linalg.inv(self.CK.T_L7_TCP), zt)
                if not ok_tm:
                    self._last_grasp_reject = f"相机/支架 ({part_tm}) 离桌面仅 {dz_tm:.1f} mm"
                    rej("相机 / 支架离桌面太近")
                    continue
            p_pre = p_g + np.array([0.0, 0.0, EGG_PRE_M])
            p_lift = p_g + np.array([0.0, 0.0, EGG_LIFT_M])
            qs, chk = self._fast_ik_chain([("pre", p_pre, R_g), ("grasp", p_g, R_g), ("lift", p_lift, R_g)], q_seed)
            if not qs or not chk:
                rej(f"{5 + 16 + IK_EXTRA_RANDOM_SEEDS} 种手臂起始姿态都没找到解（够不着 / 关节到限位）")
                continue
            q_pre, q_g, q_lift = qs
            line_dn = self._line_qs(q_pre, p_pre, p_g, R_g)
            line_up = self._line_qs(q_g, p_g, p_lift, R_g) if line_dn else None
            if not line_dn or not line_up or not self.CK.check_joint_path(
                    line_dn + line_up[1:], margin_deg=self.CK.PATH_MARGIN_DEG + PLAN_MARGIN_HEADROOM_DEG).get("ok"):
                self._last_grasp_reject = "下探 / 抬升直线上关节余量不足"
                rej("下探 / 抬升直线上关节余量不足")
                continue
            # V4.8.4: the joint move from the CURRENT posture to the pregrasp is checked too (the execution checks it;
            # 11-11: plan OK, then 3x "FENCE: tool 离墙 69 mm < 70 mm" on that move)
            if not self._check_path_fence([list(q_seed), q_pre, q_g, q_lift], zt):
                self._last_grasp_reject = "抓取路径越过安全区（指尖 z 或围栏）"
                rej("路径越过安全区（围栏 / 指尖高度）")
                continue
            egg_in_G = R_gr.T @ (c_egg - p_a)                        # V4.5: held-egg centre in the grasp frame
            # V4.8.4 BLUNT END: the pads should sit on the egg's blunt (wider) end, the pointed end goes down into the
            # cell; blunt_dir from the mask outline (None = not sure -> no preference)
            blunt = egg.get("blunt_dir")
            pads_dir = (np.asarray(p_a, float) - c_egg)[:2]
            on_blunt = (None if (blunt is None or not self.agx or float(np.linalg.norm(pads_dir)) < 0.004)
                        else bool(float(np.dot(pads_dir, np.asarray(blunt, float)[:2])) > 0.0))
            cands.append({
                "on_blunt": on_blunt,
                "R_grasp": R_gr, "p_grasp_origin": p_a, "egg_in_G": egg_in_G,
                "lowest_tip_z_mm": round((tip_z - float(zt)) * 1000.0, 1),
                "gyaw": gyaw, "off_axis": abs(dyaw if abs(dyaw) <= 90 else abs(dyaw) - 180),
                "ik_solver": chk.get("ik_solver", getattr(self, "_last_ik_solver", "fast_ik_45seeds")),
                "margin": float(chk.get("min_margin_deg", 0.0)),
                "grasp_pad_z_mm": round((float(p_egg[2]) - float(zt)) * 1000.0, 1),
                "fingertip_z_mm": round((float(p_egg[2]) - float(self.CK.TIP_BEYOND_GRASP_M) - float(zt)) * 1000.0, 1),
                "egg_centre_z_mm": round((float(c_egg[2]) - float(zt)) * 1000.0, 1),
                "p_pre": p_pre, "p_g": p_g, "p_lift": p_lift, "R_g": R_g,
                "q_pre": q_pre, "q_g": q_g, "q_lift": q_lift,
            })
            if float(chk.get("min_margin_deg", 0.0)) >= 8.0 and len(cands) >= 2:
                break
        cands.sort(key=lambda c: (-int(c["margin"] >= 6.0), int(c.get("on_blunt") is False), c["off_axis"], -c["margin"]))
        if not cands and why_n:                        # V4.8.5: say why, per reason
            self._last_grasp_reject = (f"试了 {sum(why_n.values())} 个夹取方向（垂直蛋长轴 ±12° 及反向）：" + "；".join(
                f"{k} {n} 个" for k, n in why_n.items()) + "。可以把鸡蛋转 90° 或挪近一点再试")
        return cands

    def _plan_slot_candidates(self, slot, zt: float, q_from, egg_in_G=None, half_len_m=0.0275):
        """Plan slot insertion with the held egg reoriented so its 55 mm long axis (`x_G`) is VERTICAL
        (perpendicular to the table, `pitch_deg` in -85..-65 / +85..+70 deg around the jaw closing axis `y_G`),
        compensating the SO-101 fixed-jaw offset (`EGG_HELD_CENTER_Y_M`) and enforcing full multi-link workspace
        fence safety (`_check_path_fence`) so `link3` NEVER crosses the `M1-M2` side wall."""
        p_slot = slot["rim"].copy()
        if math.hypot(float(p_slot[0]), float(p_slot[1])) < 0.285:
            return []
        p_slot[2] = max(float(p_slot[2]) + self._egg_release_above_m(), float(zt) + 0.042)
        # V4.5: aim the egg's LOWER TIP at the slot centre (same release height as V4.3 for a vertical egg)
        tip_target = p_slot - np.array([0.0, 0.0, float(half_len_m)])
        if egg_in_G is None:
            egg_in_G = (self.AG.egg_in_G_for_pick(offset_mm=self._egg_offset_mm()) if self.agx else
                        np.array([0.0, EGG_HELD_CENTER_Y_M, 0.0]))
        a1 = math.atan2(float(p_slot[1]), float(p_slot[0]))
        a1 = a1 + math.pi if a1 < 0 else a1 - math.pi
        # Prioritize elbow-up seeds in the same J1/J2 branch as q_from (`q_lift`) so J1 never flips 165 deg and link3 stays inward
        seeds = [
            [0.2, 0.55, -0.35, 1.25, -0.35, 0.30, 0.55],
            list(q_from),
            [a1, 0.35, 0.0, 1.15, 0.0, 0.25, 0.0],
        ]
        # V4.5: truly vertical first (-90 / +90), then progressively more tilt; the tilt is compensated anyway because
        # the lower tip (not the centre) is aimed at the slot
        pitch_order = EGG_PITCH_ORDER
        if self.agx:                          # V4.8.1: the part sticking out (+x_G) must point DOWN -> pitch < 0
            pitch_order = tuple(p for p in EGG_PITCH_ORDER if p < 0) if float(egg_in_G[0]) >= 0 else \
                tuple(p for p in EGG_PITCH_ORDER if p > 0)
        yaw_order = (150.0, 180.0, 135.0, 120.0) if float(p_slot[1]) >= 0.0 else (-150.0, 180.0, -135.0, -120.0)
        last = _EGG_LAST_PLACE.get(getattr(self.prof, "name", ""))      # V4.13.3: the insertion that worked last first
        if last is not None:
            if last[0] in pitch_order:
                pitch_order = (last[0],) + tuple(p for p in pitch_order if p != last[0])
            yaw_order = (float(last[1]),) + tuple(y for y in yaw_order if abs(y - float(last[1])) > 1e-6)
        # V4.6.8 FILL CARTON: eggs already standing next to this slot -> the jaws must not point at them
        occ_xy = self._occupied_xy(exclude=slot)
        if occ_xy:
            yaw_order = tuple(yaw_order) + tuple(float(a) for a in range(-165, 181, 15) if float(a) not in yaw_order)
        cands = []
        why = {}                                      # V4.6.13: pitch sign -> rejection counts

        def _rej(pitch, key, extra=None):
            d = why.setdefault("+" if pitch > 0 else "-", {"ik": 0, "joint": 0, "fence": 0, "tool": 0, "carton": 0,
                                                           "tool_min": None})
            d[key] += 1
            if key in ("tool", "carton") and extra is not None and (d["tool_min"] is None or extra[0] > d["tool_min"][0]):
                d["tool_min"] = extra
        yaw_orders = [yaw_order, tuple(float(a) for a in range(-165, 181, 15))]   # V4.6.13: 2nd pass every 15 deg
        for yaw_order in yaw_orders:
            self._slot_pass(cands, pitch_order, yaw_order, seeds, tip_target, egg_in_G, half_len_m, occ_xy, q_from, zt,
                            p_slot, _rej)
            if cands:
                break
        self._log_place_choice(slot, cands, why, pitch_order)
        cands.sort(key=lambda c: (-int(c["margin"] >= 5.0), c["vert_err_deg"], -c["margin"]))
        return cands

    def _log_place_choice(self, slot, cands, why, pitch_order):
        """V4.6.13: one line - which pitch was used and why the other one was refused"""
        cn = {"ik": "IK 无解 / 分支不对", "joint": "关节限位", "fence": "围栏", "tool": "相机 / 支架离桌面太近",
              "carton": "手指会碰到蛋托（离蛋托顶不够 5 mm）"}
        parts = []
        for sgn, d in sorted(why.items()):
            import NERO_V4613_Tool_Collision as TC
            items = []
            for k in ("ik", "joint", "fence", "tool", "carton"):
                if not d[k]:
                    continue
                t = f"{cn[k]} {d[k]}"
                if k in ("tool", "carton") and d.get("tool_min"):
                    t += (f"（最好的一次 {TC.PART_CN.get(d['tool_min'][1], d['tool_min'][1])} 离"
                          f"{'蛋托顶' if k == 'carton' else '桌面'} {d['tool_min'][0]:.0f} mm）")
                items.append(t)
            if items:
                parts.append(f"俯仰 {sgn}：" + "、".join(items))
        sid = next((k for k, v in self.cam.items() if v is slot), "slot")
        if cands:
            c0 = sorted(cands, key=lambda c: (-int(c["margin"] >= 5.0), c["vert_err_deg"], -c["margin"]))[0]
            if parts:
                self.io.emit(f"[INFO] [V4.6.13 PLACE] {sid}：用俯仰 {c0['pitch_deg']:+.0f}°、朝向 {c0['pyaw']:.0f}°；"
                             "其他被否决 —— " + "；".join(parts))
        else:
            self.io.emit(f"[WARN] [V4.6.13 PLACE] {sid}：两种插法都不行 —— " + ("；".join(parts) or "没有候选"))

    def _slot_pass(self, cands, pitch_order, yaw_order, seeds, tip_target, egg_in_G, half_len_m, occ_xy, q_from, zt,
                   p_slot, _rej):
        for pitch_deg in pitch_order:
            for pyaw in yaw_order:
                R_rel_g = self._slot_vertical_grasp_R(pyaw, pitch_deg)
                p_a_rel = egg_place_grasp_origin(tip_target, R_rel_g, egg_in_G, half_len_m)
                if occ_xy and not self.agx and not self._jaws_clear(p_a_rel, R_rel_g, egg_in_G, occ_xy):
                    continue
                p_rel, R_rel = self.prof.tcp_from_grasp(p_a_rel, R_rel_g)
                if occ_xy and self.agx and not self._agx_neighbours_clear(p_rel, R_rel, occ_xy, zt):
                    continue
                if self.agx:                      # V4.8.1: the fingers stay above the carton while the egg goes in
                    low = self._agx_finger_low(p_rel, R_rel)
                    top = self._carton_base_z(zt) + self.AG.CARTON_TOP_ABOVE_TABLE_M + self.AG.PAD_ABOVE_CARTON_M
                    if low < top:
                        _rej(pitch_deg, "carton", (round((low - top + self.AG.PAD_ABOVE_CARTON_M) * 1000.0, 1), "finger_a"))
                        continue
                tm_slot = self._tool_model()
                if tm_slot is not None:
                    T_rel_tcp = np.eye(4)
                    T_rel_tcp[:3, :3], T_rel_tcp[:3, 3] = R_rel, p_rel
                    ok_tm, dz_tm, part_tm = tm_slot.clear_of_table(T_rel_tcp @ np.linalg.inv(self.CK.T_L7_TCP), zt)
                    if not ok_tm:
                        _rej(pitch_deg, "tool", (dz_tm, part_tm))
                        continue
                p_above = p_rel + np.array([0.0, 0.0, 0.065])
                st_ = self.__dict__.setdefault("_egg_ik_stats", {"fast_s": 0.0, "fast": 0, "cu_s": 0.0, "cu": 0,
                                                                  "cu_skipped": 0})

                def _cu_seed(q_from=q_from, p_above=p_above, R_rel=R_rel, st_=st_):
                    # V4.13.3: cuRobo only after FastIK failed here, and only within EGG_CUROBO_BUDGET_S per plan
                    if st_["cu_s"] >= EGG_CUROBO_BUDGET_S:
                        st_["cu_skipped"] += 1
                        return []
                    t_c = time.time()
                    try:
                        import NERO_V487_CuRobo_IK as C487
                        q_c, why_c = C487.solve_pose(self._fast, q_from, p_above, R_rel)
                    except Exception as exc_c:
                        if self.CK.is_stop_exc(exc_c):
                            raise
                        q_c, why_c = None, "error"
                    if why_c != "curobo_unavailable":
                        st_["cu_s"] += time.time() - t_c
                        st_["cu"] += 1
                    return [("curobo", q_c)] if q_c is not None else []
                trial_seeds = [("fast_ik_45seeds", sd) for sd in seeds] + [("curobo_lazy", None)]
                while trial_seeds:
                    solver_tag, sd = trial_seeds.pop(0)
                    if solver_tag == "curobo_lazy":
                        trial_seeds = _cu_seed()
                        continue
                    if solver_tag == "curobo":
                        q_above = list(sd)
                    else:
                        t_f = time.time()
                        r1 = self._fast.ik([sd], p_above, R_rel, iters=30)
                        st_["fast_s"] += time.time() - t_f
                        st_["fast"] += 1
                        if not r1 or r1[0] is None:
                            _rej(pitch_deg, "ik")
                            continue
                        q_above = list(r1[0])
                    if q_above[1] < -0.20 or abs(q_above[0] - q_from[0]) > math.radians(85.0):
                        _rej(pitch_deg, "ik")
                        continue
                    r2 = self._fast.ik([q_above], p_rel, R_rel, iters=25)
                    if not r2 or r2[0] is None:
                        _rej(pitch_deg, "ik")
                        continue
                    q_rel = list(r2[0])
                    chk = self.CK.check_joint_path([q_from, q_above, q_rel], jump_deg=1e9)
                    if not chk.get("ok"):
                        _rej(pitch_deg, "joint")
                        if solver_tag != "curobo" and ("curobo_lazy", None) in trial_seeds:
                            trial_seeds = [("curobo_lazy", None)]      # V4.13.3: cuRobo may find another branch
                            continue
                        break  # Same-branch wrist limit reached at this (pitch, yaw); move to next yaw/pitch immediately
                    line_ins = self._line_qs(q_above, p_above, p_rel, R_rel)   # V4.5: the executed straight line
                    chk_line = (self.CK.check_joint_path(line_ins, margin_deg=self.CK.PATH_MARGIN_DEG + PLAN_MARGIN_HEADROOM_DEG)
                                if line_ins else {"ok": False})
                    if not chk_line.get("ok"):
                        _rej(pitch_deg, "joint")
                        if solver_tag != "curobo" and ("curobo_lazy", None) in trial_seeds:
                            trial_seeds = [("curobo_lazy", None)]
                            continue
                        break
                    q_rel = list(line_ins[-1])
                    chk = dict(chk, min_margin_deg=min(float(chk.get("min_margin_deg", 99.0)),
                                                       float(chk_line.get("min_margin_deg", 99.0))))
                    if not self._check_path_fence([q_from, q_above] + [list(q) for q in line_ins], zt):
                        fw = getattr(self, "_fence_why", None) or ("fence", None)
                        _rej(pitch_deg, fw[0], fw[1])
                        continue
                    egg_long_axis = R_rel_g[:, 0]
                    vert_err = math.degrees(math.acos(min(1.0, abs(float(egg_long_axis[2])))))
                    cands.append({
                        "ik_solver": solver_tag,
                        "pyaw": float(pyaw),
                        "pitch_deg": float(pitch_deg),
                        "vert_err_deg": round(vert_err, 1),
                        "egg_long_axis_world": [round(float(v), 3) for v in egg_long_axis],
                        "margin": float(chk.get("min_margin_deg", 0.0)),
                        "p_slot_target": p_slot.copy(),
                        "tip_target": tip_target.copy(),
                        "p_above": p_above, "p_rel": p_rel, "R_rel": R_rel, "R_rel_grasp": R_rel_g,
                        "q_above": q_above, "q_rel": q_rel,
                    })
                    break
                if cands:
                    break
            if cands:
                break

    def _agx_neighbours_clear(self, p_tcp, R_tcp, occ_xy, zt, egg_r_m=0.022, clear_m=0.004):
        """V4.8.1: fingers / housing / bracket / camera vs the eggs already standing in the carton (each a vertical
        column of radius egg_r up to table + 65 mm)"""
        tm = getattr(self, "_agx_full", None)
        if tm is None:
            tm = self._agx_full = self.AG.AgxToolModel(opening_mm=44.0)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_tcp, p_tcp
        Tl7 = T @ np.linalg.inv(self.CK.T_L7_TCP)
        boxes = [(Tl7[:3, :3] @ c + Tl7[:3, 3], Tl7[:3, :3] @ R, h) for _n, c, R, h in tm.boxes]
        for q in occ_xy:
            for z in np.linspace(float(zt) + 0.030, float(zt) + 0.065, 6):
                pt = np.array([float(q[0]), float(q[1]), float(z)])
                for c, R, h in boxes:
                    d = np.maximum(np.abs(R.T @ (pt - c)) - h, 0.0)
                    if float(np.linalg.norm(d)) < egg_r_m + clear_m:
                        return False
        return True

    def _agx_finger_low(self, p_tcp, R_tcp):
        """V4.8.1: lowest finger point (m, base z) for a TCP pose, egg-holding opening"""
        tm = getattr(self, "_agx_fingers", None)
        if tm is None:
            tm = self._agx_fingers = self.AG.AgxToolModel(opening_mm=44.0, T_flange_cam=np.eye(4))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_tcp, p_tcp
        z, _n = tm.lowest_of(T @ np.linalg.inv(self.CK.T_L7_TCP), ("finger_a", "finger_b"))
        return z

    # ------------------------------------------------------------------ V4.6.8 helpers
    def _pitch_m(self):
        return self._carton_pitch_m() if self.last_obs else 0.047

    def _occupied_xy(self, exclude=None):
        """xy of eggs standing in the carton: occupied slots + eggs found inside the carton"""
        out = []
        for k, e in self.cam.items():
            if k.startswith("slot_") and e.get("occupied") and e is not exclude:
                out.append(np.asarray(e["rim"][:2], float))
        for e in getattr(self, "eggs_in_carton", []) or []:
            p = np.asarray(e[:2], float)
            if not any(float(np.linalg.norm(p - q)) < 0.02 for q in out):
                out.append(p)
        if exclude is not None:
            ex = np.asarray(exclude["rim"][:2], float)
            out = [q for q in out if float(np.linalg.norm(q - ex)) > 0.01]
        return out

    def _jaws_clear(self, p_a_rel, R_rel_g, egg_in_G, occ_xy):
        """V4.6.8: both jaw tips (held egg centre +- closing axis x JAW_REACH_M) keep egg radius + JAW_CLEAR_M from
        every egg already standing in the carton (horizontal distance)"""
        c = np.asarray(p_a_rel, float) + np.asarray(R_rel_g, float) @ np.asarray(egg_in_G, float)
        y = np.asarray(R_rel_g, float)[:, 1]
        y_h = y[:2] / max(1e-9, float(np.linalg.norm(y[:2])))
        for sgn in (1.0, -1.0):
            jp = c[:2] + sgn * JAW_REACH_M * y_h
            for q in occ_xy:
                if float(np.linalg.norm(jp - q)) < 0.021 + JAW_CLEAR_M:
                    return False
        return True

    def free_slots(self):
        return [k for k in sorted(self.cam, key=lambda x: int(x.split("_")[-1]) if x.split("_")[-1].isdigit() else 99)
                if k.startswith("slot_") and not self.cam[k].get("occupied")]

    def source_eggs(self):
        return [k for k in sorted(self.cam, key=lambda x: int(x.split("_")[-1]) if x.split("_")[-1].isdigit() else 99)
                if k.startswith("egg_")]

    def replan_place(self, target_slot):
        """V4.6.8 TRY HARDER: re-plan only the place (the egg is already held) for target_slot from the current joints"""
        if not self.plan or target_slot not in self.cam:
            return False
        zt = float(self.plan.get("table_z_m", 0.0))
        egg_in_G = np.asarray(self.plan.get("egg_in_G_m") or [0.0, EGG_HELD_CENTER_Y_M, 0.0], float)
        s_c = self._plan_slot_candidates(self.cam[target_slot], zt, self.io.current_q(), egg_in_G=egg_in_G,
                                         half_len_m=float(self.plan.get("egg_half_len_m", 0.0275)))
        if not s_c:
            return False
        sc = s_c[0]
        q_now = list(self.io.current_q())                    # V4.8.4: the carry from here is checked with the egg
        T_now = self._fast.fk(np.asarray(q_now, float))
        tr, t_note = self._plan_transit({"q_lift": q_now, "p_lift": T_now[:3, 3].copy()}, sc, egg_in_G,
                                        float(self.plan.get("egg_half_len_m", 0.0275)), zt)
        if tr is None:
            self.io.emit(f"[WARN] [V4.8.4 EGG PLAN] 重新规划 {target_slot}：搬运时鸡蛋会碰蛋托（{t_note}）")
            return False
        self.plan.update(_transit=tr, transit_note=t_note)
        self.plan.update(target_slot=target_slot, slot_tip_target=[round(float(v), 4) for v in sc["tip_target"]],
                         place_yaw_deg=round(sc["pyaw"], 1), place_pitch_deg=round(sc["pitch_deg"], 1),
                         egg_long_axis_vertical_err_deg=sc["vert_err_deg"])
        self.plan["_wps"].update(orient=(sc["p_above"], sc["R_rel"]), above_target=(sc["p_above"], sc["R_rel"]),
                                 release=(sc["p_rel"], sc["R_rel"]))
        self.plan["_q"].update(rotate=sc["q_above"], orient=sc["q_above"], above_target=sc["q_above"],
                               release=sc["q_rel"])
        if self.held:
            self.stage = "HOLDING"
        self.io.emit(f"[INFO] [V4.6.8 TRY HARDER] 重新规划放蛋 → {target_slot}（偏航 {sc['pyaw']:+.0f}°，俯仰 {sc['pitch_deg']:+.0f}°）")
        return True

    def refresh_slots(self, tag="V4.6.8 refresh carton"):
        """V4.6.8: new carton / slot coordinates while an egg is held (eggs in the view are ignored)"""
        res = self.io.perceive_eggs(tag)
        carton = res.get("carton")
        if not carton:
            return False
        for s_ in carton.get("slots") or []:
            sid = f"slot_{s_['slot_id']}"
            sc = [float(v) for v in s_["center_base"]]
            if sid in self.cam:
                self.cam[sid].update(rim=np.array(sc, float), occupied=bool(s_.get("occupied")), raw=s_)
        return True

    def plan_egg_place(self, source_egg="egg_1", target_slot="slot_1", **_):
        source_egg, target_slot = self._resolve_pair(source_egg, target_slot)
        if source_egg not in self.cam:
            return self._res("plan_egg_place", False, reason="EGG_NOT_FOUND", nxt=["observe_scene"])
        if target_slot not in self.cam:
            return self._res("plan_egg_place", False, reason="CARTON_SLOT_NOT_FOUND", nxt=["observe_scene"])
        egg = self.cam[source_egg]
        zt, zt_src, zt_err = conservative_table_z(self.last_obs, getattr(self, "try_harder", False))
        if zt_src.startswith("WARN"):
            self.io.emit(f"[WARN] [V4.6.12 EGG PLAN] {zt_src[5:]}：夹取高度按较高的桌面算，不会撞桌；"
                         "请尽快在 Camera调试 页做「快速复核」")
        if zt_err:
            self.io.emit(f"[FAIL] [V4.5 EGG PLAN] {zt_err}")
            return self._res("plan_egg_place", False, {"detail": zt_err}, reason="TABLE_HEIGHT_DISAGREE",
                             nxt=["observe_scene"])
        q_seed = self.io.current_q()
        half_len = 0.5 * float(egg.get("length_m", 0.055))
        # V4.8.4 GRIP NEARER THE MIDDLE: the smallest end offset the target cell allows, the V4.8.1 24 mm as fallback
        offsets = [None]
        if self.agx and target_slot in self.cam:
            cb = self._carton_base_z(zt)                               # V4.8.5: measured table under the carton
            pz = max(float(self.cam[target_slot]["rim"][2]) + self._egg_release_above_m(), float(zt) + 0.042)
            need = self.AG.egg_offset_needed_mm(pz, cb)
            offsets = [need] + ([self.AG.EGG_OFFSET_MM] if need < self.AG.EGG_OFFSET_MM - 0.5 else [])
        best, transit_why = None, None
        self._egg_plan_t0 = time.time()                                # V4.13.3 EGG PLAN SPEED
        self._egg_ik_stats = {"fast_s": 0.0, "fast": 0, "cu_s": 0.0, "cu": 0, "cu_skipped": 0}
        self._egg_plan_timed_out = False
        for i_off, off in enumerate(offsets):
            if time.time() - self._egg_plan_t0 > EGG_PLAN_BUDGET_S:
                self._egg_plan_timed_out = True
                break
            self._egg_offset_cur = off
            best, transit_why, g_cands = self._plan_egg_pair(egg, zt, q_seed, half_len, source_egg, target_slot,
                                                             zt_src)
            if best is not None or not g_cands or i_off == len(offsets) - 1:
                break
            self.io.emit(f"[INFO] [V4.8.4 EGG PLAN] 夹蛋位置离蛋心 {off:.0f} mm 时放不进去 → 改回 {self.AG.EGG_OFFSET_MM:.0f} mm 再试")
        st_ = self._egg_ik_stats
        dt_plan = time.time() - self._egg_plan_t0
        self.io.emit(f"[INFO] [V4.13.3 EGG PLAN] 规划用时 {dt_plan:.1f} s · FastIK {st_['fast']} 次 {st_['fast_s']:.1f} s · "
                     f"cuRobo {st_['cu']} 次 {st_['cu_s']:.1f} s"
                     + (f"（预算 {EGG_CUROBO_BUDGET_S:.0f} s 用完后跳过 {st_['cu_skipped']} 次）" if st_["cu_skipped"] else ""))
        if not g_cands:
            return self._res("plan_egg_place", False, {"detail": getattr(self, "_last_grasp_reject", None)},
                             reason="GRASP_IK_NO_SOLUTION", nxt=["observe_scene"])
        if best is None:
            hint = self._carton_hint()
            self.io.emit(f"[FAIL] [V4.13.3 EGG PLAN] 没有可放的槽"
                         + (f"（{EGG_PLAN_BUDGET_S:.0f} s 内没搜完）" if self._egg_plan_timed_out else "") + f"。{hint}")
            v = {"detail": transit_why, "carton": hint, "plan_s": round(dt_plan, 1)}
            return self._res("plan_egg_place", False, v,
                             reason="PLAN_TIME_BUDGET" if self._egg_plan_timed_out else "IK_NO_SOLUTION",
                             nxt=["observe_scene"])
        _EGG_LAST_PLACE[getattr(self.prof, "name", "")] = (float(best["place_pitch_deg"]), float(best["place_yaw_deg"]))
        self.plan = best
        self.stage = "PLANNED"
        if self.agx:
            gc0 = best
            self.io.emit(f"[INFO] [V4.8.4 EGG PLAN] 夹在离蛋心 {self._egg_offset_mm():.0f} mm 处（"
                         + {True: "蛋的大头", False: "蛋的尖头（大头那边够不着）", None: "大小头没认出来"}[gc0.get("on_blunt")]
                         + f"）；搬运：{best.get('transit_note')}")
        return self._res("plan_egg_place", True,
                         {"source_egg": source_egg, "target_slot": best["target_slot"],
                          "grasp_yaw_deg": best["grasp_yaw_deg"],
                          "grasp_pad_z_mm": best["grasp_pad_z_mm"],
                          "fingertip_z_mm": best["fingertip_z_mm"],
                          "lowest_tip_z_mm": best["lowest_tip_z_mm"],
                          "table": best["table_z_source"],
                          "egg_in_G_mm": [round(v * 1000.0, 1) for v in best["egg_in_G_m"]],
                          "egg_offset_mm": round(self._egg_offset_mm(), 1) if self.agx else None,
                          "on_blunt_end": best.get("on_blunt"),
                          "transit": best.get("transit_note"),
                          "place_yaw_deg": best["place_yaw_deg"],
                          "place_pitch_deg": best["place_pitch_deg"],
                          "egg_long_axis_vertical_err_deg": best["egg_long_axis_vertical_err_deg"],
                          "min_joint_margin_deg": best["min_joint_margin_deg"],
                          "ik_solver": best.get("ik_solver", "fast_ik_45seeds")},
                         nxt=["pick_egg"])

    def _plan_egg_pair(self, egg, zt, q_seed, half_len, source_egg, target_slot, zt_src=""):
        """grasp candidates + the first reachable free cell (+ V4.8.4 transit with the held egg checked)
        -> (best plan or None, why the transit failed or None, grasp candidates)"""
        g_cands = self._plan_grasp_candidates(egg, zt, q_seed)
        if not g_cands:
            return None, None, g_cands

        free_slots = [
            k for k in sorted(self.cam, key=lambda x: int(x.split("_")[-1]) if x.split("_")[-1].isdigit() else 99)
            if k.startswith("slot_") and not self.cam[k].get("occupied") and k != target_slot
        ]
        slot_try_order = [target_slot] + free_slots

        best = None
        transit_why = None
        gc = g_cands[0]
        for cand_slot_id in slot_try_order:
            if time.time() - getattr(self, "_egg_plan_t0", time.time()) > EGG_PLAN_BUDGET_S:   # V4.13.3
                self._egg_plan_timed_out = True
                break
            slot_obj = self.cam[cand_slot_id]
            s_cands = self._plan_slot_candidates(slot_obj, zt, gc["q_lift"], egg_in_G=gc["egg_in_G"], half_len_m=half_len)
            if not s_cands:
                continue
            sc = s_cands[0]
            transit, t_note = self._plan_transit(gc, sc, gc["egg_in_G"], half_len, zt)    # V4.8.4 HELD EGG SWEEP
            if transit is None:
                transit_why = f"{cand_slot_id}：搬运时鸡蛋会碰蛋托（{t_note}）"
                self.io.emit(f"[INFO] [V4.8.4 EGG PLAN] {transit_why}")
                continue
            margin = min(gc["margin"], sc["margin"])
            best = {
                "ik_solver": "curobo" if (gc.get("ik_solver") == "curobo" or sc.get("ik_solver") == "curobo") else "fast_ik_45seeds",
                "on_blunt": gc.get("on_blunt"), "egg_offset_mm": self._egg_offset_mm(),
                "_transit": transit, "transit_note": t_note,
                "source_egg": source_egg, "target_slot": cand_slot_id,
                "requested_slot": target_slot,
                "grasp_yaw_deg": round(gc["gyaw"], 1),
                "grasp_pad_z_mm": gc["grasp_pad_z_mm"],
                "fingertip_z_mm": gc["fingertip_z_mm"],
                "lowest_tip_z_mm": gc["lowest_tip_z_mm"],
                "table_z_m": round(zt, 4), "table_z_source": zt_src,
                "egg_in_G_m": [round(float(v), 5) for v in gc["egg_in_G"]],
                "egg_half_len_m": round(half_len, 4),
                "R_grasp": gc["R_grasp"],
                "slot_tip_target": [round(float(v), 4) for v in sc["tip_target"]],
                "place_yaw_deg": round(sc["pyaw"], 1),
                "place_pitch_deg": round(sc["pitch_deg"], 1),
                "egg_long_axis_vertical_err_deg": sc["vert_err_deg"],
                "egg_long_axis_world": sc["egg_long_axis_world"],
                "min_joint_margin_deg": round(margin, 1),
                "_wps": {
                    "pregrasp": (gc["p_pre"], gc["R_g"]),
                    "grasp": (gc["p_g"], gc["R_g"]),
                    "lift": (gc["p_lift"], gc["R_g"]),
                    "orient": (sc["p_above"], sc["R_rel"]),
                    "above_target": (sc["p_above"], sc["R_rel"]),
                    "release": (sc["p_rel"], sc["R_rel"]),
                },
                "_q": {
                    "pregrasp": gc["q_pre"],
                    "grasp": gc["q_g"],
                    "lift": gc["q_lift"],
                    "rotate": sc["q_above"],
                    "orient": sc["q_above"],
                    "above_target": sc["q_above"],
                    "release": sc["q_rel"],
                },
            }
            if cand_slot_id != target_slot:
                self.io.emit(f"[INFO] [V4.3 EGG PLAN] 原目标 {target_slot} 靠近底座内侧不可达 → 自动改选可达空槽 {cand_slot_id}")
            break
        return best, transit_why, g_cands

    def _carton_hint(self):
        """V4.13.3: where the carton is (for the user to move it) - distance from the base and the slots' spread"""
        sl = [v for k, v in self.cam.items() if k.startswith("slot_") and v.get("rim") is not None]
        if not sl:
            return ""
        xy = np.array([np.asarray(v["rim"], float)[:2] for v in sl])
        c = xy.mean(axis=0)
        r = np.hypot(xy[:, 0], xy[:, 1])
        return (f"蛋托中心 ({c[0]:+.3f}, {c[1]:+.3f}) m，离基座 {float(np.hypot(*c)):.2f} m（各槽 {r.min():.2f}–{r.max():.2f} m）"
                f"；离基座 0.285 m 以内的槽不放。把蛋托摆回之前成功过的位置 / 朝向再试")

    def _align_rotate(self, name, wp_pre, q_pre):
        r = self.io.move_joints(f"V4.3 egg pregrasp {name}", q_pre)
        if not r.get("ok"):
            raise self.CK.CupSkills._Abort("MOTION_FAILED", r)
        return r

    def _wrist_recheck_egg_grasp(self, source_egg, W, Q):
        ws = self.io.wrist_snapshot() if hasattr(self.io, "wrist_snapshot") else None
        if not ws or ws.get("rgb") is None or not ws.get("K") or ws.get("calib_eih") is None:
            return None
        import NERO_V386_Real_Wrist_Camera as RWC
        egg = self.cam.get(source_egg) or {}
        exp_xyz = np.asarray(egg.get("rim") if egg.get("rim") is not None else W["grasp"][0], float)
        T_tcp = self._fast.fk(np.asarray(self.io.current_q(), float))
        T_flange = T_tcp @ np.linalg.inv(self.CK.T_L7_TCP)
        chk = RWC.wrist_check_egg_or_slot(
            ws["rgb"], ws["K"], T_flange, ws["calib_eih"], exp_xyz, kind="egg",
            undistort_intr=ws.get("intr"))
        if not chk.get("ok"):
            self.io.emit(f"[INFO] [V4.3 WRIST EGG] 抓蛋前腕部复查未锁定椭圆（{chk.get('reason')}）→ 沿用主相机位姿")
            return chk
        shift = np.asarray(chk["delta_xy_m"], float)
        shift_mm = float(chk["shift_norm_mm"])
        if not chk.get("trusted") or shift_mm > 6.0:
            self.io.emit(f"[INFO] [V4.3 WRIST EGG] 抓蛋前腕部相机灰度复查 {source_egg} 偏差 {shift_mm:.1f} mm (> 6.0 mm 安全微调限值，受局部高光/阴影影响) → 保持主相机 D435i YOLOE 精确定位")
            return chk
        self.io.emit(f"[INFO] [V4.3 WRIST EGG] 抓蛋前腕部相机微调 {source_egg}：偏移 ({shift[0]*1000:+.1f}, {shift[1]*1000:+.1f}) mm ({shift_mm:.1f} mm)")
        if 1.5 <= shift_mm <= 6.0:
            d = np.array([shift[0], shift[1], 0.0])
            zt_w = float((self.plan or {}).get("table_z_m", 0.0))
            p_pre_new, R_pre_new = W["pregrasp"][0] + d, W["pregrasp"][1]
            p_g_new, R_g_new = W["grasp"][0] + d, W["grasp"][1]
            q_adj = self._ik_reachable(p_pre_new, R_pre_new, zt_w)
            line_dn_adj = self._line_qs(q_adj, p_pre_new, p_g_new, R_g_new) if q_adj is not None else None
            if q_adj is None or not line_dn_adj or not self._check_path_fence([self.io.current_q()] + line_dn_adj, zt_w):
                self.io.emit(f"[WARN] [V4.8.8 WRIST GUARD] 抓蛋前腕部微调 ({shift[0]*1000:+.1f}, {shift[1]*1000:+.1f}) mm "
                             "会触碰安全围栏或关节限位 → 取消微调，保持原主相机安全位姿")
                chk["guard_rejected"] = True
                return chk
            for k in ("pregrasp", "grasp", "lift"):
                p, R = W[k]
                W[k] = (p + d, R)
            self.io.move_line(f"V4.3 wrist adjust {source_egg}", W["pregrasp"][0],
                              self.CK.R_to_quat_xyzw(W["pregrasp"][1]), 0.03)
        return chk

    def _wrist_recheck_slot_place(self, target_slot, W):
        if self.plan and abs(float(self.plan.get("place_pitch_deg", 0.0))) >= 45.0:
            # When wrist is pitched 65-90 deg to hold the egg vertically, the wrist camera points sideways rather than
            # straight down at the slot; keep the fixed D435i's 3D slot position + SO-101 jaw-center offset.
            return None
        ws = self.io.wrist_snapshot() if hasattr(self.io, "wrist_snapshot") else None
        if not ws or ws.get("rgb") is None or not ws.get("K") or ws.get("calib_eih") is None:
            return None
        import NERO_V386_Real_Wrist_Camera as RWC
        slot = self.cam.get(target_slot) or {}
        exp_xyz = np.asarray(slot.get("rim") if slot.get("rim") is not None else W["release"][0], float)
        T_tcp = self._fast.fk(np.asarray(self.io.current_q(), float))
        T_flange = T_tcp @ np.linalg.inv(self.CK.T_L7_TCP)
        chk = RWC.wrist_check_egg_or_slot(
            ws["rgb"], ws["K"], T_flange, ws["calib_eih"], exp_xyz, kind="slot",
            undistort_intr=ws.get("intr"))
        if not chk.get("ok"):
            return chk
        shift = np.asarray(chk["delta_xy_m"], float)
        shift_mm = float(chk["shift_norm_mm"])
        if not chk.get("trusted") or shift_mm > 25.0:
            return chk
        self.io.emit(f"[INFO] [V4.3 WRIST SLOT] 放蛋前腕部相机复查 {target_slot}：孔位偏移 ({shift[0]*1000:+.1f}, {shift[1]*1000:+.1f}) mm ({shift_mm:.1f} mm)")
        if 1.5 <= shift_mm <= 25.0:
            d = np.array([shift[0], shift[1], 0.0])
            zt_w = float((self.plan or {}).get("table_z_m", 0.0))
            p_ab_new, R_ab_new = W["above_target"][0] + d, W["above_target"][1]
            p_rel_new, R_rel_new = W["release"][0] + d, W["release"][1]
            q_adj = self._ik_reachable(p_ab_new, R_ab_new, zt_w)
            line_ins_adj = self._line_qs(q_adj, p_ab_new, p_rel_new, R_rel_new) if q_adj is not None else None
            if q_adj is None or not line_ins_adj or not self._check_path_fence([self.io.current_q()] + line_ins_adj, zt_w):
                self.io.emit(f"[WARN] [V4.8.8 WRIST GUARD] 放蛋前腕部微调 ({shift[0]*1000:+.1f}, {shift[1]*1000:+.1f}) mm "
                             "会触碰安全围栏或关节限位 → 取消微调，保持原主相机安全位姿")
                chk["guard_rejected"] = True
                return chk
            for k in ("above_target", "release"):
                p, R = W[k]
                W[k] = (p + d, R)
            self.io.move_line(f"V4.3 wrist adjust {target_slot}", W["above_target"][0],
                              self.CK.R_to_quat_xyzw(W["above_target"][1]), 0.03)
        return chk

    # ------------------------------------------------------------------ V4.6 camera agreement helpers
    def _egg_cfg(self):
        """V4.6.1: config/egg_carton.json (read only).  V4.8.1/V4.8.8 AgxGripper & Softfin: a clamped egg reads its
        width (~42 mm on stock pads, >=30 mm on end-offset grasp; 8..46 mm on compliant Softfin fins)."""
        import NERO_V349_Real_Wrist_Camera as W49
        c = W49.egg_task_config()
        if getattr(self, "agx", False):
            base_gap = float(c.get("held_gap_mm_agx", 42.0))
            lo_gap, hi_gap = self.AG.egg_held_gap_mm()
            margin = round(max(8.0, base_gap - float(lo_gap)), 1)
            c = dict(c, held_gap_mm=base_gap, offcentre_margin_mm=margin,
                     min_held_gap_mm=float(lo_gap), max_held_gap_mm=float(hi_gap),
                     gripper_variant=self.AG.variant())
        return c

    def _wrist_frame(self):
        ws_fn = getattr(self.io, "wrist_snapshot", None)
        ws = ws_fn() if ws_fn is not None else None
        if not ws or ws.get("rgb") is None or not ws.get("K") or ws.get("calib_eih") is None:
            return None
        return ws

    def _T_flange_now(self):
        T_tcp = self._fast.fk(np.asarray(self.io.current_q(), float))
        return T_tcp @ np.linalg.inv(self.CK.T_L7_TCP)

    def _ik_reachable(self, p, R, zt):
        q_now = self.io.current_q()
        for sd in (q_now, (self.plan or {}).get("_q", {}).get("pregrasp"), (self.plan or {}).get("_q", {}).get("lift")):
            if sd is None:
                continue
            r_ik = self._fast.ik([list(sd)], p, R, iters=40)
            if r_ik and r_ik[0] is not None:
                cand = list(r_ik[0])
                if self.CK.check_joint_path([q_now, cand], jump_deg=1e9).get("ok") and self._check_path_fence([q_now, cand], zt):
                    return cand
        return None

    def _carton_pitch_m(self):
        c = (self.last_obs or {}).get("carton") or {}
        pm = c.get("pitch_mm")
        try:
            if pm and len(pm) >= 2:
                return float(sum(pm[:2])) / 2000.0
        except Exception:
            pass
        return 0.047

    def _wrist_look_slot_prepick(self, target_slot):
        """V4.6 PRE-PICK WRIST SLOT LOOK: gripper still EMPTY and pointing down (the held egg can no longer hide the
        slot or be mistaken for it, the V4.5 flaw). Up to 6 look poses above the slot; the cavity detector needs two
        reads that agree within 4 mm; then the slot moves by the measured shift (<= 30 mm) and the whole place is
        re-planned before the egg is picked.  -> dict or None"""
        ws = self._wrist_frame()
        if ws is None:
            self.io.emit("[INFO] [V4.6 WRIST SLOT] 腕部相机未就绪（未连接或未做手眼标定）→ 槽位沿用主相机")
            return None
        slot = self.cam.get(target_slot) or {}
        if slot.get("rim") is None or self.plan is None or self.plan.get("R_grasp") is None:
            return None
        import NERO_V386_Real_Wrist_Camera as RWC
        rim = np.asarray(slot["rim"], float)
        zt = float(self.plan.get("table_z_m", 0.0))
        R_gr = np.asarray(self.plan["R_grasp"], float)
        pitch = self._carton_pitch_m()
        reads, tried, notes = [], 0, []
        for dx, dy, h in SLOT_LOOK_POSES:
            p_a = np.array([rim[0] + dx, rim[1] + dy, rim[2] + h])
            p_look, R_look = self.prof.tcp_from_grasp(p_a, R_gr)
            q_look = self._ik_reachable(p_look, R_look, zt)
            if q_look is None:
                notes.append(f"({dx * 1000:+.0f},{dy * 1000:+.0f},{h * 1000:.0f}) 不可达")
                continue
            r = self.io.move_joints(f"V4.6 wrist look {target_slot}", q_look)
            if not r.get("ok"):
                notes.append(f"移动失败 {r.get('error')}")
                continue
            tried += 1
            self.io.sleep(0.3)
            fr = self._wrist_frame()
            if fr is None:
                break
            try:
                chk = RWC.wrist_find_slot_cavity(fr["rgb"], fr["K"], self._T_flange_now(), fr["calib_eih"], rim,
                                                 slot_pitch_m=pitch, undistort_intr=fr.get("intr"),
                                                 max_shift_m=SLOT_WRIST_MAX_MM / 1000.0)
            except Exception as exc:
                notes.append(f"识别出错 {exc}")
                continue
            if not chk.get("ok") or not chk.get("trusted"):
                notes.append(chk.get("reason") or "不可信")
                continue
            reads.append(np.asarray(chk["measured_xyz"][:2], float))
            self.io.emit(f"[INFO] [V4.6 WRIST SLOT] 第 {len(reads)} 次读数：{target_slot} 偏 ({chk['delta_mm'][0]:+.1f}, "
                         f"{chk['delta_mm'][1]:+.1f}) mm · 半径 {chk.get('radius_mm')} mm · 相邻槽 {chk.get('n_neighbours')} 个")
            if len(reads) >= 2 and float(np.linalg.norm(reads[-1] - reads[-2])) * 1000.0 <= EGG_WRIST_AGREE_MM:
                break
        out = {"tried": tried, "reads": len(reads), "notes": notes[-4:]}
        if len(reads) < 2 or float(np.linalg.norm(reads[-1] - reads[-2])) * 1000.0 > EGG_WRIST_AGREE_MM:
            self.io.emit(f"[WARN] [V4.6 WRIST SLOT] 腕部相机没有得到两次一致的槽位读数（{len(reads)} 次可信 / 看了 {tried} 个位置；"
                         f"{'；'.join(notes[-3:]) or '-'}）→ 槽位沿用主相机")
            out["accepted"] = False
            return out
        meas = 0.5 * (reads[-1] + reads[-2])
        shift = meas - rim[:2]
        out.update(accepted=True, shift_mm=[round(float(shift[0]) * 1000.0, 1), round(float(shift[1]) * 1000.0, 1)])
        self.cam[target_slot]["rim"] = np.array([meas[0], meas[1], rim[2]])
        self.cam[target_slot]["source"] = "wrist"
        self._slot_wrist_shift = shift
        self.io.emit(f"[OK] [V4.6 CAMERA AGREEMENT] 槽位 {target_slot}：主相机 vs 腕部相机 = ({shift[0] * 1000:+.1f}, "
                     f"{shift[1] * 1000:+.1f}) mm → 采用腕部相机位置")
        return out

    def _egg_wrist_align(self, source_egg):
        """V4.6.1 (user decision): the wrist camera's egg reading is LOGGED ONLY - no shift, no second look, no stop.
        The pick uses the fixed D435i position (the V4.5.1 behaviour that picked the egg). Reason: on the white
        calibration sheet the wrist 'white blob' egg detector jumped (18 mm, then 30 mm in the opposite direction)."""
        ws = self._wrist_frame()
        if ws is None:
            return True, {"wrist": "not_ready", "action": "log_only"}
        import NERO_V386_Real_Wrist_Camera as RWC
        egg = self.cam.get(source_egg) or {}
        try:
            chk = RWC.wrist_check_egg_or_slot(ws["rgb"], ws["K"], self._T_flange_now(), ws["calib_eih"],
                                              np.asarray(egg.get("rim"), float), kind="egg", undistort_intr=ws.get("intr"))
        except Exception as exc:
            chk = {"ok": False, "reason": f"识别出错 {exc}"}
        if not chk.get("ok"):
            self.io.emit(f"[INFO] [V4.6.1 WRIST EGG] 腕部相机：{chk.get('reason')}（只记录，按主相机位置夹）")
            return True, {"wrist": "unusable" if chk.get("unusable") else "no_lock", "detail": chk.get("reason"),
                          "action": "log_only"}
        d = np.asarray(chk["delta_xy_m"], float)
        self.io.emit(f"[INFO] [V4.6.1 CAMERA AGREEMENT] 鸡蛋 {source_egg}：主相机 vs 腕部相机 = ({d[0] * 1000:+.1f}, "
                     f"{d[1] * 1000:+.1f}) mm（{float(chk['shift_norm_mm']):.1f} mm，只记录，按主相机位置夹）")
        return True, {"wrist_vs_main_mm": [round(d[0] * 1000.0, 1), round(d[1] * 1000.0, 1)],
                      "norm_mm": round(float(chk["shift_norm_mm"]), 1), "action": "log_only"}

    def _descend_and_clamp(self, source_egg):
        W = self.plan["_wps"]
        p_mid = np.asarray(W["grasp"][0], float) + np.array([0.0, 0.0, EGG_SLOW_LAST_M])
        r = self.io.move_line(f"V4.5 descend {source_egg} (to +{EGG_SLOW_LAST_M * 1000:.0f} mm)", p_mid,
                              self.CK.R_to_quat_xyzw(W["grasp"][1]), 0.025)
        if r.get("ok"):
            r = self.io.move_line(f"V4.5 descend {source_egg} (slow last {EGG_SLOW_LAST_M * 1000:.0f} mm)", W["grasp"][0],
                                  self.CK.R_to_quat_xyzw(W["grasp"][1]), EGG_SLOW_SPEED, strict=True)
        if not r.get("ok"):
            return r, None, None
        clamp = self.io.gripper_clamp(EGG_CLAMP_N)
        self.io.sleep(0.35)
        return r, clamp, self.io.gripper_state()

    def pick_egg(self, source_egg="egg_1", **_):
        if not self.plan or self.plan.get("source_egg") != source_egg:
            r = self.plan_egg_place(source_egg=source_egg)
            if not r.get("ok"):
                return r
        target_slot = self.plan["target_slot"]
        agree = {}
        # V4.6 (1) pre-pick wrist look at the slot with an EMPTY gripper
        ecfg = self._egg_cfg()
        if not getattr(self, "_slot_looked", False) and not ecfg["wrist_slot_look_before_pick"]:
            self._slot_looked = True
            self._slot_wrist_shift = None
            agree["slot"] = {"accepted": False, "skipped": "switch_off"}
            self.io.emit("[INFO] [V4.6.1 WRIST SLOT] 夹蛋前看槽：关闭（config/egg_carton.json → wrist_slot_look_before_pick）"
                         "→ 槽位用主相机")
        if not getattr(self, "_slot_looked", False):
            self._slot_looked = True
            self._slot_wrist_shift = None
            sl = self._wrist_look_slot_prepick(target_slot)
            agree["slot"] = sl
            if sl and sl.get("accepted"):
                r = self.plan_egg_place(source_egg=source_egg, target_slot=target_slot)
                if not r.get("ok"):
                    return self._res("pick_egg", False, r.get("physical_verification"), reason="REPLAN_AFTER_SLOT_LOOK_FAILED",
                                     nxt=["observe_scene"])
        W, Q = self.plan["_wps"], self.plan["_q"]
        self.io.gripper_open(egg_open_mm())
        r = self.io.move_joints(f"V4.3 pregrasp {source_egg}", Q["pregrasp"])
        if not r.get("ok"):
            return self._res("pick_egg", False, r, reason="MOTION_FAILED", nxt=["return_to_safe_pose"])
        width_mm = float((self.cam.get(source_egg) or {}).get("width_m", 0.042)) * 1000.0
        clamp = st_at_clamp = None
        gap_clamp = None
        for attempt in (1, 2):
            # V4.6 (2) main vs wrist camera at the egg
            ok_al, al = self._egg_wrist_align(source_egg)
            agree[f"egg_{attempt}"] = al
            if not ok_al:
                return self._res("pick_egg", False, {"camera_agreement": agree}, reason="CAMERAS_DISAGREE",
                                 nxt=["observe_scene"])
            if al.get("action") == "replan":
                if self._slot_wrist_shift is None and self._egg_wrist_shift is not None:
                    # the slot was not measured by the wrist camera: the same calibration error lies over the carton
                    sh = self._egg_wrist_shift
                    sr = np.asarray(self.cam[target_slot]["rim"], float)
                    self.cam[target_slot]["rim"] = sr + np.array([sh[0], sh[1], 0.0])
                    self.io.emit(f"[INFO] [V4.6 CAMERA AGREEMENT] 槽位没有被腕部相机测到 → 把鸡蛋处测到的偏差 "
                                 f"({sh[0] * 1000:+.1f}, {sh[1] * 1000:+.1f}) mm 作为局部修正，同样用在 {target_slot}")
                rp = self.plan_egg_place(source_egg=source_egg, target_slot=target_slot)
                if not rp.get("ok"):
                    return self._res("pick_egg", False, rp.get("physical_verification"), reason="REPLAN_AFTER_EGG_LOOK_FAILED",
                                     nxt=["observe_scene"])
                W, Q = self.plan["_wps"], self.plan["_q"]
                r = self.io.move_joints(f"V4.6 pregrasp (wrist position) {source_egg}", Q["pregrasp"])
                if not r.get("ok"):
                    return self._res("pick_egg", False, r, reason="MOTION_FAILED", nxt=["return_to_safe_pose"])
            self.io.emit(
                f"[INFO] [V4.5 EGG PICK] 垂直下探至鸡蛋赤道：胶垫中心离桌 {self.plan.get('grasp_pad_z_mm', 21.0):.1f} mm，"
                f"最低指尖离桌 {self.plan.get('lowest_tip_z_mm', 9.5):.1f} mm（桌面取 {self.plan.get('table_z_source', '?')}），"
                f"最后 {EGG_SLOW_LAST_M * 1000:.0f} mm 慢速、到位误差 ≤ {STRICT_POS_MM} mm / {STRICT_ROT_DEG}°")
            r, clamp, st_at_clamp = self._descend_and_clamp(source_egg)
            if not r.get("ok"):
                self.io.move_line(f"V4.6 abort retreat {source_egg}", W["pregrasp"][0], self.CK.R_to_quat_xyzw(W["pregrasp"][1]), 0.035)
                return self._res("pick_egg", False, r, reason="DESCENT_FAILED", nxt=["return_to_safe_pose"])
            held_clamp, gap_clamp, why_clamp = self._is_egg_held(clamp, st_at_clamp)
            if not held_clamp:
                self.io.emit(f"[FAIL] [V4.3 EGG PICK] 下探合拢后未抓到鸡蛋：{why_clamp} → 立即张开夹爪并退回安全高度，中止后续平移与插槽")
                self.io.gripper_open(egg_open_mm())
                self.io.move_line(f"V4.3 abort retreat {source_egg}", W["pregrasp"][0],
                                  self.CK.R_to_quat_xyzw(W["pregrasp"][1]), 0.035)
                self.held = None
                return self._res("pick_egg", False, {"gripper": st_at_clamp, "clamp": clamp, "gap_mm": gap_clamp,
                                                     "detail": why_clamp, "camera_agreement": agree},
                                 reason="EGG_NOT_HELD", nxt=["observe_scene"])
            # V4.6.1 off-centre grasp against the MEASURED baseline (config held_gap_mm, 26.5 mm on this SO-101). V4.6
            # assumed "reading ~= egg width 42 mm" and released three good grasps (26.5 mm) - that assumption was wrong.
            base, marg = ecfg["held_gap_mm"], ecfg["offcentre_margin_mm"]
            if gap_clamp is not None:
                self.io.emit(f"[INFO] [V4.6.1 EGG PICK] 夹紧读数 {float(gap_clamp):.1f} mm（基准 {base:.1f} mm，"
                             f"差 {float(gap_clamp) - base:+.1f} mm；判夹偏阈值 < {base - marg:.1f} mm）")
            offc = gap_clamp is not None and float(gap_clamp) < base - marg
            if gap_clamp is not None and float(gap_clamp) > egg_long_axis_gap_mm():   # V4.6.9 / V4.8.8
                if getattr(self, "agx", False):
                    lo_g, hi_g = self.AG.egg_held_gap_mm()
                    self.io.emit(f"[WARN] [V4.6.9 EGG PICK] 夹紧读数 {float(gap_clamp):.1f} mm > {egg_long_axis_gap_mm():.0f} mm"
                                 f"（NERO 原装夹爪正常夹住短轴/端头时约 {lo_g:.0f}–{hi_g:.0f} mm）：很可能夹到了鸡蛋的长轴"
                                 "（鸡蛋朝向识别反了 90°）→ 请看主相机画面里鸡蛋的方向")
                else:
                    self.io.emit(f"[WARN] [V4.6.9 EGG PICK] 夹紧读数 {float(gap_clamp):.1f} mm > {egg_long_axis_gap_mm():.0f} mm（正常夹住短轴时 "
                                 "约 26.5 mm）：很可能夹到了鸡蛋的长轴（鸡蛋朝向识别反了 90°）或空夹标定不对 → 放蛋时鸡蛋不会竖直；"
                                 "请看主相机画面里鸡蛋的方向，并重做「空夹标定」")
            if offc and not ecfg["offcentre_regrasp"]:
                self.io.emit(f"[WARN] [V4.6.1 EGG PICK] 夹紧读数 {float(gap_clamp):.1f} mm 比基准小 {base - float(gap_clamp):.1f} mm，"
                             "可能夹偏 → 只记录，继续（config/egg_carton.json → offcentre_regrasp=false）")
                agree["offcentre_suspected"] = True
            if offc and ecfg["offcentre_regrasp"]:
                self.io.emit(f"[WARN] [V4.6.1 EGG PICK] 夹偏：读数 {float(gap_clamp):.1f} mm < 基准 {base:.1f} − "
                             f"{marg:.0f} mm → 松开、抬起、重新看"
                             + ("、再夹一次" if attempt == 1 else "；已经重试过一次，停止"))
                self.io.gripper_open(egg_open_mm())
                self.io.sleep(0.3)
                self.io.move_line(f"V4.6 regrasp retreat {source_egg}", W["pregrasp"][0],
                                  self.CK.R_to_quat_xyzw(W["pregrasp"][1]), 0.035)
                if attempt == 2:
                    return self._res("pick_egg", False, {"gap_mm": gap_clamp, "held_gap_mm": base,
                                                         "camera_agreement": agree},
                                     reason="EGG_GRASP_OFF_CENTRE", nxt=["observe_scene"])
                continue
            break

        r = self.io.move_line(f"V4.3 lift {source_egg}", W["lift"][0],
                              self.CK.R_to_quat_xyzw(W["lift"][1]), 0.035)
        if not r.get("ok"):
            return self._res("pick_egg", False, r, reason="LIFT_FAILED", nxt=["return_to_safe_pose"])
        st = self.io.gripper_state()
        held_lift, gap_lift, why_lift = self._is_egg_held(clamp, st)
        if not held_lift:
            self.io.emit(f"[FAIL] [V4.3 EGG PICK] 抬升后检测到鸡蛋滑落：{why_lift} → 立即张开夹爪，中止后续平移与插槽")
            self.io.gripper_open(egg_open_mm())
            self.held = None
            return self._res("pick_egg", False, {"gripper": st, "clamp": clamp, "gap_mm": gap_lift, "detail": why_lift},
                             reason="EGG_NOT_HELD", nxt=["observe_scene"])
        self.held = source_egg
        self.stage = "HOLDING"
        return self._res("pick_egg", True,
                         {"source_egg": source_egg, "gap_mm": gap_lift, "gap_at_clamp_mm": gap_clamp,
                          "held_gap_mm": ecfg["held_gap_mm"],
                          "gripper": st, "camera_agreement": agree},
                         nxt=["orient_for_slot", "place_egg_into_slot"])

    def _wrist_look_slot(self, target_slot):
        """V4.5 PRE-ORIENT WRIST LOOK: before the egg is rotated (gripper still pointing straight down), move above the
        slot and let the wrist camera re-measure the slot centre; a trusted shift of 1.5-15 mm re-plans the insertion
        from here. Untrusted / occluded / no wrist camera -> keep the fixed D435i slot position.  -> dict or None"""
        ws_fn = getattr(self.io, "wrist_snapshot", None)
        probe = ws_fn() if ws_fn is not None else None
        if not probe or probe.get("rgb") is None or not probe.get("K") or probe.get("calib_eih") is None:
            self.io.emit("[INFO] [V4.5 WRIST SLOT] 腕部相机未就绪（未连接或未做手眼标定）→ 沿用主相机槽位")
            return None
        slot = self.cam.get(target_slot) or {}
        if slot.get("rim") is None or not self.plan.get("slot_tip_target") or self.plan.get("R_grasp") is None:
            return None
        zt = float(self.plan.get("table_z_m", 0.0))
        tip = np.asarray(self.plan["slot_tip_target"], float)
        R_gr = np.asarray(self.plan["R_grasp"], float)
        p_a_look = np.array([tip[0], tip[1], float(np.asarray(slot["rim"], float)[2]) + EGG_WRIST_LOOK_ABOVE_M])
        p_look, R_look = self.prof.tcp_from_grasp(p_a_look, R_gr)
        q_now = self.io.current_q()
        q_look = None
        for sd in (q_now, self.plan["_q"].get("lift"), self.plan["_q"].get("orient")):
            if sd is None:
                continue
            r_ik = self._fast.ik([list(sd)], p_look, R_look, iters=40)
            if r_ik and r_ik[0] is not None:
                cand = list(r_ik[0])
                if self.CK.check_joint_path([q_now, cand], jump_deg=1e9).get("ok") and self._check_path_fence([q_now, cand], zt):
                    q_look = cand
                    break
        if q_look is None:
            self.io.emit("[INFO] [V4.5 WRIST SLOT] 槽位正上方的俯视姿态不可达 → 沿用主相机槽位")
            return None
        r = self.io.move_joints(f"V4.5 wrist look above {target_slot}", q_look)
        if not r.get("ok"):
            self.io.emit(f"[INFO] [V4.5 WRIST SLOT] 移到俯视位置失败（{r.get('error')}）→ 沿用主相机槽位")
            return None
        self.io.sleep(0.3)
        ws = ws_fn()
        if not ws or ws.get("rgb") is None:
            return None
        import NERO_V386_Real_Wrist_Camera as RWC
        T_tcp = self._fast.fk(np.asarray(self.io.current_q(), float))
        T_flange = T_tcp @ np.linalg.inv(self.CK.T_L7_TCP)
        try:
            chk = RWC.wrist_check_egg_or_slot(ws["rgb"], ws["K"], T_flange, ws["calib_eih"],
                                              np.asarray(slot["rim"], float), kind="slot", undistort_intr=ws.get("intr"))
        except Exception as exc:
            self.io.emit(f"[INFO] [V4.5 WRIST SLOT] 腕部识别出错（{exc}）→ 沿用主相机槽位")
            return None
        if not chk.get("ok") or not chk.get("trusted"):
            self.io.emit(f"[INFO] [V4.5 WRIST SLOT] 腕部相机没有可信地看到 {target_slot}（{chk.get('reason') or '不可信'}，"
                         "可能被夹着的鸡蛋挡住）→ 沿用主相机槽位")
            return chk
        shift = np.asarray(chk["delta_xy_m"], float)
        shift_mm = float(chk["shift_norm_mm"])
        if shift_mm > EGG_WRIST_MAX_SHIFT_M * 1000.0:
            self.io.emit(f"[WARN] [V4.5 WRIST SLOT] 腕部相机测得 {target_slot} 偏 {shift_mm:.1f} mm（> "
                         f"{EGG_WRIST_MAX_SHIFT_M * 1000:.0f} mm，不像同一个孔）→ 沿用主相机槽位，请检查标定")
            return chk
        if shift_mm < 1.5:
            self.io.emit(f"[OK] [V4.5 WRIST SLOT] 腕部相机确认 {target_slot} 位置（偏差 {shift_mm:.1f} mm）")
            return chk
        slot2 = dict(slot)
        slot2["rim"] = np.asarray(slot["rim"], float) + np.array([shift[0], shift[1], 0.0])
        # same arm branch as the original plan (reference = the lift pose); the move look -> orient is checked below
        s_c = self._plan_slot_candidates(slot2, zt, self.plan["_q"]["lift"],
                                         egg_in_G=np.asarray(self.plan["egg_in_G_m"], float),
                                         half_len_m=float(self.plan.get("egg_half_len_m", 0.0275)))
        s_c = [c for c in s_c if self.CK.check_joint_path([q_look, c["q_above"]], jump_deg=1e9).get("ok")
               and self._check_path_fence([q_look, c["q_above"]], zt)]
        if not s_c:
            self.io.emit(f"[WARN] [V4.5 WRIST SLOT] 按腕部相机修正后的位置不可达 → 沿用主相机槽位")
            return chk
        sc = s_c[0]
        tr, t_note = self._plan_transit({"q_lift": self.plan["_q"]["lift"], "p_lift": self.plan["_wps"]["lift"][0]}, sc,
                                        np.asarray(self.plan["egg_in_G_m"], float),
                                        float(self.plan.get("egg_half_len_m", 0.0275)), zt)
        if tr is None:                                       # V4.8.4
            self.io.emit(f"[WARN] [V4.5 WRIST SLOT] 按腕部相机修正后搬运会碰蛋托（{t_note}）→ 沿用主相机槽位")
            return chk
        self.plan.update(_transit=tr, transit_note=t_note)
        W, Q = self.plan["_wps"], self.plan["_q"]
        for k in ("orient", "above_target"):
            W[k] = (sc["p_above"], sc["R_rel"])
        W["release"] = (sc["p_rel"], sc["R_rel"])
        for k in ("rotate", "orient", "above_target"):
            Q[k] = sc["q_above"]
        Q["release"] = sc["q_rel"]
        self.plan.update(place_yaw_deg=round(sc["pyaw"], 1), place_pitch_deg=round(sc["pitch_deg"], 1),
                         egg_long_axis_vertical_err_deg=sc["vert_err_deg"],
                         slot_tip_target=[round(float(v), 4) for v in sc["tip_target"]],
                         wrist_slot_shift_mm=[round(shift[0] * 1000.0, 1), round(shift[1] * 1000.0, 1)])
        self.io.emit(f"[OK] [V4.5 WRIST SLOT] 腕部相机修正 {target_slot}：({shift[0] * 1000:+.1f}, {shift[1] * 1000:+.1f}) mm "
                     f"→ 已按新位置重新规划下插")
        return chk

    def orient_for_slot(self, target_slot=None, **_):
        """Rotate the held egg in the air so its 55 mm long axis (`x_G`) turns from horizontal (parallel to the table)
        to vertical (perpendicular to the table) above the target slot before insertion."""
        if not self.plan:
            return self._res("orient_for_slot", False, reason="NO_PLAN", nxt=["plan_egg_place"])
        if not self.held or self.stage not in ("HOLDING", "ORIENTED"):
            return self._res("orient_for_slot", False, reason="NO_EGG_HELD", nxt=["observe_scene"])
        held_now, gap_now, why_now = self._is_egg_held()
        if not held_now:
            self.io.emit(f"[FAIL] [V4.3 EGG ORIENT] 调整角度前检测到夹爪中无鸡蛋：{why_now} → 中止插槽")
            self.io.gripper_open(egg_open_mm())
            self.held = None
            self.stage = "OBSERVED"
            return self._res("orient_for_slot", False, {"gap_mm": gap_now, "detail": why_now},
                             reason="EGG_NOT_HELD", nxt=["observe_scene"])

        target_slot = target_slot or self.plan["target_slot"]
        wlook = None   # V4.6: the V4.5 look here saw the HELD egg; the slot is now measured before the pick
        Q = self.plan["_q"]
        pitch_deg = float(self.plan.get("place_pitch_deg", 90.0))
        vert_err = float(self.plan.get("egg_long_axis_vertical_err_deg", 0.0))
        self.io.emit(
            f"[INFO] [V4.3 EGG ORIENT] 正在调整鸡蛋角度：绕短轴俯仰旋转 {pitch_deg:+.0f}° "
            f"（使鸡蛋长轴垂直于桌面，垂直偏差 {vert_err:.1f}°）并移至 {target_slot} 正上方"
        )
        transit = self.plan.get("_transit") or []
        if transit:                                    # V4.8.4: high carry with the upright egg, then straight down
            self.io.emit(f"[INFO] [V4.8.4 EGG ORIENT] 搬运路线：{self.plan.get('transit_note')}")
        for st in transit:
            if st["kind"] == "joints":
                r = self.io.move_joints(f"V4.8.4 {st['label']}", st["q"], slow=1.5)
            else:
                r = self.io.move_line(f"V4.8.4 {st['label']}", st["p"], self.CK.R_to_quat_xyzw(st["R"]), 0.03)
            if not r.get("ok"):
                return self._res("orient_for_slot", False, r, reason="ORIENT_MOTION_FAILED",
                                 nxt=["return_to_safe_pose"])
        if not transit:
            r = self.io.move_joints(f"V4.3 orient vertical egg above {target_slot}", Q["orient"], slow=1.5)
            if not r.get("ok"):
                return self._res("orient_for_slot", False, r, reason="ORIENT_MOTION_FAILED", nxt=["return_to_safe_pose"])
        held_after, gap_after, why_after = self._is_egg_held()
        if not held_after:
            self.io.emit(f"[FAIL] [V4.3 EGG ORIENT] 旋转立蛋后鸡蛋脱落：{why_after} → 立即中止下插")
            self.io.gripper_open(egg_open_mm())
            self.held = None
            self.stage = "OBSERVED"
            return self._res("orient_for_slot", False, {"gap_mm": gap_after, "detail": why_after},
                             reason="EGG_LOST_DURING_ORIENT", nxt=["observe_scene"])
        self.stage = "ORIENTED"
        return self._res("orient_for_slot", True,
                         {"target_slot": target_slot, "place_pitch_deg": pitch_deg,
                          "egg_long_axis_vertical_err_deg": vert_err, "gap_mm": gap_after,
                          "wrist_slot_shift_mm": self.plan.get("wrist_slot_shift_mm"),
                          "wrist_look": (None if not wlook else {"ok": wlook.get("ok"), "trusted": wlook.get("trusted")})},
                         nxt=["place_egg_into_slot"])

    def place_egg_into_slot(self, target_slot=None, **_):
        if not self.plan:
            return self._res("place_egg_into_slot", False, reason="NO_PLAN", nxt=["plan_egg_place"])
        if not self.held or self.stage not in ("HOLDING", "ORIENTED"):
            self.io.emit("[FAIL] [V4.3 EGG PLACE] 当前未夹持鸡蛋（self.held 为空）→ 拒绝执行平移与插入蛋槽")
            return self._res("place_egg_into_slot", False, reason="NO_EGG_HELD", nxt=["observe_scene"])
        target_slot = target_slot or self.plan["target_slot"]
        W, Q = self.plan["_wps"], self.plan["_q"]
        if self.stage != "ORIENTED":
            ro = self.orient_for_slot(target_slot=target_slot)
            if not ro.get("ok"):
                return ro
        wchk = self._wrist_recheck_slot_place(target_slot, W)
        held_pre_ins, gap_pre_ins, why_pre_ins = self._is_egg_held()
        if not held_pre_ins:
            self.io.emit(f"[FAIL] [V4.3 EGG PLACE] 下插蛋槽前检测到鸡蛋不在夹爪中：{why_pre_ins} → 中止下插")
            self.io.gripper_open(egg_open_mm())
            self.held = None
            self.stage = "OBSERVED"
            return self._res("place_egg_into_slot", False, {"gap_mm": gap_pre_ins, "detail": why_pre_ins},
                             reason="EGG_LOST_BEFORE_INSERTION", nxt=["observe_scene"])
        r = self.io.move_line(f"V4.3 vertical insert into {target_slot}", W["release"][0],
                              self.CK.R_to_quat_xyzw(W["release"][1]), 0.02, strict=True)
        if not r.get("ok"):
            # V4.6: never let go of the egg somewhere that is not the planned release pose
            self.io.emit(f"[FAIL] [V4.6 EGG PLACE] 下插没有精确到位（{r.get('error')}）→ 不松开鸡蛋，退回槽位上方")
            self.io.move_line(f"V4.6 retreat with egg {target_slot}", W["above_target"][0],
                              self.CK.R_to_quat_xyzw(W["above_target"][1]), 0.03)
            return self._res("place_egg_into_slot", False, r,
                             reason="INSERT_NOT_PRECISE" if "PRECISE" in str(r.get("error")) else "LOWER_FAILED",
                             nxt=["return_to_safe_pose"])
        rel = self._release_tip_error(target_slot)       # V4.6: where the egg tip really is (measured joints)
        # V4.6.10: remember WHERE the egg was let go (base frame) - the verify looks there, not at a slot number
        src_e = self.cam.get(self.plan.get("source_egg") or "") or {}
        self.last_place = {"slot": target_slot,
                           "xy": (rel.get("tip_xy_m") if isinstance(rel, dict) and rel.get("tip_xy_m") else
                                  [float(v) for v in np.asarray(self.cam[target_slot]["rim"], float)[:2]]),
                           "source_xy": ([float(v) for v in np.asarray(src_e["rim"], float)[:2]]
                                         if src_e.get("rim") is not None else None)}
        self.io.gripper_open(egg_open_mm())
        self.io.sleep(0.25)
        r = self.io.move_line(f"V4.3 retreat from {target_slot}", W["above_target"][0],
                              self.CK.R_to_quat_xyzw(W["above_target"][1]), 0.04)
        self.held = None
        self.stage = "PLACED"
        return self._res("place_egg_into_slot", bool(r.get("ok", True)),
                         {"target_slot": target_slot, "release_check": rel,
                          "place_pitch_deg": self.plan.get("place_pitch_deg"),
                          "egg_long_axis_vertical_err_deg": self.plan.get("egg_long_axis_vertical_err_deg"),
                          "wrist_check": wchk},
                         nxt=["verify_egg_in_slot"])

    def _release_tip_error(self, target_slot):
        """V4.6: from the MEASURED joints just before opening: where the held egg's lower tip is (model) vs the slot
        target -> tells afterwards whether a miss came from the motion (this is large) or from the cameras / the
        calibration (this is small but the egg still missed)."""
        try:
            q = np.asarray(self.io.current_q(), float)
            T_tcp = self._fast.fk(q)
            T_g = T_tcp @ np.linalg.inv(self.prof.T_grasp_tcp)
            R, p_a = T_g[:3, :3], T_g[:3, 3]
            e_G = np.asarray(self.plan.get("egg_in_G_m") or [0.0, EGG_HELD_CENTER_Y_M, 0.0], float)
            centre = p_a + R @ e_G
            ax = R[:, 0]
            down = ax if ax[2] <= 0.0 else -ax
            tip = centre + float(self.plan.get("egg_half_len_m", 0.0275)) * down
            tgt = np.asarray(self.plan.get("slot_tip_target") or tip, float)
            dxy = (tip[:2] - tgt[:2]) * 1000.0
            dz = (tip[2] - tgt[2]) * 1000.0
            self.io.emit(f"[INFO] [V4.6 RELEASE CHECK] 松开前（实测关节）鸡蛋下端 vs 目标：水平 ({dxy[0]:+.1f}, {dxy[1]:+.1f}) mm、"
                         f"高度 {dz:+.1f} mm · 槽位来源 {(self.cam.get(target_slot) or {}).get('source', 'main')}")
            return {"tip_xy_err_mm": [round(float(dxy[0]), 1), round(float(dxy[1]), 1)], "tip_z_err_mm": round(float(dz), 1),
                    "slot_source": (self.cam.get(target_slot) or {}).get("source", "main"),
                    "tip_xy_m": [round(float(tip[0]), 4), round(float(tip[1]), 4)]}
        except Exception as exc:
            return {"error": str(exc)}

    def verify_egg_in_slot(self, target_slot=None, looks=2, **_):
        """V4.6.8 VERIFY BY RISE / V4.6.10 VERIFY BY RELEASE POSITION.
        The carton does not move during a place, but a new fit of it can turn by tens of degrees (V4.6.9 run: -97 deg
        before, -134 deg after, the slot numbers moved, the egg stood in "slot_5" 13 mm from the release point and the
        verify looked at the new "slot_1" 72 mm away).  So every piece of evidence is taken at the POINT where the egg
        was let go (measured joints, `last_place`; the planned slot centre before the place when unknown), and the
        slot geometry from BEFORE the place is kept (pinned):
          (a) an egg is detected within 0.5 x pitch of that point;
          (b) a slot of the new view whose centre is within 0.5 x pitch of that point is occupied (rise >= 8 mm);
          (c) that slot's middle rose >= 15 mm compared with the view before the place;
          (d) one more egg stands in the carton (pinned slot centres) and the new one is nearest the target slot.
        Look 1: arm at the start pose; look k >= 2: k-1 x 100 mm higher (a joint-space move when the straight line
        fails - V4.6.9 run: 'Cartesian corridor only 0 %' -> looks 2 and 3 saw the same picture)."""
        target_slot = target_slot or (self.plan or {}).get("target_slot") or "slot_1"
        pin = self.cam.get(target_slot) or {}
        before = (pin.get("raw") or {}).get("rise") or {}
        lp = getattr(self, "last_place", None) or {}
        if lp.get("slot") == target_slot and lp.get("xy"):
            P, p_src = np.asarray(lp["xy"], float), "松开点"
        elif pin.get("rim") is not None:
            P, p_src = np.asarray(pin["rim"], float)[:2], "放蛋前的槽心"
        else:
            P, p_src = None, "-"
        pinned = {k: np.asarray(v["rim"], float)[:2] for k, v in self.cam.items()
                  if k.startswith("slot_") and v.get("rim") is not None}
        n_before = len(getattr(self, "eggs_in_carton", []) or [])     # V4.6.9: eggs in the carton before the place
        ok, ev, res = False, [], {}
        for look in range(max(1, int(looks))):
            if hasattr(self.io, "clear_view"):
                r_cv = self.io.clear_view(min(look, 1), "verify_egg_in_slot") if look <= 1 else {"ok": False}
                if look >= 1 and not (r_cv or {}).get("ok", True) or look >= 2:
                    self._raise_for_look(VERIFY_RAISE_M * look)
            res = self.io.perceive_eggs("verify_egg_in_slot")
            self.last_verify_obs = res
            carton = res.get("carton")
            pm = (carton or {}).get("pitch_mm") or [46.0, 47.0]
            near_lim = VERIFY_EGG_NEAR_FRAC * min(float(pm[0]), float(pm[1])) / 1000.0
            in_lim = EGG_IN_CARTON_FRAC * min(float(pm[0]), float(pm[1])) / 1000.0
            eggs_xy = [np.asarray(e["center_base"][:2], float) for e in (res.get("eggs") or [])]
            why, d_egg, slot_info, gain, rise = [], None, None, None, {}
            if P is not None:
                if eggs_xy:
                    d_egg = min(float(np.linalg.norm(e - P)) for e in eggs_xy)
                    if d_egg <= near_lim:
                        why.append(f"{p_src}旁 {d_egg * 1000:.0f} mm 有鸡蛋")
                # the slot of the NEW view that is nearest the point (whatever its number now is)
                best = None
                for s_ in (carton or {}).get("slots") or []:
                    d_ = float(np.linalg.norm(np.asarray(s_["center_base"][:2], float) - P))
                    if best is None or d_ < best[0]:
                        best = (d_, s_)
                if best is not None and best[0] <= near_lim:
                    slot_info = best[1]
                    rise = slot_info.get("rise") or {}
                    if slot_info.get("occupied"):
                        why.append(f"{p_src}处的槽被占（新画面的 slot_{slot_info.get('slot_id')}，槽心比槽口高 "
                                   f"{rise.get('rise_mm')} mm）")
                    if rise.get("core_top_mm") is not None and before.get("core_top_mm") is not None:
                        gain = round(float(rise["core_top_mm"]) - float(before["core_top_mm"]), 1)
                        if gain >= VERIFY_RISE_GAIN_MM:
                            why.append(f"槽心比放蛋前高了 {gain:.0f} mm")
            # (d) egg count with the PINNED slot centres
            n_after, n_at_target = 0, 0
            for e in eggs_xy if pinned else []:
                dd = {k: float(np.linalg.norm(e - q)) for k, q in pinned.items()}
                k_min = min(dd, key=dd.get)
                if dd[k_min] < in_lim:
                    n_after += 1
                    n_at_target += int(k_min == target_slot)
            if n_after > n_before and n_at_target > 0:
                why.append(f"蛋托里的鸡蛋从 {n_before} 个变成 {n_after} 个（按放蛋前的槽位）")
            hit = len(why) > 0
            ev.append({"look": look + 1, "point": None if P is None else [round(float(v), 4) for v in P],
                       "point_source": p_src, "slot_found": slot_info is not None,
                       "occupied": bool((slot_info or {}).get("occupied")), "rise_mm": rise.get("rise_mm"),
                       "rise_gain_mm": gain, "eggs_in_carton": n_after,
                       "nearest_egg_mm": None if d_egg is None else round(d_egg * 1000.0, 1),
                       "carton_yaw_deg": (carton or {}).get("yaw_deg")})
            self.io.emit(f"[{'OK' if hit else 'INFO'}] [V4.6.10 VERIFY] 第 {look + 1} 次看 {target_slot}（{p_src}）："
                         + ("；".join(why) if hit else
                            f"没有放好的证据（最近的鸡蛋 {'-' if d_egg is None else f'{d_egg * 1000:.0f} mm'}；"
                            f"{'附近没有槽' if slot_info is None else '槽心-槽口 ' + str(rise.get('rise_mm')) + ' mm'}；"
                            f"蛋托里 {n_after} 个鸡蛋，放蛋前 {n_before} 个）"))
            if hit:
                ok = True
                break
        if ok:
            self.stage = "VERIFIED"
        return self._res("verify_egg_in_slot", ok,
                         {"target_slot": target_slot, "occupied": ok, "looks": ev,
                          "remaining_eggs": len(res.get("eggs") or [])},
                         reason=None if ok else "SLOT_EMPTY",
                         nxt=["return_to_safe_pose"] if ok else ["verify_egg_try_harder", "observe_scene"])

    def _raise_for_look(self, dz):
        """V4.6.10: straight up by dz from the start pose; the straight line first, a joint-space move to the IK
        solution of the raised pose when the line fails"""
        try:
            if hasattr(self.io, "go_home"):
                self.io.go_home("V4.6.10 verify look: start pose")
            p, q = self.io.tcp_pose()
            tgt = [float(p[0]), float(p[1]), float(p[2]) + float(dz)]
            r = self.io.move_line(f"V4.6.10 verify look +{dz * 1000:.0f} mm", tgt, q, 0.05)
            if r.get("ok", True):
                return r
            R = self.CK.quat_xyzw_to_R(q)
            for h in (float(dz), 0.5 * float(dz)):          # the full height, then half of it
                sol = self._fast.ik([list(self.io.current_q())], np.asarray([p[0], p[1], p[2] + h], float), R, iters=80)
                if sol and sol[0] is not None:
                    r = self.io.move_joints(f"V4.6.10 verify look +{h * 1000:.0f} mm (joint)", list(sol[0]))
                    self.io.emit(f"[INFO] [V4.6.10 VERIFY] 直线抬高失败 → 关节空间抬高 {h * 1000:.0f} mm："
                                 f"{'OK' if r.get('ok', True) else r.get('error')}")
                    return r
            self.io.emit(f"[INFO] [V4.6.10 VERIFY] 抬高 {dz * 1000:.0f} mm / {dz * 500:.0f} mm 都不可达 → 在起点姿态再看")
            return {"ok": False, "error": "raise not reachable"}
        except Exception as exc:
            self.io.emit(f"[INFO] [V4.6.10 VERIFY] 抬高看不了（{exc}）→ 在当前位置看")
            return {"ok": False, "error": str(exc)}

    def _wrist_look_at(self, xy, z_top):
        """V4.6.10: gripper pointing down 120 mm above (xy, z_top); the wrist camera looks for an egg top there"""
        ws_fn = getattr(self.io, "wrist_snapshot", None)
        probe = ws_fn() if ws_fn is not None else None
        if not probe or probe.get("rgb") is None or not probe.get("K") or probe.get("calib_eih") is None:
            return {"ok": False, "reason": "腕部相机未就绪"}
        R_gr = np.asarray((self.plan or {}).get("R_grasp") if (self.plan or {}).get("R_grasp") is not None
                          else np.diag([1.0, -1.0, -1.0]), float)
        p_a = np.array([float(xy[0]), float(xy[1]), float(z_top) + EGG_WRIST_LOOK_ABOVE_M])
        p_look, R_look = self.prof.tcp_from_grasp(p_a, R_gr)
        q_now = self.io.current_q()
        sol = self._fast.ik([list(q_now)], p_look, R_look, iters=40)
        if not sol or sol[0] is None:
            return {"ok": False, "reason": "松开点正上方的俯视姿态不可达"}
        r = self.io.move_joints("V4.6.10 wrist look at the release point", list(sol[0]))
        if not r.get("ok", True):
            return {"ok": False, "reason": f"移到俯视位置失败：{r.get('error')}"}
        self.io.sleep(0.3)
        ws = ws_fn()
        if not ws or ws.get("rgb") is None:
            return {"ok": False, "reason": "腕部相机无画面"}
        import NERO_V386_Real_Wrist_Camera as RWC
        T_flange = self._fast.fk(np.asarray(self.io.current_q(), float)) @ np.linalg.inv(self.CK.T_L7_TCP)
        try:
            return RWC.wrist_check_egg_or_slot(ws["rgb"], ws["K"], T_flange, ws["calib_eih"],
                                               [float(xy[0]), float(xy[1]), float(z_top)], kind="egg",
                                               undistort_intr=ws.get("intr"))
        except Exception as exc:
            return {"ok": False, "reason": f"腕部识别出错：{exc}"}

    def verify_egg_try_harder(self, target_slot=None, **_):
        """V4.6.10 TRY HARDER after a failed verify:
        1. the wrist camera looks straight down at the release point (an egg top within 25 mm = placed);
        2. otherwise: did the egg leave the table (nothing where it was picked) and is no egg lying near the release
           point?  -> UNCONFIRMED (probably in the carton): the task goes on, the summary is YELLOW, not SUCCESS;
           an egg lying near the release point -> it fell out (the next round picks it again)."""
        target_slot = target_slot or (self.plan or {}).get("target_slot") or "slot_1"
        lp = getattr(self, "last_place", None) or {}
        pin = self.cam.get(target_slot) or {}
        xy = lp.get("xy") or (None if pin.get("rim") is None else list(np.asarray(pin["rim"], float)[:2]))
        if xy is None:
            return self._res("verify_egg_try_harder", False, reason="NO_RELEASE_POINT", nxt=["observe_scene"])
        z_rim = float(np.asarray(pin["rim"], float)[2]) if pin.get("rim") is not None else 0.03
        z_top = z_rim + 0.035
        w = self._wrist_look_at(xy, z_top)
        self.io.emit(f"[INFO] [V4.6.10 TRY HARDER] 腕部相机俯视松开点：" + (
            f"看到鸡蛋，离松开点 {w.get('shift_norm_mm')} mm" if w.get("ok") else str(w.get("reason"))))
        if w.get("ok") and w.get("trusted"):
            self.stage = "VERIFIED"
            if hasattr(self.io, "go_home"):
                self.io.go_home("V4.6.10 after the wrist look")
            return self._res("verify_egg_try_harder", True, {"target_slot": target_slot, "how": "wrist_camera",
                                                            "wrist": {k: w.get(k) for k in ("measured_xyz", "shift_norm_mm")}},
                             nxt=["return_to_safe_pose"])
        if hasattr(self.io, "go_home"):
            self.io.go_home("V4.6.10 after the wrist look")
        res = self.io.perceive_eggs("verify_egg_try_harder")
        carton = res.get("carton")
        pinned = [np.asarray(v["rim"], float)[:2] for k, v in self.cam.items()
                  if k.startswith("slot_") and v.get("rim") is not None]
        pm = (carton or {}).get("pitch_mm") or [46.0, 47.0]
        in_lim = EGG_IN_CARTON_FRAC * min(float(pm[0]), float(pm[1])) / 1000.0
        P = np.asarray(xy, float)
        table_eggs = [np.asarray(e["center_base"][:2], float) for e in (res.get("eggs") or [])
                      if not (pinned and min(float(np.linalg.norm(np.asarray(e["center_base"][:2], float) - q))
                                             for q in pinned) < in_lim)]
        src = lp.get("source_xy")
        src_left = src is None or not any(float(np.linalg.norm(e - np.asarray(src, float))) < VERIFY_SOURCE_GONE_M
                                          for e in table_eggs)
        stray = [float(np.linalg.norm(e - P)) for e in table_eggs if float(np.linalg.norm(e - P)) < VERIFY_STRAY_EGG_M]
        info = {"target_slot": target_slot, "wrist": w.get("reason") or w.get("shift_norm_mm"),
                "source_left_table": bool(src_left), "stray_egg_mm": None if not stray else round(min(stray) * 1000, 0)}
        if stray:
            self.io.emit(f"[WARN] [V4.6.10 TRY HARDER] 松开点旁 {min(stray) * 1000:.0f} mm 的桌面上有鸡蛋：可能掉出来了"
                         "（下一轮会重新抓它）")
            return self._res("verify_egg_try_harder", False, info, reason="EGG_FELL_OUT", nxt=["observe_scene"])
        if src_left and not self.held:
            self.io.emit("[WARN] [V4.6.10 TRY HARDER] 相机没有确认，但夹爪已空、原位置没有鸡蛋、松开点附近桌面也没有 → "
                         "记为「大概率已放入（未确认）」，继续下一步")
            return self._res("verify_egg_try_harder", True, info, nxt=["return_to_safe_pose"], unconfirmed=True,
                             warnings=[f"{target_slot}: 大概率已放入，未确认"])
        return self._res("verify_egg_try_harder", False, info, reason="NOT_PLACED", nxt=["observe_scene"])

    def return_to_safe_pose(self, **_):
        if self.held:
            return self._res("return_to_safe_pose", False, reason="EGG_STILL_HELD", nxt=["place_egg_into_slot"])
        self.io.gripper_open(egg_open_mm())
        r = self.io.go_home("V4.3 egg task end")
        return self._res("return_to_safe_pose", bool(r.get("ok", True)), {"detail": r.get("error")})

    def run_tool(self, name, args=None):
        fn = {
            "observe_scene": self.observe_scene,
            "plan_egg_place": self.plan_egg_place,
            "plan_cup_stack": lambda **kw: self.plan_egg_place(
                source_egg=kw.get("source_egg") or kw.get("source_cup") or "egg_1",
                target_slot=kw.get("target_slot") or kw.get("target_cup") or "slot_1"),
            "pick_egg": self.pick_egg,
            "orient_for_slot": self.orient_for_slot,
            "place_egg_into_slot": self.place_egg_into_slot,
            "verify_egg_in_slot": self.verify_egg_in_slot,
            "verify_stack": self.verify_egg_in_slot,
            "verify_egg_try_harder": self.verify_egg_try_harder,
            "return_to_safe_pose": self.return_to_safe_pose,
        }.get(name)
        if fn is None:
            return {"ok": False, "tool": name, "reason": "UNKNOWN_TOOL"}
        return fn(**(args or {}))

    def scripted_episode(self, source="egg_1", target="slot_1", try_harder=False):
        """one egg: observe -> plan -> pick -> orient -> place -> verify.  V4.6.8 TRY HARDER: every failed step is
        retried with a different strategy before the episode gives up (see _one_egg)."""
        out = []
        self._one_egg(out, source, target, try_harder)
        return out

    def _try(self, out, name, args):
        r = self.run_tool(name, args)
        out.append(r)
        return r

    def _observe(self, out, try_harder):
        r = self._try(out, "observe_scene", {})
        n = 0
        while try_harder and n < 2 and (not r.get("ok") or not (r.get("scene") or {}).get("carton")):
            n += 1
            self.io.emit(f"[INFO] [V4.6.8 TRY HARDER] 识别不完整 → 让开视线后再看（第 {n + 1} 次）")
            if hasattr(self.io, "clear_view"):
                self.io.clear_view(n, "observe_scene")
            r = self._try(out, "observe_scene", {})
        return r

    def _one_egg(self, out, source, target, try_harder, max_pick=None, observed=False):
        """-> True when the egg is verified in a slot.  Try-harder strategies: observe again from a clearer view;
        plan with another egg / slot; a failed pick -> open, back up, look again, re-plan, pick again (2x); a failed
        orient / insert -> look at the carton again, re-plan the place to the same slot, then to the other free slots
        (egg stays in the gripper); a failed verify -> a third look from higher."""
        if not observed:
            r = self._observe(out, try_harder)
            if not r.get("ok"):
                return False
        r = self._try(out, "plan_egg_place", {"source_egg": source, "target_slot": target})
        if not r.get("ok") and try_harder:
            for egg in [e for e in self.source_eggs() if e != source]:
                self.io.emit(f"[INFO] [V4.6.8 TRY HARDER] {source} 规划失败（{r.get('reason')}）→ 换鸡蛋 {egg}")
                r = self._try(out, "plan_egg_place", {"source_egg": egg, "target_slot": target})
                if r.get("ok"):
                    break
        if not r.get("ok"):
            return False
        picks = (3 if try_harder else 1) if max_pick is None else max_pick
        for k in range(picks):
            r = self._try(out, "pick_egg", {"source_egg": self.plan["source_egg"]})
            if r.get("ok"):
                break
            if k + 1 >= picks or self.held:
                return False
            self.io.emit(f"[INFO] [V4.6.8 TRY HARDER] 夹取失败（{r.get('reason')}）→ 张开、退回、重新识别、重新规划后再夹"
                         f"（第 {k + 2} 次）")
            self.io.gripper_open(egg_open_mm())
            self.io.go_home("V4.6.8 try harder: back before a new pick")
            r2 = self._observe(out, try_harder)
            if not r2.get("ok") or not self.source_eggs():
                return False
            r2 = self._try(out, "plan_egg_place", {"source_egg": self.source_eggs()[0], "target_slot": target})
            if not r2.get("ok"):
                return False
        tried = [self.plan["target_slot"]]
        while True:
            r = self._try(out, "orient_for_slot", {"target_slot": self.plan["target_slot"]})
            if r.get("ok"):
                r = self._try(out, "place_egg_into_slot", {"target_slot": self.plan["target_slot"]})
            if r.get("ok"):
                break
            if not try_harder or not self.held:
                return False
            # look at the carton again (fresh slot coordinates), same slot first, then the other free slots
            self.refresh_slots()
            nxt = [sl for sl in [self.plan["target_slot"]] + self.free_slots() if sl not in tried[1:]]
            done = False
            for sl in nxt:
                if tried.count(sl) >= 2:
                    continue
                if self.replan_place(sl):
                    tried.append(sl)
                    done = True
                    break
            if not done or len(tried) > 4:
                self.io.emit("[WARN] [V4.6.8 TRY HARDER] 没有别的可行放蛋方案了")
                return False
        r = self._try(out, "verify_egg_in_slot", {"target_slot": self.plan["target_slot"],
                                                  "looks": 3 if try_harder else 2})
        result = bool(r.get("ok"))
        if not result and try_harder and not self.held:          # V4.6.10: wrist look + "did it leave the table?"
            r = self._try(out, "verify_egg_try_harder", {"target_slot": self.plan["target_slot"]})
            if r.get("ok"):
                result = "unconfirmed" if r.get("unconfirmed") else True
        if result:
            lp = getattr(self, "last_place", None) or {}
            xy = lp.get("xy") or list(np.asarray(self.cam[self.plan["target_slot"]]["rim"], float)[:2])
            self.placed_xy = list(getattr(self, "placed_xy", []) or []) + [[float(v) for v in xy[:2]]]
        return result

    def fill_carton_episode(self, try_harder=False, max_eggs=12):
        """V4.6.8 FILL CARTON: put the eggs on the table into the empty slots one after the other.  Each round looks
        again (eggs already in the carton are not picked again, occupied slots are not used), takes the free slot
        FARTHEST from the robot base first (the gripper does not pass over eggs it placed), any reachable egg; the
        jaws never point at an egg already standing next to the slot.  Ends when no egg is left on the table, no slot
        is free, or FILL_MAX_FAILS eggs could not be placed."""
        out, placed, fails, unconfirmed = [], [], 0, []
        for _round in range(int(max_eggs)):
            r = self._observe(out, try_harder)
            if not r.get("ok"):
                break
            eggs, free = self.source_eggs(), self.free_slots()
            self.io.emit(f"[INFO] [V4.6.8 FILL] 第 {_round + 1} 轮：桌上鸡蛋 {len(eggs)} 个 · 空槽 {len(free)} 个 · "
                         f"已放 {len(placed)} 个 · 蛋托里 {len(getattr(self, 'eggs_in_carton', []) or [])} 个")
            if not eggs or not free:
                break
            free.sort(key=lambda k: -float(np.linalg.norm(self.cam[k]["rim"][:2])))
            self.held, self.stage, self.plan = None, "OBSERVED", None
            ok = self._one_egg(out, eggs[0], free[0], try_harder, observed=True)
            if ok == "unconfirmed":                     # V4.6.10: user decision - go on with the next egg
                unconfirmed.append(self.plan["target_slot"])
                self.io.emit(f"[WARN] [V4.6.10 FILL] {self.plan['target_slot']} 记为未确认，继续下一个鸡蛋")
            elif ok:
                placed.append(self.plan["target_slot"])
            else:
                fails += 1
                if self.held:
                    self.io.emit("[FAIL] [V4.6.8 FILL] 鸡蛋还在夹爪里，停止（请人工处理）")
                    break
                if fails >= (FILL_MAX_FAILS if try_harder else 1):
                    self.io.emit(f"[FAIL] [V4.6.8 FILL] {fails} 个鸡蛋没放成功 → 停止")
                    break
            if not self.held:
                self._try(out, "return_to_safe_pose", {})
        self.io.emit(f"[{'OK' if placed and not unconfirmed else 'WARN'}] [V4.6.8 FILL] 结束：放好 {len(placed)} 个 {placed}"
                     + (f" · 未确认 {len(unconfirmed)} 个 {unconfirmed}" if unconfirmed else "") + f" · 失败 {fails} 次")
        self.fill_result = {"placed": placed, "fails": fails, "unconfirmed": unconfirmed}
        return out


class RealSortSkills:
    """V3.92 REAL SORT ITEMS ADAPTER: wraps NERO_V372_Sort_Skills.SortSkills with D435i YOLOE perception
    so sort_items can run in plan preview / hover / execute modes on the real robot tab."""

    def __init__(self, io, knobs=None, skill=None):
        import NERO_V343_Scenes as SC
        import NERO_V362_Cup_Skills as CK
        import NERO_V372_Sort_Skills as SK72
        self.SC = SC
        self.CK = CK
        self.SK72 = SK72
        self.io = io
        self.prof = io.gripper_profile()
        self.skill = skill or {"code": "SI", "short_name": "Sort Items (SO-101)", "source": "real_v392"}
        self.stage = "IDLE"
        self.held = None
        self.plan = None
        self.cam = {}
        self.last_obs = None

    def observe_scene(self, **_):
        res = self.io.perceive_sort_items("observe_scene")
        self.last_obs = res
        self.cam = {}
        items = []
        for d in res.get("items") or []:
            iid = d["det_id"]
            c = [float(v) for v in d["rim_xyz_m"]]
            self.cam[iid] = {"rim": np.array(c, float), "base": np.array(d["base_xyz_m"], float),
                             "in_stack": d["kind"], "raw": d}
            items.append({"id": iid, "label": d["kind"], "centre_xyz_m": [round(v, 4) for v in c]})
        self.stage = "OBSERVED"
        out = {"ok": True, "tool": "observe_scene", "physical_verification": {"items": len(items)},
               "scene": {"items": items, "boxes": list(self.SC.SORT_BINS)}}
        self.io.emit(f"[OK] [V3.92 SORT] observe_scene: {len(items)} items")
        return out

    def plan_sort_item(self, item_id="item_1", box="red", **_):
        if not self.last_obs:
            self.observe_scene()
        if item_id not in self.cam and self.cam:
            item_id = sorted(self.cam)[0]
        if item_id not in self.cam:
            return {"ok": False, "tool": "plan_sort_item", "reason": "ITEM_NOT_FOUND"}
        box = "blue" if str(box).lower() == "blue" else "red"
        it = self.cam[item_id]
        p_it = it["rim"].copy()
        b_xy = self.SC.SORT_BINS[box]["centre"]
        zt_s, _zt_src, _zt_err = conservative_table_z(self.last_obs, try_harder=True)
        p_box = np.array([float(b_xy[0]), float(b_xy[1]), float(zt_s) + 0.05], float)
        R_g = self.SK72.grasp_R(0.0)
        T_inv = np.linalg.inv(self.prof.T_tcp_grasp)
        def _tcp(pt):
            T = np.eye(4); T[:3, :3] = R_g; T[:3, 3] = pt
            Tt = T @ T_inv
            return Tt[:3, 3].copy(), Tt[:3, :3].copy()
        p_g, R_t = _tcp(p_it)
        p_pre = p_g + np.array([0.0, 0.0, 0.07])
        p_lift = p_g + np.array([0.0, 0.0, 0.12])
        p_rel, _ = _tcp(p_box)
        p_above = p_rel + np.array([0.0, 0.0, 0.08])
        q0 = self.io.current_q()
        q_pre = self.CK.ik_from(q0, p_pre, R_t)
        q_g = self.CK.ik_from(q_pre or q0, p_g, R_t) if q_pre is not None else None
        q_lift = self.CK.ik_from(q_g or q0, p_lift, R_t) if q_g is not None else None
        q_above = self.CK.ik_from(q_lift or q0, p_above, R_t) if q_lift is not None else None
        q_rel = self.CK.ik_from(q_above or q0, p_rel, R_t) if q_above is not None else None
        if any(q is None for q in (q_pre, q_g, q_lift, q_above, q_rel)):
            return {"ok": False, "tool": "plan_sort_item", "reason": "IK_NO_SOLUTION"}
        self.plan = {
            "item_id": item_id, "box": box,
            "_wps": {"pregrasp": (p_pre, R_t), "grasp": (p_g, R_t), "lift": (p_lift, R_t),
                     "above_target": (p_above, R_t), "release": (p_rel, R_t)},
            "_q": {"pregrasp": q_pre, "grasp": q_g, "lift": q_lift, "rotate": q_above,
                   "above_target": q_above, "release": q_rel},
        }
        self.stage = "PLANNED"
        return {"ok": True, "tool": "plan_sort_item", "physical_verification": {"item_id": item_id, "box": box}}

    def _align_rotate(self, name, wp_pre, q_pre):
        r = self.io.move_joints(f"V3.92 sort pregrasp {name}", q_pre)
        if not r.get("ok"):
            raise self.CK.CupSkills._Abort("MOTION_FAILED", r)
        return r

    def run_tool(self, name, args=None):
        a = dict(args or {})
        if name == "observe_scene":
            return self.observe_scene()
        if name in ("plan_sort_item", "plan_cup_stack"):
            return self.plan_sort_item(item_id=a.get("item_id") or a.get("source_cup") or "item_1",
                                       box=a.get("box") or a.get("target_cup") or "red")
        if name == "return_to_safe_pose":
            self.io.gripper_open(self.prof.open_mm)
            r = self.io.go_home("V3.92 sort end")
            return {"ok": bool(r.get("ok", True)), "tool": name}
        return {"ok": False, "tool": name, "reason": "UNKNOWN_TOOL"}

    def scripted_episode(self, source="item_1", target="red"):
        out = [self.observe_scene()]
        if not out[-1].get("ok"):
            return out
        out.append(self.plan_sort_item(item_id=source, box=target))
        if not out[-1].get("ok"):
            return out
        W, Q = self.plan["_wps"], self.plan["_q"]
        self.io.gripper_open(self.prof.open_mm)
        for lab, fn in (
            ("pregrasp", lambda: self.io.move_joints("sort pregrasp", Q["pregrasp"])),
            ("descend", lambda: self.io.move_line("sort descend", W["grasp"][0], self.CK.R_to_quat_xyzw(W["grasp"][1]), 0.03)),
            ("clamp", lambda: dict(self.io.gripper_clamp(5.0), ok=True)),
            ("lift", lambda: self.io.move_line("sort lift", W["lift"][0], self.CK.R_to_quat_xyzw(W["lift"][1]), 0.04)),
            ("above_box", lambda: self.io.move_joints("sort carry", Q["above_target"])),
            ("lower", lambda: self.io.move_line("sort lower", W["release"][0], self.CK.R_to_quat_xyzw(W["release"][1]), 0.03)),
            ("release", lambda: dict(self.io.gripper_open(self.prof.open_mm), ok=True)),
            ("retreat", lambda: self.io.move_line("sort retreat", W["above_target"][0], self.CK.R_to_quat_xyzw(W["above_target"][1]), 0.04)),
        ):
            r = fn()
            out.append({"ok": bool(r.get("ok", True)), "tool": lab, "physical_verification": r})
            if not r.get("ok", True):
                return out
        self.stage = "VERIFIED"
        out.append({"ok": True, "tool": "verify_stack", "physical_verification": {"item_id": source, "box": target}})
        return out


# ================================================================================================ run modes
def make_skills(io, knobs=None, skill=None, log=None, scene="stack_cups"):
    if scene == "fill_egg_holder":
        sk = RealEggSkills(io, knobs, skill)
        io.skills = sk
        return sk
    if scene == "sort_items":
        import NERO_V343_Scenes as SC
        import NERO_V372_Sort_Skills as SK72
        SC.set_sort_layout("sort")                    # V4.8.3: a tidy_desk run before switched the item tables
        SK72.sync_layout()
        sk = RealSortSkills(io, knobs, skill)
        io.skills = sk
        return sk
    import NERO_V362_Cup_Skills as CK
    if knobs is None or skill is None:
        knobs, skill = CK.cup_knobs()
    sk = CK.CupSkills(io, knobs, skill)
    io.skills = sk                                     # V3.71 LIVE OVERLAY: the monitor names cups like the skill
    return sk


def _record(sk, io, recorder):
    """V3.68 REAL TASK RECORD: before / after images + step lines for every tool call.
    V4.13.3 STOP GUARD: no tool starts after the stop button, and a tool that ran into the stop ends the whole task
    (live demo 14:30: Try harder took the user's STOPPED_BY_USER for a failed pick and re-observed / re-planned
    60 s again, ten times in a row)"""
    if recorder is not None:
        recorder.wrap(sk, perception_fn=lambda: getattr(io, "last_perception", None))
    _stop_guard(sk, io)
    return sk


def _stop_guard(sk, io):
    ev = getattr(io, "stop_ev", None)
    if ev is None or getattr(sk, "_v4133_stop_guard", False):
        return sk
    orig = sk.run_tool

    def run_tool(name, args=None):
        if ev.is_set():
            raise StopRequested(f"stopped by the user (before {name})")
        r = orig(name, args)
        if ev.is_set():
            io.emit(f"[WARN] [V4.13.3 STOP] 已按停止：{name} 之后任务立即结束（不重试、不再运动）")
            raise StopRequested(f"stopped by the user (during {name})")
        return r
    sk.run_tool = run_tool
    sk._v4133_stop_guard = True
    return sk


def run_plan_preview(io, source, target, knobs=None, skill=None, recorder=None, scene="stack_cups"):
    """mode 1: camera + plan only"""
    io.motion_allowed = False
    sk = _record(make_skills(io, knobs, skill, scene=scene), io, recorder)
    out = [sk.run_tool("observe_scene", {})]
    if out[-1].get("ok"):
        if scene == "fill_egg_holder":
            out.append(sk.run_tool("plan_egg_place", {"source_egg": source, "target_slot": target}))
        elif scene == "sort_items":
            out.append(sk.run_tool("plan_sort_item", {"item_id": source, "box": target}))
        else:
            out.append(sk.run_tool("plan_cup_stack", {"source_cup": source, "target_cup": target}))
    return {"ok": all(r.get("ok") for r in out), "results": out, "skills": sk}


def _hover_pregrasp(sk, io, source, W, Q):
    """V3.67 ALIGN-ROTATE-DESCEND in the hover dry run too (the same CupSkills step as pick_cup): above the cup with
    the current wrist yaw -> rotate in place to the grasp angle -> down to the pregrasp"""
    if sk.prof.align_rotate_m <= 0:
        return io.move_joints(f"V3.65 hover {source}", Q["pregrasp"])
    try:
        info = sk._align_rotate(source, W["pregrasp"], Q["pregrasp"])
    except sk._Abort as e:
        return {"ok": False, "error": f"{e.reason}: {json.dumps(e.info, ensure_ascii=False)[:200]}"}
    p = np.asarray(io.tcp_pose()[0], float)
    return {"ok": True, "tcp_error_mm": round(float(np.linalg.norm(p - W["pregrasp"][0])) * 1000.0, 1),
            "align": info}


def run_hover(io, source, target, knobs=None, skill=None, recorder=None, scene="stack_cups"):
    """mode 2: pregrasp hover above the source rim (jaws ~5 cm above the rim, gripper only opens) -> straight up to
    the lift height -> rotate -> above the target (the carry pose, without a cup) -> back to the start posture"""
    CK = io.CK
    sk = _record(make_skills(io, knobs, skill, scene=scene), io, recorder)
    io.home_q = io.current_q()
    res = [sk.run_tool("observe_scene", {})]
    if not res[-1].get("ok"):
        return {"ok": False, "results": res, "skills": sk}
    if scene == "fill_egg_holder":
        res.append(sk.run_tool("plan_egg_place", {"source_egg": source, "target_slot": target}))
    elif scene == "sort_items":
        res.append(sk.run_tool("plan_sort_item", {"item_id": source, "box": target}))
    else:
        res.append(sk.run_tool("plan_cup_stack", {"source_cup": source, "target_cup": target}))
    if not res[-1].get("ok") or not sk.plan:
        return {"ok": False, "results": res, "skills": sk}
    Q, W = sk.plan["_q"], sk.plan["_wps"]
    steps = []
    try:
        if io.grip is not None:
            io.gripper_open(egg_open_mm() if scene == "fill_egg_holder" else sk.prof.open_mm)
        transit_steps = (sk.plan.get("_transit") or []) if scene == "fill_egg_holder" else []
        if transit_steps:
            carry_seq = [
                (f"transit {st.get('label')} -> {target}", (
                    (lambda st_=st: io.move_joints(f"V4.8.8 hover {st_.get('label')}", st_["q"]))
                    if st.get("kind") == "joints" else
                    (lambda st_=st: io.move_line(f"V4.8.8 hover {st_.get('label')}", st_["p"], CK.R_to_quat_xyzw(st_["R"]), 0.03))
                ))
                for st in transit_steps
            ]
        else:
            carry_seq = [
                ("rotate to the place orientation", lambda: io.move_joints("V3.65 hover rotate", Q["rotate"])),
                (f"above {target}", lambda: io.move_joints(f"V3.65 hover {target}", Q["above_target"])),
            ]
        hover_seq = [
            (f"hover above {source} (pregrasp)", lambda: _hover_pregrasp(sk, io, source, W, Q)),
            ("dwell", lambda: (io.sleep(float(io.cfg["hover_dwell_s"])), {"ok": True})[1]),
            ("check", lambda: ((io.perceive_eggs(f"hover {source}") if scene == "fill_egg_holder" else (io.perceive_sort_items(f"hover {source}") if scene == "sort_items" else io.perceive(f"hover {source}"))), {"ok": True})[1]),
            ("up to the lift height", lambda: io.move_line("V3.65 hover up", W["lift"][0],
                                                           CK.R_to_quat_xyzw(W["lift"][1]), 0.05)),
        ] + carry_seq + [
            ("dwell", lambda: (io.sleep(float(io.cfg["hover_dwell_s"])), {"ok": True})[1]),
        ]
        for label, fn in hover_seq:
            io.check_stop()
            r = fn()
            steps.append((label, bool(r.get("ok")), r.get("tcp_error_mm"), r.get("error") or r.get("why")))
            io.emit(f"[{'OK' if r.get('ok') else 'FAIL'}] [V3.65 HOVER] {label}"
                    + (f" | TCP error {r.get('tcp_error_mm')} mm" if r.get("tcp_error_mm") is not None else "")
                    + (f" | {r.get('error') or r.get('why')}" if not r.get("ok") else ""))
            if not r.get("ok"):
                break
    except StopRequested:
        steps.append(("stop", False, None, "stopped by the user"))
    finally:
        if not io.stop_ev.is_set():
            h = io.go_home("V3.65 hover back")
            steps.append(("back to the start posture", bool(h.get("ok")), None, h.get("error")))
    ok = all(s[1] for s in steps)
    return {"ok": ok, "results": res, "steps": steps, "skills": sk}


def run_execute(io, source, target, knobs=None, skill=None, agent=None, llm_cfg=None, recorder=None, scene="stack_cups",
                try_harder=False, fill_all=False):
    """mode 3: the full task - scripted (observe, plan, pick, place, verify, back) or the LLM agent.
    V4.6.8: try_harder (eggs: retry strategies per step; LLM: told not to give up + twice the tool steps),
    fill_all (eggs: one egg after the other into the empty slots)."""
    import NERO_V362_Cup_Skills as CK
    sk = _record(make_skills(io, knobs, skill, scene=scene), io, recorder)
    io.home_q = io.current_q()
    sk.try_harder = bool(try_harder)                # V4.6.12: plan_egg_place reads it (table height option A)
    if scene == "fill_egg_holder" and fill_all:
        out = sk.fill_carton_episode(try_harder=try_harder)
        if not getattr(sk, "held", None):
            out.append(sk.run_tool("return_to_safe_pose", {}))
        fr = getattr(sk, "fill_result", {}) or {}
        return {"ok": bool(fr.get("placed") or fr.get("unconfirmed")) and not fr.get("fails"), "results": out, "skills": sk,
                "fill": fr, "unconfirmed": bool(fr.get("unconfirmed"))}
    if agent is None or scene in ("fill_egg_holder", "sort_items"):
        out = (sk.scripted_episode(source, target, try_harder=try_harder) if scene == "fill_egg_holder"
               else sk.scripted_episode(source, target))
        held = getattr(sk, "held", None)
        if not held:
            out.append(sk.run_tool("return_to_safe_pose", {}))
        ok = any(r.get("tool") in ("verify_stack", "verify_egg_in_slot", "verify_egg_try_harder") and r.get("ok")
                 for r in out)
        return {"ok": ok, "results": out, "skills": sk, "unconfirmed": any(r.get("unconfirmed") for r in out)}
    c = dict(llm_cfg or {})
    task = c.get("task") or f"Stack {source} into {target}"
    steps = max(10, min(60, int(c.get("max_tool_steps", 30))))
    if try_harder:                                   # V4.6.8/V4.6.9 TRY HARDER for the LLM agent (rules in V362)
        steps = min(90, steps * 2)
    final = CK.run_cup_task(agent, sk, task, c.get("model"),
                            c.get("api_key", ""), c.get("reasoning_effort", "low"),
                            steps, emit=io.emit, dry_run=False, try_harder=try_harder)
    return {"ok": sk.stage == "VERIFIED", "final": final, "skills": sk}


def parse_task_cups(task):
    """'Stack cup_1 into cup_2' / 'put cup_2 into cup_1' / '把 cup_2 放进 cup_1' -> (source, target)"""
    import re
    t = str(task or "").lower().replace(" ", "")
    m = re.findall(r"cup_?([12])", t)
    if len(m) >= 2 and m[0] != m[1]:
        return f"cup_{m[0]}", f"cup_{m[1]}"
    return "cup_1", "cup_2"


# ================================================================================================ arm adapter
class PipelineArm:
    """real arm through NERO_V313 RealPipeline + the joint panel's model"""

    def __init__(self, pipe, model_fn, log=print):
        self.pipe, self.model_fn, self.log = pipe, model_fn, log

    @property
    def model(self):
        return self.model_fn()

    def q(self):
        m = self.model
        if not m:
            return None
        a = self.pipe.actual_arm_deg(m)
        return [math.radians(v) for v in a] if a else None

    def exec_path(self, path, times, label):
        m = self.model
        if not m:
            return {"ok": False, "error": "no robot model (step 5/6)"}
        if hasattr(self.pipe, "move_joint_path") and self.pipe.supports_joint_path():
            t_T = getattr(self, "so101_tool_T", None)
            t_zmin = getattr(self, "so101_tool_z_min_above_table_m", None)
            if t_T is not None:
                r = self.pipe.move_joint_path(m, path, times, label=label, tool_T=t_T, tool_z_min_above_table_m=t_zmin)
            else:
                r = self.pipe.move_joint_path(m, path, times, label=label)
            return dict(r, kind="path")
        # fallback (old monitor): short MoveIt joint goals along the same path (each <= ~3 deg / ~10 mm)
        self.log(f"[WARN] [V3.65 REAL] {label}: ROS monitor without joint-path support -> short MoveIt joint goals")
        keep = [path[0]]
        for p in path[1:]:
            if max(abs(a - b) for a, b in zip(p, keep[-1])) >= math.radians(3.0):
                keep.append(p)
        if keep[-1] is not path[-1]:
            keep.append(path[-1])
        r = {"ok": True}
        for k, p in enumerate(keep[1:]):
            r = self.pipe.move_and_settle(m, list(p), 0.08, label=f"{label} ({k + 1}/{len(keep) - 1})", settle_s=0.1)
            if not r.get("ok"):
                break
        return dict(r, kind="steps")


def camera_from_tab(cam_tab, yolo=None, n_frames=None, timeout_s=3.0):
    """V3.66 REAL CUP YOLOE PERCEPTION: D435i frames exactly like the Camera tab's object recognition
    (_grab_frames(YP.FUSE_FRAMES): colour of the last frame + all depth frames) + K + T_base_cam + fence (z_table,
    polygon) + calibration note + the Camera tab's YOLOE settings (yolo_cfg_from_tab, read in the Tk thread)"""
    import NERO_V347_Yolo_Perception as YP
    src = getattr(cam_tab, "src", None)
    if src is None or not src.running():
        raise RuntimeError("主相机 D435i 没有连接（本页「连接主相机」或 Camera调试 页）")
    calib = getattr(cam_tab, "result", None) or getattr(cam_tab, "calib", None)
    if not calib or not calib.get("T_base_cam"):
        raise RuntimeError("没有主相机手眼标定（Camera调试 → 标定）")
    if src.K is None:
        raise RuntimeError("相机内参还没读到")
    n = int(n_frames or YP.FUSE_FRAMES)
    t_grab = time.perf_counter()
    if hasattr(cam_tab, "_grab_frames"):
        rgb, depths = cam_tab._grab_frames(n, timeout=timeout_s)
    else:
        rgb, depths, last, t_end = None, [], -1, time.time() + timeout_s
        while len(depths) < n and time.time() < t_end:
            r_, d_, fid = src.frames()
            if r_ is not None and d_ is not None and fid != last:
                rgb, last = r_, fid
                depths.append(d_)
            else:
                time.sleep(0.02)
    if rgb is None or not depths:
        raise RuntimeError("没有拿到相机帧")
    fence = cam_tab._fence() if hasattr(cam_tab, "_fence") else None
    zt = (fence or {}).get("z_table")
    note = cam_tab._calib_note() if hasattr(cam_tab, "_calib_note") else None
    return {"rgb": rgb, "depths": list(depths), "K": dict(src.K), "T_base_cam": calib["T_base_cam"],
            "z_table": None if zt is None else float(zt), "fence_poly": (fence or {}).get("polygon"),
            "calib_note": note, "yolo": yolo, "grab_s": round(time.perf_counter() - t_grab, 3)}


def wrist_from_tab(cam_tab):
    """V3.87 WRIST CAMERA SNAPSHOT FOR CUP SKILLS: fetch latest wrist RGB frame, calibrated wrist intrinsics,
    and Eye-in-Hand calibration from cam_tab if connected and calibrated."""
    wsrc = getattr(cam_tab, "wrist_src", None)
    if wsrc is None or (hasattr(wsrc, "running") and not wsrc.running()):
        return None
    intr = getattr(cam_tab, "intr_result", None) or getattr(cam_tab, "wrist_intr", None)
    he = getattr(cam_tab, "wcalib_result", None) or getattr(cam_tab, "wrist_calib", None)
    K = getattr(wsrc, "K", None) or ((intr or {}).get("K") if intr else None)
    if not K or not he or not he.get("T_flange_cam"):
        return None
    rgb, _d, _fid = wsrc.frames()
    if rgb is None:
        return None
    return {"rgb": rgb, "K": dict(K), "intr": intr, "calib_eih": he}


KIND_TEXT = {"occluded": ("被夹爪挡住", "#b0bec5"), "cup": ("单杯", "#00e676"), "stack": ("已叠好", "#00e5ff"), "unknown": ("不像杯子", "#ff9100"),
             "lifted": ("在夹爪里", "#b0bec5"), "outside": ("围栏外", "#ff5252"), "edge": ("被画面切掉", "#ff9100"),
             "no_depth": ("没有深度", "#ff9100"), "rejected": ("剔除", "#9e9e9e"),
             "not_cup": ("看图：不是杯子", "#ff5252")}                          # V3.74 LLM VISION REVIEW
# V3.74 GEOMETRY MEASURES ONLY: a standing cup is "杯子" (single / nested is the vision review's answer)
KIND_TEXT["cup"] = ("杯子", "#00e676")
KIND_TEXT.update({
    "egg": ("鸡蛋", "#ffd54f"),
    "carton": ("蛋托", "#81d4fa"),
    "slot_free": ("空孔", "#00e676"),
    "slot_occ": ("已入孔", "#ff9100"),
})


OVERLAY_OLD_S = 4.0                    # V3.71 LIVE OVERLAY: contours older than this are marked old (dashed)


def overlay_age_s(overlay, now=None):
    """V3.71 LIVE OVERLAY: seconds since the perception shown on the monitor (None = never)"""
    t = (overlay or {}).get("t")
    return None if t is None else max(0.0, (time.time() if now is None else now) - float(t))


def overlay_dets(res):
    """V3.66 REAL CUP YOLOE PERCEPTION: YOLOE contours + labels (image pixels) for the main monitor"""
    out = []
    for e in (res or {}).get("dets") or []:
        if not e.get("contour"):
            continue
        txt, col = KIND_TEXT.get(e.get("kind"), (str(e.get("kind")), "#ff9100"))
        h = e.get("height_mm")
        top = min(e["contour"], key=lambda p: p[1])
        kind, did = str(e.get("kind") or ""), str(e.get("det_id") or "")
        if kind in ("slot_free", "slot_occ"):          # V4.6.8 SHORT LABELS: a slot = its number only
            lab, small = did.split("_")[-1], True
        elif kind == "egg":
            lab, small = f"{did.replace('egg_', 'e')}", True
        elif kind == "carton":
            lab, small = f"{txt} {e.get('rows', '')}×{e.get('cols', '')}".replace(" ×", ""), False
        else:
            lab, small = f"{did} {txt}" + (f" {h:.0f}mm" if h is not None else "") + f" {e.get('conf', 0):.2f}", False
        out.append({"contour": e["contour"], "color": col, "anchor": top, "label": lab, "small": small})
    return out


# ================================================================================================ GUI tab
MON_MAIN_TITLE = "主相机实时监控（固定 D435i · 识别到的杯子 / 抓取点）"
MON_WRIST_TITLE = "腕部相机实时监控（Innomaker 4MP HDR · OV4688）"


class CameraMonitorMirror:
    """V4.6.1 MIRRORED MONITORS: the two live monitors of the 「Agentic实机任务」 tab (same headings, frame size,
    YOLOE contours / labels, "识别于 … s 前", fingertips F / M, grasp / release marks, wrist cross hair, YOLOE line),
    drawn into another tab (「Smol VLA实机任务」) by the very same drawing code of RealCupTaskTabUI."""

    def __init__(self, tk, ttk, parent, rct_tab, side_by_side=True, yolo_parent=None):
        """yolo_parent: where the YOLOE description line goes (default: under the main monitor). The connect buttons
        sit on the heading line so that nothing falls below the monitors on a 1080-pixel-high screen."""
        import NERO_V314_Joint_Control as JC
        self.rct = rct_tab
        self.photo = self.photo_w = None
        self._shown = (-1, -1)
        DW, DH = rct_tab.DW, rct_tab.DH
        side = "left" if side_by_side else "top"
        fr_m = ttk.Frame(parent)
        fr_m.pack(side=side, anchor="n", padx=(0, 6))
        hm = ttk.Frame(fr_m)
        hm.pack(fill="x")
        ttk.Label(hm, text=MON_MAIN_TITLE, font=("TkDefaultFont", 9, "bold")).pack(side="left")
        ttk.Button(hm, text="▶ 连接主相机", command=rct_tab.on_cam_connect).pack(side="right")
        self.cv = tk.Canvas(fr_m, width=DW, height=DH, bg="#202020", highlightthickness=1, highlightbackground="#999")
        self.cv.pack()
        fr_w = ttk.Frame(parent)
        fr_w.pack(side=side, anchor="n", padx=(0, 6))
        hw = ttk.Frame(fr_w)
        hw.pack(fill="x")
        ttk.Label(hw, text=MON_WRIST_TITLE, font=("TkDefaultFont", 9, "bold")).pack(side="left")
        ttk.Button(hw, text="▶ 连接腕部相机", command=rct_tab.on_wrist_connect).pack(side="right")
        self.cvw = tk.Canvas(fr_w, width=DW, height=DH, bg="#181818", highlightthickness=1, highlightbackground="#607d8b")
        self.cvw.pack()
        self.v_yolo = tk.StringVar(value="")
        JC.fixed_label(tk, yolo_parent if yolo_parent is not None else fr_m, 2, width=DW,
                       textvariable=self.v_yolo, font=("TkDefaultFont", 8), wraplength=DW - 6, pack={"fill": "x"})

    def refresh(self):
        try:
            self.rct._draw_main(self)
            self.rct._draw_wrist(self)
            self.v_yolo.set(self.rct.v_yolo.get())
        except Exception:
            pass


def _tk_messagebox():
    """V4.13.2 REAL LLM MENU: tkinter.messagebox for the key delete confirmation (None without a display)"""
    try:
        import tkinter.messagebox as mb
        return mb
    except Exception:
        return None


class RealCupTaskTabUI:
    """「Agentic实机任务」 tab (V3.65; V4.6.1 renamed from 「NERO实机任务」): live fixed / wrist camera monitors + SO-101 gripper + skill / parameters of the
    stack_cups_so101 simulation + LLM agent + run modes.  Worker threads never touch Tk (queue + after loop)."""
    DW, DH = 512, 288

    def __init__(self, tk, ttk, parent, pipe, jpanel, cam_tab, log=None, ask=None, visible_fn=lambda: True,
                 settings_path=None, gripper=None, safe_tab=None):
        import NERO_V365_STS3215_Gripper as GR
        self.safe_tab = safe_tab
        self.tk, self.ttk, self.pipe, self.jpanel, self.cam_tab = tk, ttk, pipe, jpanel, cam_tab
        self.ext_log = log or (lambda s: None)
        self.ask = ask or (lambda t, q: True)
        self.visible_fn = visible_fn
        self.GR = GR
        self.settings_path = settings_path
        self.st = load_settings(settings_path)
        if self.st.get("geometry"):                                   # V3.75 NEW ADAPTER RING + V3.91 -90 DEG FIX
            self.st["geometry"], self._v375_mount_lines = migrate_geometry_v375(self.st["geometry"])
            self.st["geometry"], self._v391_mount_lines = migrate_geometry_v391(self.st["geometry"])
            if self._v391_mount_lines:
                save_settings(self.st, self.settings_path)
        self.grip_so101 = gripper or GR.SO101RealGripper(self.st.get("gripper") or {}, log=self._log)
        import NERO_V48_Gripper as GG                                  # V4.8: SO-101 or NERO AgxGripper (global)
        self.GG = GG
        self.grip = gripper if isinstance(gripper, GG.GripperProxy) else GG.GripperProxy(self.grip_so101, log=self._log)
        GG.add_listener(lambda t: self._ui(self._on_gripper_switched))
        GG.add_blocker(lambda: "Agentic实机任务 正在运行" if self.busy() else None)
        self.q = queue.Queue()
        self.worker = None
        self.io = None
        self.agent = None
        self.skills = None
        self.overlay = {"cups": [], "plan": None, "dets": []}
        self.knobs, self.skill = None, None
        self.photo = self.photo_w = None
        self._shown = (-1, -1)
        self._build(parent)
        self.after_id = None
        if getattr(self, "_v375_mount_lines", None):                  # V3.75 NEW ADAPTER RING (once, at start)
            self._log("[INFO] [V3.76 REAL] SO-101 安装方向已更新（上下开合、动指在上，偏转默认 -90°）：" + "；".join(self._v375_mount_lines)
                      + "。转接环厚度仍按旧值，请实测后在“实机夹爪几何”里填写并保存。")
        if getattr(self, "_v391_mount_lines", None):
            self._log("[INFO] [V3.91 REAL] SO-101 夹爪偏转已自动校准：" + "；".join(self._v391_mount_lines))
        self._schedule()

    # ---------------------------------------------------------------- helpers
    def _log(self, s):
        self.q.put(("log", str(s)))
        try:
            self.ext_log(str(s))
        except Exception:
            pass

    def busy(self):
        return self.worker is not None and self.worker.is_alive()

    def _ui(self, fn):
        self.q.put(("fn", fn))

    # ---------------------------------------------------------------- build
    def _build(self, parent):
        tk, ttk = self.tk, self.ttk
        import NERO_V314_Joint_Control as JC
        self.v_status = tk.StringVar(value="")
        JC.fixed_label(tk, parent, 2, width=1180, textvariable=self.v_status, font=("TkDefaultFont", 9, "bold"),
                       wraplength=1170, pack={"fill": "x", "pady": (0, 2)})
        scf = ttk.Frame(parent)
        scf.pack(fill="x", pady=(0, 4))
        ttk.Label(scf, text="实机任务场景切换：", font=("TkDefaultFont", 9, "bold")).pack(side="left")
        self.v_task_scene = tk.StringVar(value=str(self.st.get("task_scene") or "stack_cups"))
        for sc_key, sc_lab in TASK_SCENES:
            ttk.Radiobutton(scf, text=sc_lab, value=sc_key, variable=self.v_task_scene,
                            command=self.on_scene_change).pack(side="left", padx=(4, 10))
        body = ttk.Frame(parent)
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        right = ttk.Frame(body)
        right.pack(side="left", fill="both", expand=True, padx=(8, 0))

        # -- monitors
        ttk.Label(left, text=MON_MAIN_TITLE, font=("TkDefaultFont", 9, "bold")).pack(anchor="w")
        self.cv = tk.Canvas(left, width=self.DW, height=self.DH, bg="#202020", highlightthickness=1,
                            highlightbackground="#999")
        self.cv.pack()
        ttk.Label(left, text=MON_WRIST_TITLE, font=("TkDefaultFont", 9, "bold")).pack(anchor="w", pady=(4, 0))
        self.cvw = tk.Canvas(left, width=self.DW, height=self.DH, bg="#181818", highlightthickness=1,
                             highlightbackground="#607d8b")
        self.cvw.pack()
        cb = ttk.Frame(left)
        cb.pack(fill="x", pady=2)
        ttk.Button(cb, text="▶ 连接主相机", command=self.on_cam_connect).pack(side="left")
        ttk.Button(cb, text="▶ 连接腕部相机", command=self.on_wrist_connect).pack(side="left", padx=4)
        ttk.Button(cb, text="识别杯子（不动）", command=self.on_perceive).pack(side="left", padx=4)
        self.v_video = tk.BooleanVar(value=bool(self.st.get("record_video", False)))      # V3.69 TASK VIDEO
        ttk.Checkbutton(cb, text="任务录像", variable=self.v_video).pack(side="left", padx=4)
        # V3.66 REAL CUP YOLOE PERCEPTION: the Camera tab's YOLOE object recognition (same model / confidence)
        yb = ttk.Frame(left)
        yb.pack(fill="x", pady=(0, 2))
        ttk.Label(yb, text="杯子识别 YOLOE 提示词").pack(side="left")
        self.v_cup_prompt = tk.StringVar(value=str(self.st.get("cup_prompt") or "cup"))
        ttk.Entry(yb, textvariable=self.v_cup_prompt, width=14).pack(side="left", padx=2)
        ttk.Label(yb, text="（模型 / 置信度 = Camera调试 → 视觉定位）").pack(side="left")
        self.v_yolo = tk.StringVar(value="")
        JC.fixed_label(tk, left, 2, width=self.DW, textvariable=self.v_yolo, font=("TkDefaultFont", 8),
                       wraplength=self.DW - 6, pack={"fill": "x"})

        # -- gripper
        gf = ttk.LabelFrame(right, text="夹爪")
        gf.pack(fill="x")
        self.grip_frame = gf
        rs = ttk.Frame(gf)                                             # V4.8 gripper switch (global, all pages)
        rs.pack(fill="x", padx=4, pady=(2, 0))
        ttk.Label(rs, text="当前夹爪").pack(side="left")
        self.v_grip_type = tk.StringVar(value=self.GG.CHOICE_LABELS[self.GG.current_choice()])   # V4.8.4 + Softfin
        self.cb_grip_type = ttk.Combobox(rs, textvariable=self.v_grip_type,
                                         values=[self.GG.CHOICE_LABELS[t] for t in self.GG.CHOICES],
                                         width=30, state="readonly")
        self.cb_grip_type.pack(side="left", padx=4)
        self.cb_grip_type.bind("<<ComboboxSelected>>", lambda _e: self.on_gripper_type())
        ttk.Label(rs, text="（三个页面共用同一个设置）", foreground="#607d8b").pack(side="left")
        self.agx_row = ttk.Frame(gf)                                   # V4.8 NERO AgxGripper basic buttons
        ttk.Button(self.agx_row, text="连接（CAN）", command=lambda: self.on_grip("agx_connect", None)).pack(side="left")
        ttk.Button(self.agx_row, text="张开 60 mm", command=lambda: self.on_grip("gap", 60.0)).pack(side="left", padx=2)
        ttk.Button(self.agx_row, text="张到最大", command=lambda: self.on_grip("gap", 100.0)).pack(side="left", padx=2)
        ttk.Button(self.agx_row, text="夹紧测试", command=lambda: self.on_grip("clamp", None)).pack(side="left", padx=2)
        ttk.Button(self.agx_row, text="失能", command=lambda: self.on_grip("relax", None)).pack(side="left", padx=2)
        ttk.Label(self.agx_row, text="  速度").pack(side="left")             # V4.8.2 finger speed (global)
        self.v_agx_speed = tk.StringVar(value=self.GG.speed_text())
        cbs = ttk.Combobox(self.agx_row, textvariable=self.v_agx_speed, width=5,
                           values=[f"{v}%" for v in self.GG.SPEED_CHOICES],
                           postcommand=lambda: self.v_agx_speed.set(self.GG.speed_text()))
        cbs.pack(side="left", padx=2)
        cbs.bind("<<ComboboxSelected>>", lambda _e: self.on_agx_speed())
        cbs.bind("<Return>", lambda _e: self.on_agx_speed())
        ttk.Label(self.agx_row, text="归零 / 力控标定：实机NERO调试 → 夹爪", foreground="#607d8b").pack(side="left", padx=6)
        self.so101_rows = []
        g = self._so101().cfg
        self.v_port = tk.StringVar(value=str(g["port"]))
        self.v_baud = tk.StringVar(value=str(g["baud"]))
        self.v_sid = tk.StringVar(value=str(g["servo_id"]))
        self.v_sign = tk.StringVar(value=str(g["open_sign"]))
        r0 = ttk.Frame(gf)
        r0.pack(fill="x", padx=4, pady=2)
        self.so101_rows.append(r0)
        ttk.Label(r0, text="串口").pack(side="left")
        self.port_box = ttk.Combobox(r0, textvariable=self.v_port, values=self.GR.STSBus.list_ports() + [self.GR.SIM_PORT],
                                     width=16)
        self.port_box.pack(side="left", padx=2)
        ttk.Button(r0, text="刷新", command=self.on_ports).pack(side="left")
        ttk.Label(r0, text=" 波特率").pack(side="left")
        ttk.Combobox(r0, textvariable=self.v_baud, values=("1000000", "500000", "115200"), width=8,
                     state="readonly").pack(side="left")
        ttk.Label(r0, text=" ID").pack(side="left")
        ttk.Spinbox(r0, from_=0, to=253, textvariable=self.v_sid, width=4).pack(side="left")
        ttk.Label(r0, text=" 张开方向").pack(side="left")
        ttk.Combobox(r0, textvariable=self.v_sign, values=("1", "-1"), width=3, state="readonly").pack(side="left")
        ttk.Button(r0, text="连接", command=self.on_grip_connect).pack(side="left", padx=(6, 2))
        ttk.Button(r0, text="断开", command=self.on_grip_disconnect).pack(side="left")
        r1 = ttk.Frame(gf)
        r1.pack(fill="x", padx=4, pady=2)
        self.so101_rows.append(r1)
        ttk.Button(r1, text="张开 10°（方向检查）", command=lambda: self.on_grip("deg", 10.0)).pack(side="left")
        ttk.Button(r1, text="张开 32 mm（预抓取）", command=lambda: self.on_grip("gap", 32.0)).pack(side="left", padx=2)
        ttk.Button(r1, text="夹紧测试", command=lambda: self.on_grip("clamp", None)).pack(side="left", padx=2)
        ttk.Button(r1, text="卸力", command=lambda: self.on_grip("relax", None)).pack(side="left", padx=2)
        ttk.Button(r1, text="空夹标定（夹爪里不要有东西）", command=lambda: self.on_grip("touch", None)).pack(side="left", padx=2)
        self.v_grip = tk.StringVar(value="夹爪未连接")
        self.lbl_grip = JC.fixed_label(tk, gf, 2, width=640, textvariable=self.v_grip, font=("TkFixedFont", 9),
                                       wraplength=630, pack={"fill": "x", "padx": 4})
        self._show_gripper_rows()

        # -- skill + parameters
        sf = ttk.LabelFrame(right, text="技能与参数（= 仿真「叠杯子 · SO-101 夹爪」场景）")
        sf.pack(fill="x", pady=(6, 0))
        self.v_skill = tk.StringVar(value="")
        JC.fixed_label(tk, sf, 4, width=640, textvariable=self.v_skill, font=("TkFixedFont", 9), wraplength=630,
                       pack={"fill": "x", "padx": 4})
        r2 = ttk.Frame(sf)
        r2.pack(fill="x", padx=4, pady=2)
        cfg = dict(DEFAULT_CFG, **(self.st.get("motion") or {}))
        self.v_jv = tk.StringVar(value=str(cfg["joint_vmax_deg_s"]))
        self.v_lv = tk.StringVar(value=str(cfg["line_vmax_mm_s"]))
        self.v_tq = tk.StringVar(value="" if cfg.get("clamp_torque_pct") in (None, "") else str(cfg["clamp_torque_pct"]))
        for t_, v_, w_ in (("关节速度 °/s", self.v_jv, 5), (" 直线速度 mm/s", self.v_lv, 5),
                           (" 夹紧扭矩 %（空 = 按技能夹紧力）", self.v_tq, 5)):
            ttk.Label(r2, text=t_).pack(side="left")
            ttk.Entry(r2, textvariable=v_, width=w_).pack(side="left")
        ttk.Button(r2, text="重新读取技能", command=self.refresh_skill).pack(side="right")

        # -- V3.67 REAL GRIPPER GEOMETRY + SAFETY
        gf2 = ttk.LabelFrame(right, text="实机夹爪几何与下探安全（只影响实机；仿真不变）")
        gf2.pack(fill="x", pady=(6, 0))
        geo = dict(DEFAULT_CFG, **(self.st.get("geometry") or {}))
        import NERO_V364_SO101_Gripper as G_
        self.v_clear = tk.StringVar(value=str(geo["clearance_mm"]))
        self.v_align = tk.StringVar(value=str(geo["align_rotate_mm"]))
        self.v_stop = tk.StringVar(value="" if geo.get("descent_stop_mm") in (None, "") else str(geo["descent_stop_mm"]))
        self.v_seat = tk.StringVar(value=str(geo["seat_mm"] if geo.get("seat_mm") is not None else round(G_.MOUNT["seat_x_m"] * 1000, 1)))
        self.v_ring = tk.StringVar(value=str(geo["ring_mm"] if geo.get("ring_mm") is not None else round(G_.MOUNT["ring_m"] * 1000, 1)))
        self.v_roll = tk.StringVar(value=str(geo["roll_deg"] if geo.get("roll_deg") is not None else G_.MOUNT["roll_deg"]))
        self.tip_corr = [float(v) for v in (geo.get("tip_corr_mm") or [0.0, 0.0, 0.0])]
        # V3.71 STACK VERIFY: measured nested height (total height of the pair - height of one cup), empty = not measured
        self.v_nested = tk.StringVar(value="" if geo.get("nested_dz_mm") in (None, "") else str(geo["nested_dz_mm"]))
        g0 = ttk.Frame(gf2)
        g0.pack(fill="x", padx=4, pady=2)
        for t_, v_ in (("固定指离杯壁 mm", self.v_clear), (" 对准高度 mm", self.v_align),
                       (" 两段下探：指尖停在杯口上方 mm（空 = 不停）", self.v_stop)):
            ttk.Label(g0, text=t_).pack(side="left")
            ttk.Entry(g0, textvariable=v_, width=5).pack(side="left")
        g1 = ttk.Frame(gf2)
        g1.pack(fill="x", padx=4, pady=2)
        for t_, v_ in (("安装座面 mm", self.v_seat), (" 转接环 mm", self.v_ring), (" 偏转 °", self.v_roll)):
            ttk.Label(g1, text=t_).pack(side="left")
            ttk.Entry(g1, textvariable=v_, width=6).pack(side="left")
        ttk.Button(g1, text="读取碰点标定（固定指尖）", command=self.on_tip_from_touch).pack(side="left", padx=(8, 2))
        ttk.Button(g1, text="清除指尖修正", command=self.on_tip_clear).pack(side="left")
        g2 = ttk.Frame(gf2)
        g2.pack(fill="x", padx=4, pady=2)
        ttk.Label(g2, text="实测套叠增量 mm（两只套好总高 − 单杯高；空 = 未测）").pack(side="left")
        ttk.Entry(g2, textvariable=self.v_nested, width=6).pack(side="left")
        # V3.68 FINGERTIP OVERLAY + ROLL SWEEP
        g2 = ttk.Frame(gf2)
        g2.pack(fill="x", padx=4, pady=2)
        self.v_tips = tk.BooleanVar(value=bool(self.st.get("show_tips", True)))
        ttk.Checkbutton(g2, text="主相机画面画出模型指尖（对照真实指头校「偏转 °」）",
                        variable=self.v_tips).pack(side="left")
        ttk.Button(g2, text="偏转角扫描（只算不动）", command=self.on_roll_sweep).pack(side="right")
        self.v_geo = tk.StringVar(value="")
        JC.fixed_label(tk, gf2, 2, width=640, textvariable=self.v_geo, font=("TkFixedFont", 9), wraplength=630,
                       pack={"fill": "x", "padx": 4})

        # -- agent
        af = ttk.LabelFrame(right, text="Agent（与仿真 NERO SimAgent 同一套叠杯子工具契约）")
        af.pack(fill="x", pady=(6, 0))
        # V4.13.2 REAL LLM MENU: the same LLM panel as the simulation page (every provider, the provider's own model
        # list, 「刷新模型列表」, key check / system keyring); the old row had OpenAI's models only and no refresh
        self.llm_panel = None
        try:
            import NERO_V410_Console_Sim as CS410
            self.llm_panel = CS410.LLMSettingsPanel(
                tk, ttk, af, af, log=self._log, messagebox=_tk_messagebox(),
                title="LLM 设置（实机任务用；运行时读取当前选择）", dry_run=False, steps_max=100, ui=self._ui,
                init={"provider": self.st.get("provider", "openai"), "model": self.st.get("model"),
                      "effort": self.st.get("effort", "low"), "max_steps": self.st.get("max_steps", 30)})
            self.llm_panel.frame.pack(fill="x", padx=4, pady=2)
            lp = self.llm_panel
            self.provs = lp.labels
            self.v_prov, self.v_model, self.v_key = lp.v_prov, lp.v_model, lp.v_key
            self.v_effort, self.v_steps = lp.v_effort, lp.v_steps
        except Exception as exc:                         # fallback: the V4.13.1 row (never leave the page without it)
            self._log(f"[WARN] [V4.13.2 LLM] LLM 设置面板没建成（{type(exc).__name__}: {exc}），用简易设置")
            try:
                import NERO_V2_7_1_Agent as AG
                provs = {p: (AG.LLM_PROVIDERS.get(p) or {}).get("label", p) for p in AG.LLM_PROVIDERS}
                models = list((AG.LLM_PROVIDERS.get("openai") or {}).get("models") or [AG.DEFAULT_MODEL])
            except Exception:
                provs, models = {"openai": "OpenAI"}, ["gpt-6.1-sol"]
            self.provs = provs
            a0 = ttk.Frame(af)
            a0.pack(fill="x", padx=4, pady=2)
            self.v_prov = tk.StringVar(value=provs.get(self.st.get("provider", "openai"), "OpenAI"))
            self.v_model = tk.StringVar(value=self.st.get("model") or models[0])
            self.v_key = tk.StringVar(value="")
            self.v_effort = tk.StringVar(value=self.st.get("effort", "low"))
            self.v_steps = tk.StringVar(value=str(self.st.get("max_steps", 30)))
            ttk.Label(a0, text="Provider").pack(side="left")
            ttk.Combobox(a0, textvariable=self.v_prov, values=list(provs.values()), width=14,
                         state="readonly").pack(side="left")
            ttk.Label(a0, text=" Model").pack(side="left")
            ttk.Combobox(a0, textvariable=self.v_model, values=models, width=18).pack(side="left")
            ttk.Label(a0, text=" Reasoning").pack(side="left")
            ttk.Combobox(a0, textvariable=self.v_effort, values=("none", "low", "medium", "high"), width=7,
                         state="readonly").pack(side="left")
            ttk.Label(a0, text=" Max steps").pack(side="left")
            ttk.Spinbox(a0, from_=10, to=100, textvariable=self.v_steps, width=4).pack(side="left")
            a1 = ttk.Frame(af)
            a1.pack(fill="x", padx=4, pady=2)
            ttk.Label(a1, text="API key（空 = 环境变量）").pack(side="left")
            ttk.Entry(a1, textvariable=self.v_key, show="*", width=40).pack(side="left", padx=2)
        a2 = ttk.Frame(af)
        a2.pack(fill="x", padx=4, pady=2)
        ttk.Label(a2, text="任务").pack(side="left")
        self.v_task = tk.StringVar(value=self.st.get("task") or EXAMPLES[0][1])
        ttk.Entry(a2, textvariable=self.v_task, width=46).pack(side="left", padx=2, fill="x", expand=True)
        for lab, txt in EXAMPLES:
            ttk.Button(a2, text=lab, command=lambda t=txt: self.v_task.set(t)).pack(side="left", padx=1)

        # -- run
        rf = ttk.LabelFrame(right, text="运行档位（先 ① → ② → 再 ③）")
        rf.pack(fill="x", pady=(6, 0))
        r3 = ttk.Frame(rf)
        r3.pack(fill="x", padx=4, pady=2)
        self.v_mode = tk.StringVar(value="plan")
        for k, lab in MODES:
            ttk.Radiobutton(r3, text=lab, value=k, variable=self.v_mode).pack(side="left", padx=(0, 6))
        r4 = ttk.Frame(rf)
        r4.pack(fill="x", padx=4, pady=2)
        self.v_use_llm = tk.BooleanVar(value=bool(self.st.get("use_llm", False)))
        ttk.Checkbutton(r4, text="③ 用 LLM Agent（不勾 = 固定流程：观察→规划→抓→放→验证→回起点）",
                        variable=self.v_use_llm).pack(side="left")
        # V3.74 LLM VISION REVIEW: the selected model looks at the main camera image (all run modes, also 「识别杯子」)
        self.v_vision = tk.BooleanVar(value=bool(self.st.get("vision_review", True)))
        ttk.Checkbutton(r4, text="LLM 看图复核", variable=self.v_vision).pack(side="left", padx=(8, 0))
        ttk.Button(r4, text="■ 停止", command=self.on_stop).pack(side="right")
        ttk.Button(r4, text="▶ 运行", command=self.on_run).pack(side="right", padx=4)
        # V3.69 SPEED MULTIPLIER (left of 「▶ 运行」)
        self.v_speed = tk.StringVar(value=str(self.st.get("speed_mult") or "1X"))
        ttk.Combobox(r4, textvariable=self.v_speed, values=SPEED_CHOICES, width=5, state="readonly").pack(side="right")
        ttk.Label(r4, text="速度").pack(side="right", padx=(8, 2))
        # V4.6.8 TRY HARDER (left of the speed multiplier): do not give up early, try other strategies per step
        self.v_try_harder = tk.BooleanVar(value=bool(self.st.get("try_harder", False)))
        ttk.Checkbutton(r4, text="Try harder", variable=self.v_try_harder).pack(side="right", padx=(8, 0))
        # V4.6.2 TEACH BAR: 「进入示教模式」 「退出示教模式」 「高级」(gravity compensation) - same bar as 「Smol VLA实机任务」
        self.teach_bar = None
        if self.pipe is not None and hasattr(self.pipe, "set_teach_mode"):
            import NERO_V462_Teach_Gravity as TG
            self.teach_bar = TG.TeachBar(tk, ttk, rf, self.pipe, jpanel=self.jpanel, log=self._log, cam_tab=self.cam_tab,
                                         busy_fn=lambda: "实机任务正在运行" if self.busy() else "",
                                         safe_tab_fn=lambda: self.safe_tab)

        # -- log (V4.6.2: the Copy Log row is packed first at the bottom, so the expanding log can never hide it)
        bb = ttk.Frame(right)
        bb.pack(side="bottom", fill="x")
        ttk.Button(bb, text="Copy Log", command=self.copy_log).pack(side="right")
        ttk.Button(bb, text="Clear Log", command=self.clear_log).pack(side="right", padx=(0, 4))   # V4.13.2 CLEAR LOG
        lf = ttk.Frame(right)
        lf.pack(fill="both", expand=True, pady=(6, 0))
        self.txt = tk.Text(lf, height=12, wrap="word", font=("TkFixedFont", 9))
        self.txt.pack(side="left", fill="both", expand=True)
        sb = ttk.Scrollbar(lf, command=self.txt.yview)
        sb.pack(side="right", fill="y")
        self.txt.configure(yscrollcommand=sb.set)
        self.refresh_skill()

    # ---------------------------------------------------------------- skill text
    def on_scene_change(self):
        sc = self.v_task_scene.get() if hasattr(self, "v_task_scene") else "stack_cups"
        default_prompt = SCENE_DEFAULT_PROMPTS.get(sc, "cup")
        cur_p = self.v_cup_prompt.get().strip()
        if cur_p in ("", "cup", "egg, egg carton", "banana, apple, mouse, marker"):
            self.v_cup_prompt.set(default_prompt)
        exs = SCENE_EXAMPLES.get(sc, EXAMPLES)
        cur_t = self.v_task.get().strip()
        all_defaults = {t for pairs in SCENE_EXAMPLES.values() for _l, t in pairs}
        if not cur_t or cur_t in all_defaults:
            self.v_task.set(exs[0][1])
        self.refresh_skill()

    def refresh_skill(self):
        import NERO_V362_Cup_Skills as CK
        try:
            knobs, skill = CK.cup_knobs()
        except Exception as exc:
            self.v_skill.set(f"技能读取失败：{exc}")
            return
        self.knobs, self.skill = knobs, skill
        try:
            geo = self.geometry_cfg() if hasattr(self, "v_clear") else {}
            geo_err = None
        except ValueError as exc:
            geo, geo_err = {}, str(exc)
        p = real_profile(CK, cfg=geo)
        _T, _Tg, m = real_mount(geo)
        tq = self.GR.clamp_torque_pct(knobs["cup_clamp_force_n"], self._so101().cfg)
        if hasattr(self, "v_geo") and self.GG.is_agx():               # V4.8.1
            import NERO_V481_Agx_Geom as AG
            soft = AG.variant() == "softfin"                             # V4.8.4
            self.v_geo.set(geo_err or (
                (f"NERO 原装夹爪-Softfin：柔性指 25.8 mm 宽、指尖在法兰外 {AG.tip_from_flange_mm():.0f} mm，按指尖内 "
                 f"{AG.SOFTFIN_GRASP_FROM_TIP_MM:.0f} mm 处夹；" if soft else
                 f"NERO 原装夹爪：两指对称，指尖在法兰外 {AG.tip_from_flange_mm():.0f} mm（config/gripper.json "
                 f"agx.tip_from_flange_mm），")
                + f"抓杯张开 {p.open_mm:.0f} mm，两种夹法（里外）都试\n抓取前：先到预抓取点上方 "
                f"{p.align_rotate_m * 1000:.0f} mm → 原地转腕 → 竖直降到预抓取点；鸡蛋：夹在离蛋心尽量近、偏大头的位置，"
                "竖起来时尖头朝下、相机朝上；搬运时检查鸡蛋不碰蛋托"))
        elif hasattr(self, "v_geo"):
            self.v_geo.set(geo_err or (
                f"安装：座面 {m['seat_mm']:.1f} mm + 转接环 {m['ring_mm']:.1f} mm · 偏转 {m['roll_deg']:+.1f}° · 指尖修正 "
                f"{m['tip_corr_mm']} mm（夹爪坐标系）\n抓取前：先到预抓取点上方 {p.align_rotate_m * 1000:.0f} mm → 原地转腕到抓取角度"
                f"（两指连线沿杯子半径）→ 竖直降到预抓取点 → 沿杯壁下探"
                + (f"，指尖到杯口上方 {p.descent_stop_above_rim_m * 1000:.0f} mm 停一下复查杯子" if p.descent_stop_above_rim_m
                   else "") + f" · 固定指离杯壁 {p.approach_clearance_m * 1000:.0f} mm"))
        self.v_skill.set(
            f"技能 [{skill.get('code')}] {skill.get('short_name')}（{skill.get('source')}）· 捏深 "
            f"{knobs['cup_rim_pinch_depth_mm']:.0f} mm · 预抓取高 {knobs['cup_pregrasp_height_mm']:.0f} mm · 松手间隙 "
            f"{min(knobs['cup_release_gap_mm'], p.release_gap_max_mm or 1e9):.0f} mm · 对中容差 "
            f"{knobs['cup_release_xy_tol_mm']} mm · 夹紧力 {knobs['cup_clamp_force_n']} N（≈ 扭矩 {tq:.0f} %）\n"
            f"夹爪档案 SO-101：转接环 {m['ring_mm']:.0f} mm · 偏转 {m['roll_deg']:+.0f}° · "
            f"固定指在杯外 · 固定指离杯壁 {p.approach_clearance_m * 1000:.1f} mm · 沿杯壁下探 · 松手后外移 8 mm · "
            f"预抓取指尖缝 32 mm（舵机张开 {self.GR.open_deg_for_virtual_mm(p.open_mm):.1f}°）"
            + ("\n[场景 ② 鸡蛋入蛋托] 6孔蛋托PCA定位 + 鸡蛋短轴抓角 + 腕部相机复查（egg_1 → slot_1）"
               if getattr(self, "v_task_scene", None) and self.v_task_scene.get() == "fill_egg_holder" else
               ("\n[场景 ③ 物品分类] 桌面物品3D定位 + 顶部抓取放入红/蓝分类盒"
                if getattr(self, "v_task_scene", None) and self.v_task_scene.get() == "sort_items" else
                 ("\n[场景 ④ 桌面整理] 说一句你的情况（如「我妈妈一会儿要来」）-> 意图 + 整理计划 + 预览确认 / 提问 -> "
                  "原装夹爪逐件收进水果盘 / 垃圾桶 / 文具盒 / 玩具箱 -> 检查整个桌面并汇报；记住你的回答"
                  if getattr(self, "v_task_scene", None) and self.v_task_scene.get() == "tidy_desk" else ""))))

    # ---------------------------------------------------------------- cameras
    def on_cam_connect(self):
        try:
            self.cam_tab.on_connect()
        except Exception as exc:
            self._log(f"[FAIL] [V3.65 REAL] 主相机：{exc}")

    def on_wrist_connect(self):
        try:
            self.cam_tab.on_wrist_connect()
        except Exception as exc:
            self._log(f"[FAIL] [V3.65 REAL] 腕部相机：{exc}")

    def _schedule(self):
        try:
            self.after_id = self.cv.after(150, self._tick)
        except Exception:
            self.after_id = None

    def _tick(self):
        try:
            self.poll()
        except Exception as exc:
            if getattr(self, "_last_err", None) != str(exc):
                self._last_err = str(exc)
                self._log(f"[WARN] [V3.65 REAL] 刷新：{exc}")
        self._schedule()

    def poll(self):
        while True:
            try:
                kind, v = self.q.get_nowait()
            except queue.Empty:
                break
            if kind == "log":
                self.txt.insert("end", v + "\n")
                self.txt.see("end")
            else:
                v()
        self.v_status.set(self.status_text())
        if not self.visible_fn():
            return
        self._draw_main()
        self._draw_wrist()

    def _photo(self, data):
        try:
            return self.tk.PhotoImage(data=data, format="PPM")
        except Exception:
            import NERO_V325_Camera as CAM
            return self.tk.PhotoImage(data=CAM.png_bytes_from_ppm(data), format="PNG")

    def _draw_main(self, view=None):
        """view: an object with cv / photo / _shown (this tab, or a V4.6.1 CameraMonitorMirror in another tab)"""
        v_ = view if view is not None else self
        src = getattr(self.cam_tab, "src", None)
        if src is None or not src.running():
            return
        _r, _d, fid = src.frames()
        if fid == v_._shown[0]:
            return
        data = src.display_ppm("color", size=(self.DW, self.DH))
        if data is None:
            return
        v_.photo = self._photo(data)
        c = v_.cv
        c.delete("all")
        c.create_image(0, 0, image=v_.photo, anchor="nw")
        v_._shown = (fid, v_._shown[1])
        self._draw_overlay(src, v_)

    def _draw_overlay(self, src, view=None):
        cv_ = (view if view is not None else self).cv
        calib = getattr(self.cam_tab, "result", None) or getattr(self.cam_tab, "calib", None)
        K = src.K
        if not calib or not K:
            return
        T = np.linalg.inv(np.asarray(calib["T_base_cam"], float))
        sx, sy = self.DW / float(K["width"]), self.DH / float(K["height"])

        def proj(p):
            pc = T[:3, :3] @ np.asarray(p, float) + T[:3, 3]
            if pc[2] <= 0.05:
                return None
            return ((K["fx"] * pc[0] / pc[2] + K["ppx"]) * sx, (K["fy"] * pc[1] / pc[2] + K["ppy"]) * sy)
        age = overlay_age_s(self.overlay)
        old = age is not None and age > OVERLAY_OLD_S       # V3.71 LIVE OVERLAY: older contours are drawn dashed
        for d in self.overlay.get("dets") or []:           # V3.66 REAL CUP YOLOE PERCEPTION: YOLOE masks
            pts = []
            for u, v in d["contour"]:
                pts += [u * sx, v * sy]
            if len(pts) >= 6:
                cv_.create_polygon(*pts, outline=d["color"], fill="", width=1 if old else 2,
                                       dash=(4, 3) if old else None)
            if d.get("anchor"):
                cv_.create_text(d["anchor"][0] * sx, d["anchor"][1] * sy - 2, text=d["label"], fill=d["color"],
                                    anchor="s", font=("TkDefaultFont", 7 if d.get("small") else 8, "bold"))
        if age is not None and (self.overlay.get("dets") or self.overlay.get("cups")):
            cv_.create_text(6, self.DH - 4, text=f"识别于 {age:.1f} s 前" + ("（旧）" if old else ""),
                                fill="#ffab40" if old else "#b2ff59", anchor="sw", font=("TkDefaultFont", 9, "bold"))
        for name, c in self.overlay.get("cups") or []:
            uv = proj(c["rim_xyz_m"])
            if uv:
                u, v = uv
                if str(name).startswith(("slot_", "egg_")):  # V4.6.8: number already drawn by the detection label
                    cv_.create_oval(u - 3, v - 3, u + 3, v + 3, outline="#00e5ff", width=1)
                    continue
                cv_.create_oval(u - 6, v - 6, u + 6, v + 6, outline="#00e5ff", width=2)
                cv_.create_text(u + 8, v - 8, text=f"{name} {c['kind']}", fill="#00e5ff", anchor="sw",
                                    font=("TkDefaultFont", 9, "bold"))
        self._draw_tips(proj, view)                    # V3.68 FINGERTIP OVERLAY
        pl = self.overlay.get("plan")
        if pl:
            for key, col in (("grasp", "#ffeb3b"), ("release", "#76ff03")):
                if pl.get(key) is None:
                    continue
                uv = proj(pl[key])
                if uv:
                    u, v = uv
                    cv_.create_line(u - 7, v, u + 7, v, fill=col, width=2)
                    cv_.create_line(u, v - 7, u, v + 7, fill=col, width=2)

    def _draw_tips(self, proj, view=None):
        """V3.68 FINGERTIP OVERLAY: model fixed (F) / moving (M) fingertips for the current arm pose and the mount in
        the fields; compare with the real jaws in the image and tune 「偏转 °」 until they coincide"""
        cv_ = (view if view is not None else self).cv
        if not bool(self.v_tips.get()) or not getattr(self.jpanel, "model", None):
            return
        try:
            a = self.pipe.actual_arm_deg(self.jpanel.model)
            if not a:
                return
            import NERO_V368_Real_Task_Record as TR
            if getattr(self, "_fast", None) is None:
                import NERO_V362_Cup_Skills as CK
                self._fast = CK.FastArm()
            geo = self.geometry_cfg()
            st = self.grip.last if self.grip.connected else None
            fx, mv = TR.fingertip_points(self._fast.fk(np.radians(np.asarray(a, float))), geo,
                                         (st or {}).get("open_deg"))
        except Exception:
            return
        uf, um = proj(fx), proj(mv)
        if not uf or not um:
            return
        cv_.create_line(uf[0], uf[1], um[0], um[1], fill="#ffeb3b", width=2)
        for (u, v), col, t in ((uf, "#ff9800", "F 固定指"), (um, "#00e5ff", "M 动指")):
            cv_.create_oval(u - 5, v - 5, u + 5, v + 5, outline=col, width=2)
            cv_.create_text(u + 7, v + 7, text=t, fill=col, anchor="nw", font=("TkDefaultFont", 8, "bold"))

    def on_roll_sweep(self):
        """V3.68 ROLL SWEEP: plan the current cup pair for mount rolls -90..+90 deg (arm does not move)"""
        if self.busy():
            self._log("[WARN] [V3.68 REAL] 正在运行任务")
            return
        ycfg = self.yolo_cfg()
        bad = [b for b in self.preflight("plan", ycfg) if "关节反馈" in b or "YOLOE" in b or "主相机" in b or "标定" in b]
        if bad:
            self._log("[FAIL] [V3.68 ROLL SWEEP] 不能开始：" + "；".join(bad))
            return
        try:
            cfg = self.motion_cfg()
        except ValueError as exc:
            self._log(f"[FAIL] [V3.68 ROLL SWEEP] {exc}")
            return
        scene = self.v_task_scene.get() if hasattr(self, "v_task_scene") else "stack_cups"
        task = self.v_task.get().strip()
        if scene == "fill_egg_holder":
            source, target = parse_task_eggs(task)
        elif scene == "sort_items":
            source, target = ("item_1", "blue" if "blue" in task.lower() and "red" not in task.lower() else "red")
        else:
            source, target = parse_task_cups(task)
        knobs = self.knobs
        arm = PipelineArm(self.pipe, lambda: self.jpanel.model, log=self._log)
        io = RealIO(arm, None, lambda: camera_from_tab(self.cam_tab, yolo=ycfg), log=self._log, cfg=cfg,
                    motion_allowed=False)
        self.io = io

        def job():
            import NERO_V362_Cup_Skills as CK
            import NERO_V368_Real_Task_Record as TR
            sk = make_skills(io, knobs, self.skill)
            r = sk.run_tool("observe_scene", {})
            if not r.get("ok"):
                self._log(f"[FAIL] [V3.68 ROLL SWEEP] 识别杯子失败：{r.get('reason')} {r.get('error') or ''}")
                return
            s_, t_ = sk._cup(source), sk._cup(target)
            self._log(f"[INFO] [V3.68 ROLL SWEEP] {source} → {target}，偏转 −90…+90°，每个角度最多约 5 s")
            rows = TR.roll_sweep(knobs, (s_["rim"], s_["quat"], t_["rim"], t_["quat"]), io.current_q(), cfg,
                                 log=self._log, stop_fn=lambda: io.stop_ev.is_set())
            okr = [r_ for r_ in rows if r_["ok"]]
            if okr:
                b = max(okr, key=lambda r_: r_["margin"])
                good = ", ".join("{:+.0f}°".format(r_["roll"]) for r_ in okr)
                self._log(f"[OK] [V3.68 ROLL SWEEP] 可规划的偏转角：{good}"
                          f"；余量最大 {b['roll']:+.0f}°（{b['margin']}°）。当前填的 {cfg['roll_deg']:+.0f}°")
            else:
                self._log("[FAIL] [V3.68 ROLL SWEEP] 这组杯子位置在所有偏转角下都规划不到")
        self._start("偏转角扫描", job)

    def _draw_wrist(self, view=None):
        v_ = view if view is not None else self
        w = getattr(self.cam_tab, "wrist_src", None)
        if w is None or not w.running():
            return
        _r, _d, fid = w.frames()
        if fid == v_._shown[1]:
            return
        data = w.display_ppm("color", size=(self.DW, self.DH))
        if data is None:
            return
        v_.photo_w = self._photo(data)
        v_.cvw.delete("all")
        v_.cvw.create_image(0, 0, image=v_.photo_w, anchor="nw")
        v_.cvw.create_line(self.DW / 2 - 10, self.DH / 2, self.DW / 2 + 10, self.DH / 2, fill="#ff5252")
        v_.cvw.create_line(self.DW / 2, self.DH / 2 - 10, self.DW / 2, self.DH / 2 + 10, fill="#ff5252")
        v_._shown = (v_._shown[0], fid)

    def status_text(self):
        try:
            moveit = self.pipe.lamp("moveit") == "green" if hasattr(self.pipe, "lamp") else False
        except Exception:
            moveit = False
        src = getattr(self.cam_tab, "src", None)
        cam = bool(src is not None and src.running())
        calib = bool(getattr(self.cam_tab, "result", None) or getattr(self.cam_tab, "calib", None))
        w = getattr(self.cam_tab, "wrist_src", None)
        wrist = bool(w is not None and w.running())
        path = bool(getattr(self.pipe, "supports_joint_path", lambda: False)())
        ok = lambda b: "●" if b else "○"
        return (f"{ok(moveit)} 机械臂 MoveIt  {ok(path)} 关节路径执行  {ok(cam)} 主相机 D435i  {ok(calib)} 手眼标定  "
                f"{ok(wrist)} 腕部相机  {ok(self.grip.connected)} {self.GG.SHORT[self.GG.active_type()]} 夹爪"
                + ("   · 运行中…" if self.busy() else ""))

    # ---------------------------------------------------------------- gripper buttons
    def on_ports(self):
        self.port_box.configure(values=self.GR.STSBus.list_ports() + [self.GR.SIM_PORT])

    def _grip_cfg_from_ui(self):
        try:
            return {"port": self.v_port.get().strip(), "baud": int(self.v_baud.get()), "servo_id": int(self.v_sid.get()),
                    "open_sign": 1 if int(self.v_sign.get()) >= 0 else -1}
        except Exception as exc:
            raise ValueError(f"夹爪参数无效：{exc}")

    def on_grip_connect(self):
        if self.busy():
            return
        try:
            c = self._grip_cfg_from_ui()
        except ValueError as exc:
            self._log(f"[FAIL] [V3.65 GRIPPER] {exc}")
            return
        self._so101().cfg.update(c)

        d = self._collect_settings()               # Tk variables: read here, in the Tk thread

        def job():
            ok, msg = self._so101().connect(c["port"], c["baud"], c["servo_id"])
            self._log(f"{'[OK]' if ok else '[FAIL]'} [V3.65 GRIPPER] 连接 {msg}")
            if ok:
                self.st = d
                save_settings(d, self.settings_path)
                self._grip_text()
        self._start("夹爪连接", job)

    # ---------------------------------------------------------------- V4.8 gripper switch
    def _so101(self):
        """the SO-101 device behind `grip` (the proxy's SO-101, or `grip` itself when it was replaced, e.g. by a test)"""
        g = self.grip
        return g.devices["so101"] if isinstance(g, self.GG.GripperProxy) else g

    def _show_gripper_rows(self):
        agx = self.GG.is_agx()
        for r in self.so101_rows:
            r.pack_forget()
        self.agx_row.pack_forget()
        if agx:
            self.agx_row.pack(fill="x", padx=4, pady=2, before=self.lbl_grip.holder)
        else:
            for r in self.so101_rows:
                r.pack(fill="x", padx=4, pady=2, before=self.lbl_grip.holder)
        self.grip_frame.configure(text="夹爪 · NERO 原装 AgxGripper（pyAgxArm · CAN）" if agx else
                                  "夹爪 · SO-101（STS3215 舵机 · 180° = 夹紧，正角度 = 张开）")
        self.v_grip_type.set(self.GG.CHOICE_LABELS[self.GG.current_choice()])

    def on_agx_speed(self):
        v = self.GG.parse_speed(self.v_agx_speed.get())
        if v is None:
            self.v_agx_speed.set(self.GG.speed_text())
            return
        v = self.GG.set_speed_pct(v)
        self.v_agx_speed.set(self.GG.speed_text(v))
        self._log(f"[OK] [V4.8.2 GRIPPER] 夹爪开合速度 = {v:.0f}%（实机NERO调试 / 任务同一个设置）")

    def on_gripper_type(self):
        want = self.GG.choice_from_label(self.v_grip_type.get())        # V4.8.4: + NERO 原装夹爪-Softfin
        if want is None or want == self.GG.current_choice():
            return
        r = self.GG.set_choice(want)
        if not r.get("ok"):
            self._log(f"[WARN] [V4.8 GRIPPER] {r.get('error')}")
            self.v_grip_type.set(self.GG.CHOICE_LABELS[self.GG.current_choice()])
            return
        self._log(f"[OK] [V4.8 GRIPPER] 夹爪切换为 {self.GG.CHOICE_LABELS[want]}。接下来：" + "；".join(
            f"{i + 1}. {t}" for i, t in enumerate(r.get("todo") or [])))

    def _on_gripper_switched(self):
        if hasattr(self, "so101_rows"):
            self._show_gripper_rows()
            self.v_grip.set("夹爪未连接" if not self.grip.connected else self.v_grip.get())

    def on_grip_disconnect(self):
        self.grip.disconnect()
        self.v_grip.set("夹爪未连接")

    def _grip_text(self):
        st = self.grip.status() if self.grip.connected else None
        if st is None:
            self._ui(lambda: self.v_grip.set("夹爪无读数"))
            return
        if self.GG.is_agx():                                           # V4.8
            t = (f"NERO 原装夹爪 · 开口 {st['gap_mm']:.1f} mm（行程 0–{st['stroke_mm']:.0f}）· 力 {st['force']:.2f} · "
                 f"{'已使能' if st['enabled'] else '未使能'} · {'已归零' if st['homed'] else '未归零'}"
                 + (f" · ⚠ {'/'.join(st['faults'])}" if st["faults"] else "") + (" · 夹持中" if self.grip.held else ""))
            self._ui(lambda: self.v_grip.set(t))
            return
        t = (f"张开 {st['open_deg']:+.1f}°（舵机 {st['servo_deg']:.1f}°）· 指尖缝 {st['gap_mm']:.1f} mm · 负载 "
             f"{st['load_pct']:.0f}% · 电流 {st['current_ma']:.0f} mA · {st['voltage_v']:.1f} V · {st['temp_c']} °C · "
             f"扭矩上限 {st['torque_limit_pct']:.0f}%" + (f" · ⚠ {'/'.join(st['errors'])}" if st["errors"] else "")
             + (" · 夹持中" if self.grip.held else "")
             + (f" · 碰合角 {self.grip.cfg['touch_deg']:+.2f}°（已空夹标定）" if self.grip.cfg.get("touch_calibrated")
                else " · 未做空夹标定"))
        self._ui(lambda: self.v_grip.set(t))

    def on_grip(self, what, val):
        if self.busy():
            self._log("[WARN] [V3.65 GRIPPER] 正在运行任务")
            return
        if not self.grip.connected:
            self._log("[WARN] [V3.65 GRIPPER] 先连接夹爪")
            return
        tq = self.v_tq.get().strip()
        knobs = getattr(self, "knobs", None) or {"cup_clamp_force_n": 5.0}

        def job():
            if what == "agx_connect":                 # V4.8
                ok, msg = self.grip.devices["agx_gripper"].connect()
                r = {"ok": ok, "msg": msg}
            elif what == "deg":
                r = self.grip.open_deg(val)
            elif what == "gap":
                r = self.grip.open_gap(val)
            elif what == "clamp":
                if self.GG.is_agx():                       # V4.8: force setting from the skill's clamp force
                    r = self.grip.clamp(force=self.GG.force_level(float(knobs["cup_clamp_force_n"])))
                else:
                    pct = float(tq) if tq else self.GR.clamp_torque_pct(knobs["cup_clamp_force_n"], self._so101().cfg)
                    r = self.grip.clamp(pct)
            elif what == "touch":                     # V3.67 EMPTY-CLAMP CALIBRATION
                r = self.grip.calibrate_touch()
                if r.get("ok"):
                    self.st = dict(self.st, gripper=dict(self.st.get("gripper") or {},
                                                        touch_deg=self._so101().cfg["touch_deg"], touch_calibrated=True))
                    save_settings(self.st, self.settings_path)
            else:
                r = {"ok": bool(self.grip.relax()[0])}
            self._log(f"{'[OK]' if r.get('ok') else '[WARN]'} [V3.65 GRIPPER] {what}: "
                      + json.dumps({k: v for k, v in r.items() if k != 'ok'}, ensure_ascii=False))
            self._grip_text()
        self._start(f"夹爪 {what}", job)

    # ---------------------------------------------------------------- run
    def _save(self):
        """Tk thread only (reads Tk variables)"""
        self.st = self._collect_settings()
        save_settings(self.st, self.settings_path)

    def _collect_settings(self):
        d = dict(self.st)
        d["gripper"] = {k: self._so101().cfg[k] for k in ("port", "baud", "servo_id", "open_sign", "touch_deg",
                                                      "touch_calibrated")}
        try:
            d["geometry"] = self.geometry_cfg()                       # V3.67
        except ValueError:
            pass
        try:
            d["motion"] = {"joint_vmax_deg_s": float(self.v_jv.get()), "line_vmax_mm_s": float(self.v_lv.get()),
                           "clamp_torque_pct": float(self.v_tq.get()) if self.v_tq.get().strip() else None}
        except ValueError:
            pass
        d.update(provider=next((k for k, v in self.provs.items() if v == self.v_prov.get()), "openai"),
                 model=self.v_model.get().strip(), effort=self.v_effort.get(), task=self.v_task.get().strip(),
                 use_llm=bool(self.v_use_llm.get()), cup_prompt=self.v_cup_prompt.get().strip() or "cup",
                 show_tips=bool(self.v_tips.get()), speed_mult=self.v_speed.get(),
                 try_harder=bool(self.v_try_harder.get()) if hasattr(self, "v_try_harder") else False,
                 record_video=bool(self.v_video.get()), vision_review=bool(self.v_vision.get()),
                 task_scene=(self.v_task_scene.get() if hasattr(self, "v_task_scene") else "stack_cups"))
        try:
            d["max_steps"] = int(self.v_steps.get())
        except ValueError:
            pass
        return d

    def _start(self, name, fn):
        if self.busy():
            self._log(f"[WARN] [V3.65 REAL] 正在运行：{name} 未开始")
            return False

        def wrap():
            try:
                fn()
            except StopRequested:
                self._log("[WARN] [V3.65 REAL] 已停止")
            except Exception as exc:
                self._log(f"[FAIL] [V3.65 REAL] {name}: {exc}")
        self.worker = threading.Thread(target=wrap, daemon=True, name=f"v365_{name}")
        self.worker.start()
        return True

    def motion_cfg(self):
        try:
            jv, lv = float(self.v_jv.get()), float(self.v_lv.get())
            tq = float(self.v_tq.get()) if self.v_tq.get().strip() else None
        except ValueError:
            raise ValueError("速度 / 扭矩请填数字")
        if not (1.0 <= jv <= 30.0) or not (5.0 <= lv <= 50.0) or (tq is not None and not (5.0 <= tq <= 80.0)):
            raise ValueError("关节速度 1–30 °/s，直线速度 5–50 mm/s，扭矩 5–80 %")
        return dict({"joint_vmax_deg_s": jv, "line_vmax_mm_s": lv, "clamp_torque_pct": tq}, **self.geometry_cfg())

    def geometry_cfg(self):
        """V3.67 REAL GRIPPER GEOMETRY + SAFETY from the fields (Tk thread) -> dict, ValueError when out of range"""
        try:
            c = {"clearance_mm": float(self.v_clear.get()), "align_rotate_mm": float(self.v_align.get()),
                 "descent_stop_mm": float(self.v_stop.get()) if self.v_stop.get().strip() else None,
                 "seat_mm": float(self.v_seat.get()), "ring_mm": float(self.v_ring.get()),
                 "roll_deg": float(self.v_roll.get()), "tip_corr_mm": list(self.tip_corr), "mount_rev": MOUNT_REV,
                 "v391_roll_checked": True,
                 "nested_dz_mm": (float(self.v_nested.get()) if hasattr(self, "v_nested") and self.v_nested.get().strip()
                                  else None)}
        except ValueError:
            raise ValueError("夹爪几何 / 安全参数请填数字")
        if not (2.0 <= c["clearance_mm"] <= 15.0):
            raise ValueError("固定指离杯壁 2–15 mm")
        if not (0.0 <= c["align_rotate_mm"] <= 120.0):
            raise ValueError("对准高度 0–120 mm（0 = 不单独转腕）")
        if c["descent_stop_mm"] is not None and not (3.0 <= c["descent_stop_mm"] <= 40.0):
            raise ValueError("两段下探停点 3–40 mm（或留空）")
        if c["nested_dz_mm"] is not None and not (3.0 <= c["nested_dz_mm"] <= 40.0):
            raise ValueError("实测套叠增量 3–40 mm（或留空）")
        for k_, (lo, hi) in MOUNT_LIMITS.items():
            if not (lo <= c[k_] <= hi):
                raise ValueError(f"{k_} 超出 {lo}–{hi}")
        return c

    def on_tip_from_touch(self):
        """V3.67: Camera tab 4-pose touch calibration done with the FIXED-jaw fingertip -> fingertip correction"""
        tc = getattr(self.cam_tab, "tcp_calib", None)
        p = (tc or {}).get("tcp_in_flange")
        if not p or len(p) != 3:
            self._log("[WARN] [V3.67 REAL] 没有碰点标定结果：Camera调试 → TCP 碰点标定，用 SO-101 固定指的指尖去碰同一个点（≥ 4 个姿态）")
            return
        try:
            cfg = self.geometry_cfg()
        except ValueError as exc:
            self._log(f"[FAIL] [V3.67 REAL] {exc}")
            return
        corr, raw = tip_corr_from_touch(p, cfg)
        if corr is None:
            self._log(f"[FAIL] [V3.67 REAL] 碰点结果与模型指尖差 {raw} mm（> 25 mm）：标定时碰的不是固定指尖？或安装参数填错")
            return
        self.tip_corr = corr
        self._log(f"[OK] [V3.67 REAL] 指尖修正（夹爪坐标系）= {corr} mm，来自碰点标定 {[round(v * 1000, 1) for v in p]} mm")
        self.refresh_skill()

    def on_tip_clear(self):
        self.tip_corr = [0.0, 0.0, 0.0]
        self.refresh_skill()

    def yolo_cfg(self):
        """V3.66 REAL CUP YOLOE PERCEPTION: the Camera tab's YOLOE settings (Tk thread)"""
        import NERO_V366_Real_Cup_Yolo as YC
        # V3.68 FAST PERCEPTION: the task's own detector instance (same class / model / confidence as the Camera tab)
        # so a different prompt used in the Camera tab does not force a model reload before each cup perception
        import NERO_V347_Yolo_Perception as YP
        cd = getattr(self.cam_tab, "det_yolo", None)
        if isinstance(cd, YP.YoloEDetector):
            if getattr(self, "_det_own", None) is None:
                self._det_own = YP.YoloEDetector(log=self._log)
                self._det_own.device = yolo_device(self._log)        # V3.69 YOLOE DEVICE
            det = self._det_own
        else:
            det = cd
        cfg = YC.yolo_cfg_from_tab(self.cam_tab, self.v_cup_prompt.get().strip() or YC.DEFAULT_PROMPT, detector=det)
        self.v_yolo.set(YC.describe_cfg(cfg))
        return cfg

    def preflight(self, mode, ycfg=None):
        """-> list of blocking problems for a run mode"""
        bad = []
        if ycfg is not None and ycfg.get("error"):
            bad.append(f"YOLOE 不可用：{ycfg['error']}")
        src = getattr(self.cam_tab, "src", None)
        if src is None or not src.running():
            bad.append("主相机 D435i 没有连接")
        if not (getattr(self.cam_tab, "result", None) or getattr(self.cam_tab, "calib", None)):
            bad.append("没有主相机手眼标定")
        if not getattr(self.jpanel, "model", None) or self.pipe.actual_arm_deg(self.jpanel.model) is None:
            bad.append("没有机械臂关节反馈（实机 NERO 调试 → 步骤 5/6）")
        if mode in ("hover", "execute"):
            if self.pipe.lamp("moveit") != "green":
                bad.append("MoveIt 没有就绪（步骤 6）")
            if getattr(self.pipe, "teach_mode", False):
                bad.append("NERO 在示教模式")
            if self.pipe.move_busy():
                bad.append("另一个运动正在执行")
            w = getattr(self.cam_tab, "worker", None)
            if w is not None and w.is_alive():
                bad.append("Camera调试 页正在执行操作")
        if mode == "execute" and not self.grip.connected:
            bad.append(f"{self.GG.SHORT[self.GG.active_type()]} 夹爪没有连接"
                       + ("（实机NERO调试 → 夹爪 → 连接）" if self.GG.is_agx() else ""))
        scene = self.v_task_scene.get() if hasattr(self, "v_task_scene") else "stack_cups"
        if mode == "execute" and self.GG.is_agx() and self.grip.connected:          # V4.8.2: gripper faults block
            st = self.grip.last or {}
            if st.get("faults"):
                bad.append("NERO 原装夹爪有故障：" + "、".join(st["faults"]) + "（实机NERO调试 → 夹爪 → 清除故障）")
        if mode in ("hover", "execute") and self.GG.is_agx() and scene == "sort_items":
            bad.append("③ 物品分类（红框 / 蓝框）的实机流程还是 SO-101 的：原装夹爪请用 ④ 桌面整理 tidy_desk（V4.8.3），"
                       "或切回 SO-101")
        if mode in ("hover", "execute") and scene == "tidy_desk" and not self.GG.is_agx():     # V4.8.3
            bad.append("④ 桌面整理是按 NERO 原装夹爪做的：请先在夹爪类型里选 NERO 原装夹爪")
        return bad

    def on_perceive(self):
        self._run_mode("plan", perceive_only=True)

    def on_run(self):
        self._run_mode(self.v_mode.get())

    def on_stop(self):
        if self.io is not None:
            self.io.stop_ev.set()
        if self.agent is not None:
            try:
                self.agent._stop_event.set()
            except Exception:
                pass
        try:
            if self.pipe.move_busy():
                self.pipe.cancel_move()
        except Exception:
            pass
        self._log("[WARN] [V3.65 REAL] 停止：当前运动已取消，规划 / LLM 等待也立即中断，任务结束（紧急情况请按急停）")

    def preflight_warnings(self, mode):
        """V4.8.2: things that do not block but the user should know before a run (new gripper / new room)"""
        w = []
        try:
            import NERO_V379_Camera_Lab as CL
            L = getattr(CL, "LAST_LIGHTING", {}) or {}
            if L.get("bad"):
                w.append(f"主相机光照和保存参数时不同（亮度 {L['ref_mean']:.0f} → {L['mean']:.0f}，{L['change_pct']:+d} %）："
                         "鸡蛋 / 杯子可能认不出来 → Camera调试 → 相机信息 → 相机高级测试 → ① 相机参数 → 一键调参")
        except Exception:
            pass
        if self.GG.is_agx() and mode in ("hover", "execute"):
            c = self.GG.load_cfg()
            if not c.get("zero"):
                w.append("NERO 原装夹爪还没在这个版本文件夹里做过「校正归零」：开口读数可能不准（实机NERO调试 → 夹爪 → ①）")
            st = self.grip.last or {}
            if st and not st.get("homed", True):
                w.append("夹爪报告「未归零」")
            try:
                import NERO_V4613_Tool_Collision as TC
                T, _src = TC.find_handeye()
                if T is None:
                    w.append("没有腕部手眼标定：碰撞检查里没有相机支架 → 先做腕部手眼标定")
            except Exception:
                pass
            w.append(f"夹爪开合速度 {self.GG.speed_text()}（实机NERO调试 → 夹爪 / 本页夹爪区可改）")
        return w

    def _run_mode(self, mode, perceive_only=False):
        if self.busy():
            self._log("[WARN] [V3.65 REAL] 上一个任务还在运行")
            return
        ycfg = self.yolo_cfg()
        bad = self.preflight(mode, ycfg)
        if bad:
            self._log("[FAIL] [V3.65 REAL] 不能开始：" + "；".join(bad))
            return
        for t in self.preflight_warnings(mode):
            self._log(f"[{'INFO' if t.startswith('夹爪开合速度') else 'WARN'}] [V4.8.2 REAL] {t}")
        for ft in (ycfg or {}).get("missing_models") or []:              # V4.8.4
            self._log(f"[WARN] [V4.8.4 YOLO] Camera调试 选了精调模型 {ft}，但哪个模型文件夹里都找不到这个文件 → "
                      "这次只用原模型识别（鸡蛋 / 蛋托可能认不出来）。在 ~/Downloads/objectmodels/finetuned/ 下放回，"
                      "或在 Camera调试 → 视觉定位 改模型文件夹")
        try:
            mc = self.motion_cfg()
            steps = int(self.v_steps.get())
        except ValueError as exc:
            self._log(f"[FAIL] [V3.65 REAL] {exc}")
            return
        sc_now = self.v_task_scene.get() if hasattr(self, "v_task_scene") else ""
        if sc_now == "general_pick_place" and steps < 40:                # V4.13 (stand-in: egg -> cup took ~50 calls)
            self._log(f"[INFO] [V4.13 H1 V1] 工具步数上限现在是 {steps}：原装手指粗，放进杯子 / 碗常要多试几组放置参数，"
                      "替身测试里鸡蛋 → 杯子用了约 50 次工具调用；步数用完任务会停止。需要的话把「步数」调到 60")
        mult = float(str(self.v_speed.get() or "1X").rstrip("Xx") or 1)      # V3.69 SPEED MULTIPLIER
        mc, speed_desc = apply_speed(mc, mult)
        record_video = bool(self.v_video.get())
        try_harder = bool(self.v_try_harder.get())          # V4.6.8 (read in the Tk thread)
        self._save()
        self.refresh_skill()
        scene = self.v_task_scene.get() if hasattr(self, "v_task_scene") else "stack_cups"
        task = self.v_task.get().strip()
        if scene == "fill_egg_holder":
            source, target = parse_task_eggs(task)
        elif scene == "sort_items":
            source, target = ("item_1", "blue" if "blue" in task.lower() and "red" not in task.lower() else "red")
        elif scene == "tidy_desk":                          # V4.8.3: the intent layer reads the whole sentence
            source, target = ("桌面", "容器")
        elif scene == "general_pick_place":                 # V4.8.9: LLM plans every chunk dynamically
            source, target = ("source", "target")
        else:
            source, target = parse_task_cups(task)
        use_llm = (True if scene == "general_pick_place" else bool(self.v_use_llm.get()) and mode == "execute")
        # V4.6.10: egg / sort tasks always run the fixed flow (run_execute); V4.8.9: general_pick_place uses LLM
        llm_drives = use_llm and scene not in ("fill_egg_holder", "sort_items", "tidy_desk")
        mode_tag = (" (LLM)" if llm_drives else
                    (" (固定流程" + (" + Try harder" if try_harder else "") + ")") if mode == "execute" else "")
        tidy_llm = bool(self.v_use_llm.get())               # V4.8.3: the intent layer may ask the LLM in every mode
        if scene == "tidy_desk":
            self._log("[INFO] [V4.8.3 TIDY] 意图理解：" + ("LLM（失败时用离线规则）" if tidy_llm else "离线规则（没勾 LLM）")
                      + " · 动作用固定的抓放技能")
        elif use_llm and not llm_drives:
            self._log("[INFO] [V4.6.10] 鸡蛋 / 分拣任务用固定流程（勾选的 LLM Agent 只用于叠杯子任务）")
        llm = {"provider": next((k for k, v in self.provs.items() if v == self.v_prov.get()), "openai"),
               "model": self.v_model.get().strip(), "api_key": self.v_key.get().strip(),
               "reasoning_effort": self.v_effort.get(), "max_tool_steps": steps, "task": task}
        knobs, skill = self.knobs, self.skill
        ycfg_text = self.v_yolo.get()
        try:
            note = self.cam_tab._calib_note() if hasattr(self.cam_tab, "_calib_note") else None
        except Exception:
            note = None
        arm = PipelineArm(self.pipe, lambda: self.jpanel.model, log=self._log)
        io = RealIO(arm, self.grip if self.grip.connected else None, lambda: camera_from_tab(self.cam_tab, yolo=ycfg),
                    log=self._log, cfg=mc, motion_allowed=(mode != "plan"),
                    wrist_fn=lambda: wrist_from_tab(self.cam_tab))
        self.io = io
        if bool(self.v_vision.get()):                 # V3.74 LLM VISION REVIEW with the tab's provider / model / key
            import NERO_V374_Vision_Review as VR
            vcfg = {"provider": llm["provider"], "model": llm["model"], "api_key": llm["api_key"]}
            io.vision = VR.VisionReviewer(lambda c=vcfg: c, log=self._log,
                                          query=self.v_cup_prompt.get().strip() or "cup")
        # V3.71 LIVE OVERLAY: every perception of the task (observe / pick / place / verify) goes to the monitor at once
        io.on_perception = lambda res, io_=io: self._ui(lambda: self._apply_overlay(res, getattr(io_, "skills", None)))
        touch_ok = bool(self._so101().cfg.get("touch_calibrated")) or self.GG.is_agx()
        geo = {k: mc.get(k) for k in ("roll_deg", "clearance_mm", "seat_mm", "ring_mm")}
        if self.GG.is_agx():                                           # V4.8.1
            import NERO_V481_Agx_Geom as AG
            z = self.GG.load_cfg().get("zero")
            grip_txt = (f"NERO 原装夹爪{'-Softfin' if AG.variant() == 'softfin' else ''} · 指尖在法兰外 "
                        f"{AG.tip_from_flange_mm():.0f} mm · 校正归零 "
                        f"{'已做' if z else '未做'}")
        else:
            grip_txt = (f"SO-101 偏转 {geo['roll_deg']:+.0f}° · 离杯壁 {geo['clearance_mm']:.0f} mm · "
                        f"空夹标定 {'已做' if touch_ok else '未做'}")
        setup = (f"skill [{skill.get('code')}] · {grip_txt} · 关节 {mc['joint_vmax_deg_s']} °/s · 直线 "
                 f"{mc['line_vmax_mm_s']} mm/s（{mult:g}X）· " + (f"LLM {llm['model']}" if use_llm else "固定流程"))

        def snap():
            src = getattr(self.cam_tab, "src", None)
            w = getattr(self.cam_tab, "wrist_src", None)
            m = src.frames()[0] if src is not None and src.running() else None
            wr = w.frames()[0] if w is not None and w.running() else None
            return (m, wr)

        def job(scene=scene):
            import NERO_V368_Real_Task_Record as TR
            t0 = time.time()
            self._log(f"[INFO] [V3.66 REAL CUP YOLOE] {ycfg_text}")
            if note:
                self._log(f"[WARN] [V3.65 REAL] 手眼标定：{note}")
            self._log(f"[V3.65 REAL CUP TASK] mode={mode} | {source} -> {target} | skill [{skill.get('code')}] | "
                      f"gripper {io.prof.label} | joint {mc['joint_vmax_deg_s']} deg/s · line {mc['line_vmax_mm_s']} mm/s")
            if not perceive_only:
                try:
                    if hasattr(self.pipe, "ensure_curobo_server"):
                        self.pipe.ensure_curobo_server(wait_s=15.0)
                except Exception:
                    pass
                self._log(f"[INFO] [V3.69 REAL] 速度 {speed_desc}")
            if perceive_only:
                if scene == "fill_egg_holder":
                    res = io.perceive_eggs("识别鸡蛋与蛋托")
                elif scene in ("sort_items", "tidy_desk"):     # V4.8.3: the tidy desk uses the same YOLOE items
                    res = io.perceive_sort_items("识别分类物品")
                elif scene == "general_pick_place":
                    pr = [s.strip() for s in (self.v_cup_prompt.get() or "").split(",") if s.strip()] or ["object"]
                    res = io.perceive_general("通用视觉识别", prompts=pr)
                else:
                    res = io.perceive("识别杯子")
                self.last_table_offset_mm = io.table_offset_mm
                self._set_overlay(res, None)
                return
            if mode == "execute" and not touch_ok:
                self._log("[WARN] [V3.68 REAL] 还没做「空夹标定」：空夹会被当成夹住（停在碰合点也算夹住），请先标定")
            if mode != "plan":
                text = (f"档位 {'② 悬停预演' if mode == 'hover' else '③ 实机执行'}：{source} → {target}\n"
                        f"速度 {speed_desc}\n"
                        + ("⚠ 高速档：先在 ② 里用同样速度试过再跑 ③；急停在手边。\n" if mult >= 3 else "")
                        + ("机械臂到源杯上方约 5 cm、升高、转腕、到目标杯上方，再回起点；不下探、不合夹爪。"
                           if mode == "hover" else
                           "机械臂会下探捏住杯沿、抬起、放进另一只杯子（夹爪会夹紧）。请先跑过 ② 悬停预演。")
                        + (f"\n⚠ 上次识别的桌面和安全区设定差 {self.last_table_offset_mm:+.0f} mm：手眼标定可能偏了，"
                           "抓取高度会偏同样多（V3.74）" if abs(getattr(self, "last_table_offset_mm", 0) or 0) > 10 else "")
                        + "\n确认周围无人、急停在手边？")
                if scene == "tidy_desk":                    # V4.8.3 TIDY DESK
                    text = (f"档位 {'② 悬停预演' if mode == 'hover' else '③ 实机执行'}：桌面整理「{task}」\n速度 {speed_desc}\n"
                            "先识别桌面、理解你的话，弹出整理预览（可改、会提问），你点「开始整理」后才动。\n"
                            + ("② 只到每件要收的物品上方约 8 cm，不下探、不合夹爪，然后回起点。" if mode == "hover" else
                               "③ 会逐件抓起、放进容器，最后检查桌面并汇报。请先跑过 ② 悬停预演。")
                            + "\n容器要放在 tidy_layout.json 写的位置（相机不识别容器）。\n确认周围无人、急停在手边？")
                if not self.ask("NERO 实机桌面整理" if scene == "tidy_desk" else "NERO 实机叠杯子", text):
                    self._log("[INFO] [V3.65 REAL] 已取消")
                    return
            rec = None
            try:                                       # V3.68 REAL TASK RECORD
                rec = TR.TaskRecorder(task if mode == "execute" else f"{source} into {target}", mode, snap_fn=snap,
                                      log=self._log, meta={"setup": setup, "source": source, "target": target})
            except Exception as exc:
                self._log(f"[WARN] [V3.68 TASK RECORD] 记录文件夹建不了：{exc}")
            out, err = {"ok": False}, None
            io.topview_dir = rec.folder if rec is not None else None      # V4.13.2 TOP VIEW per look
            vid = None
            if rec is not None and record_video:          # V3.69 TASK VIDEO
                try:
                    vid = TR.TaskVideo(rec, snap, perception_fn=lambda: getattr(io, "last_perception", None),
                                       log=self._log)
                    vid.start()
                except Exception as exc:
                    self._log(f"[WARN] [V3.69 TASK VIDEO] 录像没开始：{exc}")
                    vid = None
            try:
                if scene == "tidy_desk":                    # V4.8.3 TIDY DESK: intent -> preview -> plan / hover / run
                    out = self._run_tidy(io, task, mode, llm if tidy_llm else None)
                elif scene == "general_pick_place":         # V4.8.9 GENERAL PICK&PLACE: LLM orchestrates chunks
                    import NERO_V2_7_1_Agent as AG
                    import NERO_V489_General_Pick_Place as GPP
                    agent = AG.NeroLLMAgent(emit=self._log, tool_runner=None)
                    agent.provider = llm["provider"]
                    self.agent = agent
                    # V4.13 SIM2REAL: the real arm runs H1 V1 (the 7 pick-and-place tools + the two V2 checks)
                    out = GPP.run_general_pick_place(io, task, mode=mode, agent=agent, llm_cfg=llm, recorder=rec,
                                                     profile="V1")
                elif mode == "plan":
                    out = run_plan_preview(io, source, target, knobs, skill, recorder=rec, scene=scene)
                elif mode == "hover":
                    out = run_hover(io, source, target, knobs, skill, recorder=rec, scene=scene)
                else:
                    agent = None
                    if use_llm:
                        import NERO_V2_7_1_Agent as AG
                        agent = AG.NeroLLMAgent(emit=self._log, tool_runner=None)
                        agent.provider = llm["provider"]
                        self.agent = agent
                    fill_all = scene == "fill_egg_holder" and is_fill_all_task(task)   # V4.6.8 FILL CARTON
                    if try_harder or fill_all:              # V4.6.9: the right words for every scene
                        what = ("连续放满蛋托（每轮重新识别）" if fill_all else "单个鸡蛋") if scene == "fill_egg_holder" else \
                            ("LLM Agent（失败时推它换策略）" if agent is not None else "固定流程")
                        self._log(f"[INFO] [V4.6.9] Try harder {'开' if try_harder else '关'} · {what}")
                    out = run_execute(io, source, target, knobs, skill, agent=agent, llm_cfg=llm, recorder=rec, scene=scene,
                                      try_harder=try_harder, fill_all=fill_all)
            except Exception as exc:
                err = exc
            finally:
                if vid is not None:
                    vid.stop()
            failed = None
            for r in out.get("results") or []:
                if not r.get("ok") and r.get("reason") != "ALREADY_STACKED":
                    failed = r
                    self._log(f"[FAIL] [V3.65 REAL CUP TASK] {r.get('tool')}: {r.get('reason')} "
                              f"{(r.get('error') or json.dumps(r.get('physical_verification') or {}, ensure_ascii=False))[:300]}")
                    break
            if not out.get("ok"):                     # V3.67 FAILURE SNAPSHOT
                io.save_snapshot(f"failed_{(failed or {}).get('tool') or mode}_{(failed or {}).get('reason') or ''}")
            sk = out.get("skills")
            self.skills = sk
            if io.table_offset_mm is not None:            # V3.74 TABLE OFFSET CHECK (shown before the next ② / ③)
                self.last_table_offset_mm = io.table_offset_mm
            if sk is not None:
                self._set_overlay(getattr(io, "last_perception", None), sk.plan, sk)
            # V3.68 REAL TASK RECORD: end-of-task summary (egg-task style)
            per = getattr(io, "last_perception", None) or {}
            cups_txt = " · ".join(f"{e.get('det_id')} {e.get('kind')}@({e['base_xyz_m'][0]:+.3f},{e['base_xyz_m'][1]:+.3f})"
                                  + (f" h{e['height_mm']:.0f}" if e.get("height_mm") else "")
                                  for e in per.get("cups") or [])
            pt = list(getattr(io, "perc_times", []) or [])
            ml = list(getattr(io, "motion_log", []) or [])
            stats = {"n_perc": len(pt), "perc_avg_s": (sum(pt) / len(pt)) if pt else 0.0, "n_motion": len(ml),
                     "motion_s": sum(float(m.get("elapsed_s") or 0) for m in ml)}
            steps_ = list(rec.steps) if rec is not None else []
            if mode == "hover":
                for i, st_ in enumerate(out.get("steps") or []):
                    steps_.append({"n": len(steps_) + 1, "tool": f"hover: {st_[0]}", "args": {}, "ok": st_[1],
                                   "reason": st_[3], "dt_s": 0.0, "details": [] if st_[2] is None else
                                   [f"TCP error {st_[2]} mm"]})
            final = out.get("final")
            if err is not None:
                final = f"{type(err).__name__}: {err}"
            text_, ok_ = TR.task_summary(task if mode == "execute" else f"{source} into {target}",
                                         mode + mode_tag, steps_, bool(out.get("ok")),
                                         time.time() - t0, setup=setup, cups=cups_txt, folder=rec.folder if rec else None,
                                         final_text=final if isinstance(final, str) else None, stats=stats)
            self._log(text_)
            if rec is not None:
                rec.finish(text_, ok_)
            self._log(f"{'[OK]' if out.get('ok') else '[FAIL]'} [V3.65 REAL CUP TASK] mode={mode} finished in "
                      f"{time.time() - t0:.0f} s")
            if err is not None:
                raise err
        self._start(f"实机叠杯子 {mode}", job)

    def _run_tidy(self, io, task, mode, llm):
        """V4.8.3 TIDY DESK on the real robot (worker thread): the preview dialog runs on the Tk thread"""
        import threading as _th
        import NERO_V483_Tidy as TD

        def ask_preview(plan, desk):
            ev, box = _th.Event(), {}

            def show():
                try:
                    box["r"] = TD.TidyPreviewDialog(self.tk._default_root, plan, desk).show()
                except Exception as exc:
                    box["e"] = exc
                finally:
                    ev.set()
            self._ui(show)
            while not ev.wait(0.2):
                if io.stop_ev.is_set():
                    return None
            if "e" in box:
                raise box["e"]
            return box.get("r")
        return TD.run_real_tidy(io, task, mode, llm, ask_preview, log=self._log)

    def _apply_overlay(self, res, sk):
        """V3.71 LIVE OVERLAY (Tk thread): contours + labels of this perception, cup names from the skill"""
        self._set_overlay(res, getattr(sk, "plan", None) if sk is not None else None, sk, now=True)

    def _set_overlay(self, res, plan, sk=None, now=False):
        cups = []
        named = {}
        if sk is not None and getattr(sk, "cam", None):          # the skill's own cup names (tracking)
            for n, e in sk.cam.items():
                named[n] = {"rim_xyz_m": [float(v) for v in e["rim"]], "kind": e.get("in_stack") or "cup"}
        if named:
            cups = sorted(named.items())
        elif res:
            for i, c in enumerate(sorted(res.get("cups") or [], key=lambda c_: c_["base_xyz_m"][1])):
                cups.append((f"cup_{i + 1}" if len(res.get("cups") or []) == 2 else f"#{i + 1}", c))
        pl = None
        if plan and plan.get("_wps"):           # V4.13: H1 grasp plans have no release point (and place plans no grasp)
            pl = {k: plan["_wps"][k][0] for k in ("grasp", "release") if k in plan["_wps"]} or None
        dets = overlay_dets(res)
        t_ = time.time()                               # V3.71 LIVE OVERLAY: age of the perception on the monitor
        if now:
            self.overlay.update(cups=cups, plan=pl, dets=dets, t=t_)
        else:
            self._ui(lambda: self.overlay.update(cups=cups, plan=pl, dets=dets, t=t_))

    def copy_log(self):
        try:
            t = self.txt.get("1.0", "end")
            self.txt.clipboard_clear()
            self.txt.clipboard_append(t)
            self._log("[OK] [V4.6.2 UI] 日志已复制到剪贴板")
        except Exception:
            pass

    def clear_log(self):
        """V4.13.2 CLEAR LOG: empty this page's log box (the task records and logs/ files keep everything)"""
        try:
            st = str(self.txt.cget("state"))
            self.txt.configure(state="normal")
            self.txt.delete("1.0", "end")
            self.txt.configure(state=st)
        except Exception:
            pass

    def shutdown(self):
        self.on_stop()
        try:
            self.grip.disconnect()
        except Exception:
            pass
