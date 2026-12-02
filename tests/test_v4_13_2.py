#!/usr/bin/env python3
"""NERO V4.13.2 offline tests (user 2026-12-02: three real runs - the legacy cup stack took eggs for cups, "planned
forever" (19 identical failures) and reported false CUP_MOVED_BEFORE_CONTACT; H1 general pick & place listed 11
unidentified objects, a 423 mm phantom next to the cup blocked most grasps, ~40 preview_grasp calls used the step
budget, and the cup held at its 2 mm wall was let go in the air (OBJECT_NOT_LIFTED); plus 「LLM source / 模型在实机页
不能选、不能刷新」 and 「copy log 旁边加 clear log」).

A1 YOLOE cup name filter: egg / bottle / egg carton are not cups; cup / mug / the user's own cup query are; no name =
   old behaviour.
A2 cup tracking gate: the hidden source cup keeps its name (stale), a bottle-like detection 600 mm away and the other
   cup never take it; detection order does not matter (global nearest pairs); a gripper-occluded detection within
   40 mm is used for the hidden cup; a fresh whole-scene look may re-bind a cup that was pushed away.
A3 not-a-cup memory: an object the vision review called "not a cup" stays out of the cups in later frames.
A4 more than two cups at the first look -> TOO_MANY_CUPS with the list (no guessing).
A5 plan true reason: a search cut by the time budget -> PLAN_TIME_BUDGET (searched False, "not decided"), not
   GRASP_UNREACHABLE "(0 tried)"; a complete search -> GRASP_UNREACHABLE (searched True, all N tried).
A6 best-of stage budgets: "last" eating its whole share leaves narrow and wide their own time; both run; the reason
   is the complete wide search's; the IK solver use (cuRobo / FastIK, time) is logged.
A7 the same failed plan with the cups not moved: the third call answers at once (repeated_failures, distances from the
   base, which cup to move); Try harder stops pushing that plan.
B1 AgxGripper thin-wall hold: clamp at 1.79 mm (2 mm cup wall) and 1.4 mm after the lift = still held; ~0.2 mm =
   lost; wide clamp unchanged; held_min_gap 1.0 mm.
B2 execute_grasp_chunk: a "lost" reading after the lift is read again; when the fingers are still apart the object
   is lowered back to the grasp pose before opening (never let go in the air); fingers closed -> open where it is.
B3 real height map: unmasked points just outside the robot mask (arm leak), outside the fence, near the base are not
   obstacles; the same scene without them keeps the unidentified obstacle; named objects outside the fence are kept.
B4 footprint clip: a measured footprint far larger than the detection -> the extra cells become an unidentified
   obstacle (still in the map).
B5 H1 prompts: "cup_1, cup_2" -> "cup"; other objects far from the named ones are a count, specks not listed; width
   facts (narrowest width vs pad gap, rim wall estimate); calibration check in failure facts.
B6 preview budget: preview_grasp calls do not use the tool steps (35 previews with max 10 steps finish; their own
   allowance is max(40, 2 x steps)).
B7 calibration check: median over looks, warning once, never blocks; top view PNG per look in the task folder.
C1 real page LLM menu = the simulation's panel (all providers, per-provider models, refresh, keyring), Clear Log on
   every log; the refresh-models error path no longer raises NameError.
C2 versions.
"""
from __future__ import annotations

import inspect
import os
import sys
import tempfile
import threading
import time
import types
import unittest

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TESTS = os.path.dirname(os.path.realpath(__file__))
for p in (HERE, TESTS):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("NERO_CALIB_DIR", tempfile.mkdtemp(prefix="nero_v4132_calib_"))
os.environ.setdefault("NERO_V368_TASK_DIR", tempfile.mkdtemp(prefix="nero_v4132_task_"))


def _cup(x, y, h=110.0, kind="cup", **kw):
    d = {"kind": kind, "base_xyz_m": [x, y, 0.0], "height_mm": h, "tilt_deg": 0.0}
    d.update(kw)
    return d


class _Frames:
    def __init__(self, frames):
        self.frames = list(frames)
        self.tags = []

    def __call__(self, tag):
        self.tags.append(tag)
        f = self.frames.pop(0) if len(self.frames) > 1 else self.frames[0]
        return {"cups": list(f.get("cups", [])), "dets": list(f.get("dets", f.get("cups", [])))}


def _cup_skills(frames, logs):
    import NERO_V362_Cup_Skills as CK
    import NERO_V365_Real_Cup_Task as RT
    io = types.SimpleNamespace(pose_mode=lambda: "camera", emit=logs.append, gripper_profile=lambda: RT.real_profile(CK),
                               current_q=lambda: [0.0] * 7, perceive=_Frames(frames),
                               gripper_state=lambda: {"hold_active": False},
                               tcp_pose=lambda: ([-0.3, 0, 0.3], [0, 0, 0, 1]))
    return CK.CupSkills(io, *CK.cup_knobs()), io


class A_LegacyCups(unittest.TestCase):
    def test_a1_name_filter(self):
        import NERO_V366_Real_Cup_Yolo as YC
        for n, p, ok in (("cup", ["cup"], True), ("paper cup", ["cup"], True), ("mug", ["cup"], True),
                         ("glass", ["glass"], True), ("egg", ["cup", "egg"], False), ("bottle", ["cup"], False),
                         ("Egg carton", ["*"], False), (None, ["cup"], True), ("", ["cup"], True)):
            self.assertEqual(YC.is_cup_name(n, p), ok, (n, p))
        src = inspect.getsource(YC.perceive_cups_yolo)
        self.assertIn('e["kind"] = "not_cup"', src)
        self.assertIn('e.get("kind") != "not_cup"', src)
        print("[A1] YOLOE class names: egg / bottle / carton -> not cups; cup / mug / the user's query -> cups")

    def test_a2_tracking_gate(self):
        logs = []
        A, B = (-0.33, -0.12), (-0.33, 0.11)
        frames = [{"cups": [_cup(*A), _cup(*B)]},
                  # source cup hidden by the gripper; a bottle-like cup detection far away
                  {"cups": [_cup(-0.55, 0.32, 200.0), _cup(*B)]},
                  # only the other cup, listed first: must stay cup_2
                  {"cups": [_cup(B[0] + 0.004, B[1])]},
                  # gripper-occluded detection 12 mm from the hidden cup
                  {"cups": [_cup(*B), _cup(A[0] + 0.012, A[1], None, kind="occluded")]},
                  # both visible, B listed first
                  {"cups": [_cup(*B), _cup(A[0] + 0.003, A[1])]}]
        sk, io = _cup_skills(frames, logs)
        sk._perceive("observe_scene")
        self.assertAlmostEqual(sk.cam["cup_1"]["base"][1], A[1], 3)
        self.assertAlmostEqual(sk.cam["cup_2"]["base"][1], B[1], 3)
        sk._perceive("check cup_1 before contact")
        self.assertTrue(sk.cam["cup_1"].get("stale"))                     # not renamed to the bottle
        self.assertAlmostEqual(sk.cam["cup_1"]["base"][0], A[0], 3)
        self.assertAlmostEqual(sk.cam["cup_2"]["base"][1], B[1], 3)
        self.assertTrue(any("超出跟踪范围" in s for s in logs))
        sk._perceive("check cup_1 before contact")
        self.assertTrue(sk.cam["cup_1"].get("stale"))
        self.assertAlmostEqual(sk.cam["cup_2"]["base"][0], B[0] + 0.004, 3)
        sk._perceive("check cup_1 before contact")
        self.assertTrue(sk.cam["cup_1"].get("occluded"))
        self.assertAlmostEqual(sk.cam["cup_1"]["base"][0], A[0] + 0.012, 3)
        self.assertAlmostEqual(float(sk.cam["cup_1"]["rim"][2] - sk.cam["cup_1"]["base"][2]), 0.121, 2)
        sk._perceive("check")
        self.assertAlmostEqual(sk.cam["cup_1"]["base"][1], A[1], 3)
        self.assertAlmostEqual(sk.cam["cup_2"]["base"][1], B[1], 3)
        # a fresh whole-scene look re-binds a cup that was pushed 80 mm (a check frame would not)
        sk2, _ = _cup_skills([{"cups": [_cup(*A), _cup(*B)]}, {"cups": [_cup(A[0] - 0.08, A[1]), _cup(*B)]}], [])
        sk2._perceive("observe_scene")
        sk2._perceive("observe_scene")
        self.assertAlmostEqual(sk2.cam["cup_1"]["base"][0], A[0] - 0.08, 3)
        self.assertFalse(sk2.cam["cup_1"].get("stale"))
        print("[A2] hidden source cup: stale (not renamed to the bottle / other cup); occluded detection used; "
              "order-independent; a fresh look re-binds a pushed cup")

    def test_a3_not_cup_memory(self):
        bottle = _cup(-0.50, 0.25, 200.0, kind="not_cup")
        frames = [{"cups": [_cup(-0.33, -0.12), _cup(-0.33, 0.11)], "dets": [_cup(-0.33, -0.12), _cup(-0.33, 0.11),
                                                                            bottle]},
                  {"cups": [_cup(-0.33, -0.12), _cup(-0.33, 0.11), _cup(-0.505, 0.252, 200.0)]}]
        sk, _ = _cup_skills(frames, [])
        sk._perceive("observe_scene")
        self.assertEqual(len(sk.not_cup_xy), 1)
        sk._perceive("check")
        self.assertEqual(set(sk.cam), {"cup_1", "cup_2"})
        self.assertAlmostEqual(sk.cam["cup_2"]["base"][1], 0.11, 3)
        print("[A3] an object the review called not-a-cup stays out of the cups in later frames")

    def test_a4_too_many_cups(self):
        logs = []
        sk, _ = _cup_skills([{"cups": [_cup(-0.33, -0.12), _cup(-0.33, 0.11), _cup(-0.45, 0.0)]}], logs)
        with self.assertRaises(sk._Abort) as cm:
            sk._perceive("observe_scene")
        self.assertEqual(cm.exception.reason, "TOO_MANY_CUPS")
        self.assertEqual(len(cm.exception.info["cups"]), 3)
        self.assertTrue(any("任务只认 2 个" in s for s in logs))
        print("[A4] three cups at the first look -> TOO_MANY_CUPS with the list")

    def test_a5_true_reason(self):
        import NERO_V362_Cup_Skills as CK
        import NERO_V365_Real_Cup_Task as RT
        prof = RT.real_profile(CK)
        k, _s = CK.cup_knobs()
        k = dict(CK.CUP_KNOB_DEFAULTS, **(k or {}))
        g = CK.geom()
        src = np.array([-0.33, -0.12, g["h"]])
        dst = np.array([-0.33, 0.11, g["h"]])
        q0 = [0.0, 0.3, 0.0, 1.2, 0.0, 0.4, 0.0]
        p = CK.plan_cup_stack(k, src, [1, 0, 0, 0], dst, [1, 0, 0, 0], q_start=q0, profile=prof, allow_wide=False,
                              deadline=time.time() - 1.0)
        self.assertEqual(p["reason"], "PLAN_TIME_BUDGET")
        self.assertFalse(p["searched"])
        self.assertIn("NOT decided", p["detail"])
        far = np.array([-0.95, -0.12, g["h"]])
        t0 = time.time()
        p2 = CK.plan_cup_stack(k, far, [1, 0, 0, 0], dst, [1, 0, 0, 0], q_start=q0, profile=prof, allow_wide=False)
        self.assertEqual(p2["reason"], "GRASP_UNREACHABLE")
        self.assertTrue(p2["searched"])
        self.assertEqual(p2["tried"], p2["total"])
        print(f"[A5] cut by time -> PLAN_TIME_BUDGET (not decided); 0.95 m away -> GRASP_UNREACHABLE after all "
              f"{p2['tried']} candidates ({time.time() - t0:.1f} s)")

    def test_a6_stage_budgets(self):
        import NERO_V362_Cup_Skills as CK
        logs = []
        sk, _io = _cup_skills([{"cups": [_cup(-0.33, -0.12), _cup(-0.33, 0.11)]}], logs)
        sk.prof = types.SimpleNamespace(**dict(vars(sk.prof)) if hasattr(sk.prof, "__dict__") else {})
        sk.prof.plan_time_budget_s = 3.0
        calls = []
        orig = CK.plan_cup_stack

        def fake(knobs, *a, _wide=False, deadline=None, **kw):
            stage = "wide" if _wide else ("last" if knobs.get("cup_grasp_rim_angle_deg") == 123 else "narrow")
            calls.append((stage, round(deadline - time.time(), 2)))
            CK.IK_STATS["fast_ok"] += 3
            if stage == "last":                         # the remembered angles eat their whole share
                while time.time() < deadline:
                    time.sleep(0.02)
                return {"ok": False, "reason": "PLAN_TIME_BUDGET", "searched": False, "tried": 4, "total": 40,
                        "detail": "cut"}
            return {"ok": False, "reason": "GRASP_UNREACHABLE", "searched": True, "tried": 40 if _wide else 12,
                    "total": 40 if _wide else 12, "detail": "every rim angle" if _wide else "window"}
        CK.plan_cup_stack = fake
        try:
            s = {"rim": np.array([-0.33, -0.12, 0.121]), "quat": [1, 0, 0, 0]}
            t = {"rim": np.array([-0.33, 0.11, 0.121]), "quat": [1, 0, 0, 0]}
            out = sk._plan_best_of(s, t, [0.0] * 7, (123, 0))
        finally:
            CK.plan_cup_stack = orig
        self.assertEqual([c[0] for c in calls], ["last", "narrow", "wide"])
        self.assertLessEqual(calls[0][1], 0.95)
        self.assertGreaterEqual(calls[1][1], 1.1)           # narrow still had >= 40 % of the budget
        self.assertGreaterEqual(calls[2][1], 1.0)           # and wide >= 35 %
        self.assertEqual(out["reason"], "GRASP_UNREACHABLE")
        self.assertIn("every rim angle", out["detail"])
        self.assertIn("没搜完", out["stages"])
        self.assertTrue(any("IK: cuRobo" in s_ and "FastIK 9" in s_ for s_ in logs), logs[-2:])
        print(f"[A6] stages {calls}: last cut, narrow and wide still ran; reason = the complete wide search; "
              "IK solver use logged")

    def test_a7_repeated_failure(self):
        import NERO_V362_Cup_Skills as CK
        logs = []
        sk, _io = _cup_skills([{"cups": [_cup(-0.494, 0.158), _cup(-0.33, -0.12)]}], logs)
        n = {"k": 0}

        def best_of(*_a, **_k):
            n["k"] += 1
            return {"ok": False, "reason": "GRASP_UNREACHABLE", "searched": True, "detail": "all tried"}
        sk._plan_best_of = best_of
        sk._perceive("observe_scene")
        names = {round(float(e["base"][1]), 3): nm for nm, e in sk.cam.items()}
        far = names[0.158]
        other = "cup_1" if far == "cup_2" else "cup_2"
        r1 = sk.plan_cup_stack(source_cup=far, target_cup=other)
        r2 = sk.plan_cup_stack(source_cup=far, target_cup=other)
        r3 = sk.plan_cup_stack(source_cup=far, target_cup=other)
        self.assertEqual(n["k"], 2)                               # the third call did not search again
        self.assertFalse(r3["ok"])
        pv = r3["physical_verification"]
        self.assertEqual(pv["repeated_failures"], 2)
        self.assertAlmostEqual(pv["distance_from_base_m"][far], 0.519, 2)
        self.assertTrue(any("比较远" in s and far in s for s in logs))
        sug = CK.try_harder_suggestions("plan_cup_stack", {"source_cup": far, "target_cup": other}, r3)
        self.assertNotIn("TRY HARDER is on", sug["do_not_give_up"])
        sug1 = CK.try_harder_suggestions("plan_cup_stack", {"source_cup": far, "target_cup": other}, r1)
        self.assertIn("TRY HARDER is on", sug1["do_not_give_up"])
        self.assertEqual(r2["physical_verification"]["search_complete"], True)
        # a cut search is not counted as a decided failure
        sk2, _ = _cup_skills([{"cups": [_cup(-0.494, 0.158), _cup(-0.33, -0.12)]}], [])
        sk2._plan_best_of = lambda *a, **k: {"ok": False, "reason": "PLAN_TIME_BUDGET", "searched": False}
        for _ in range(3):
            rr = sk2.plan_cup_stack(source_cup=far, target_cup=other)
        self.assertNotIn("repeated_failures", rr["physical_verification"])
        print(f"[A7] {far} 0.52 m from the base: third identical plan answered at once, the user is told to move it")


class B_H1(unittest.TestCase):
    def test_b1_thin_wall_hold(self):
        import NERO_V48_Gripper as GG
        import NERO_V365_Real_Cup_Task as RT
        self.assertEqual(GG.AGX["held_min_gap_mm"], 1.0)

        class Grip:
            connected = True
            held = True
            gap = 1.4
            last_clamp = {"gap_mm": 1.79}

            def status(self):
                return {"gap_mm": self.gap}
        io = RT.RealIO.__new__(RT.RealIO)
        io.grip = Grip()
        io._agx = lambda: True
        self.assertTrue(io.gripper_state()["held"])            # 0.4 mm more squeeze of the wall: still held
        io.grip.gap = 0.2
        self.assertFalse(io.gripper_state()["held"])           # closed on to nothing
        io.grip.last_clamp, io.grip.gap = {"gap_mm": 30.0}, 14.0
        self.assertFalse(io.gripper_state()["held"])
        io.grip.gap = 27.5
        self.assertTrue(io.gripper_state()["held"])
        print("[B1] 2 mm wall clamp 1.79 mm -> 1.4 mm after the lift = held; 0.2 mm = lost; wide clamps unchanged")

    def _gp(self, states):
        import NERO_V489_General_Pick_Place as GP
        import NERO_V362_Cup_Skills as CK
        import NERO_V365_Real_Cup_Task as RT
        moves = []

        class IO:
            is_sim = False
            motion_allowed = True
            stop_ev = threading.Event()

            def __init__(self):
                self.states = list(states)
                self.logs = []

            def emit(self, s):
                self.logs.append(s)

            def gripper_profile(self):
                return RT.real_profile(CK)

            def gripper_open(self, mm):
                moves.append(("open", mm))
                return {"ok": True}

            def move_joints(self, label, q, slow=None):
                moves.append(("joints", label))
                return {"ok": True}

            def move_line(self, label, xyz, quat, speed=0.05, slow=None, strict=False):
                moves.append(("line", label, round(float(xyz[2]), 3)))
                return {"ok": True}

            def gripper_clamp(self, force_n, settle_s=None):
                return {"held": True, "hold_active": True, "contact_left": True, "contact_right": True,
                        "gap_mm": 1.79}

            def gripper_state(self):
                return self.states.pop(0) if len(self.states) > 1 else self.states[0]

            def latch_pending(self):
                return False
        io = IO()
        io.current_q = lambda: [0.0] * 7
        io.go_home = lambda label: {"ok": True}
        sk = GP.GeneralPickPlaceSkills(io, profile="V1")
        sk.desc, sk.cam = {}, {}
        R = np.eye(3)
        sk.grasp_plan = {"object_id": "cup_1", "open_mm": 70.0, "lift_height_mm": 40.0,
                         "_wps": {"pregrasp": (np.array([-0.3, -0.1, 0.20]), R), "grasp": (np.array([-0.3, -0.1, 0.09]), R),
                                  "lift": (np.array([-0.3, -0.1, 0.13]), R)},
                         "_q": {"pregrasp": [0.0] * 7}}
        return sk, io, moves

    def test_b2_no_release_in_air(self):
        lost = {"held": False, "hold_active": False, "gap_mm": 1.2}
        sk, io, moves = self._gp([lost])
        r = sk.execute_grasp_chunk(clamp_force_n=15.0)
        self.assertEqual(r["reason"], "OBJECT_NOT_LIFTED")
        labels = [m[1] for m in moves if m[0] == "line"]
        i_back = next(i for i, m in enumerate(moves) if m[0] == "line" and "put back" in m[1])
        i_open = max(i for i, m in enumerate(moves) if m[0] == "open")
        self.assertLess(i_back, i_open)                          # lowered back before the gripper opened
        self.assertEqual(moves[i_back][2], 0.09)
        self.assertTrue(r["physical_verification"]["put_back_before_opening"])
        self.assertTrue(any("retreat" in l_ for l_ in labels))
        # a second reading says held -> no failure
        sk2, _io2, moves2 = self._gp([lost, {"held": True, "hold_active": True, "gap_mm": 1.5}])
        r2 = sk2.execute_grasp_chunk(clamp_force_n=15.0)
        self.assertTrue(r2["ok"], r2.get("reason"))
        self.assertTrue(r2["physical_verification"]["held_on_recheck"])
        # fingers closed to ~0: opened where it is, no put-back
        sk3, _io3, moves3 = self._gp([{"held": False, "hold_active": False, "gap_mm": 0.1}])
        r3 = sk3.execute_grasp_chunk(clamp_force_n=15.0)
        self.assertEqual(r3["reason"], "OBJECT_NOT_LIFTED")
        self.assertFalse(any(m[0] == "line" and "put back" in m[1] for m in moves3))
        print("[B2] lost reading after the lift: read again; fingers still apart -> lowered back, then opened")

    def test_b3_heightmap_crop(self):
        import NERO_V413_Real_HeightMap as RHM
        from test_v4_13 import _synthetic
        depth, K, T, m_box, m_bin, _m_unk = _synthetic()
        base = dict(res=0.003, stride=1, base_exclude_m=0)
        hm, _p, st = RHM.build(depth, K, T, [m_box, m_bin], ["box_1", "bin_1"], 0.0, **base)
        self.assertEqual(st["unidentified"], ["unidentified_1"])         # the unmasked 40 mm block (-0.36, -0.10)
        # a robot box 10 mm beside the block: with a 50 mm leak margin its points are arm points
        rb = [(np.array([-0.36, -0.06, 0.03]), np.eye(3), np.array([0.01, 0.005, 0.03]))]
        _h0, _p0, s0 = RHM.build(depth, K, T, [m_box, m_bin], ["box_1", "bin_1"], 0.0, robot_boxes=rb,
                                 leak_margin_m=0.0, **base)
        self.assertEqual(len(s0["unidentified"]), 1)
        _h1, _p1, s1 = RHM.build(depth, K, T, [m_box, m_bin], ["box_1", "bin_1"], 0.0, robot_boxes=rb,
                                 leak_margin_m=0.05, **base)
        self.assertEqual(s1["unidentified"], [])
        self.assertGreater(s1["robot_leak_points"], 100)
        # outside the fence: dropped; the named box partly outside is kept
        fence = [(-0.70, -0.30), (-0.38, -0.30), (-0.38, 0.30), (-0.70, 0.30)]
        hf, _pf, sf = RHM.build(depth, K, T, [m_box, m_bin], ["box_1", "bin_1"], 0.0, fence_poly=fence, **base)
        self.assertEqual(sf["unidentified"], [])
        self.assertGreater(sf["outside_fence_points"], 100)
        self.assertGreater(len(hf.cells_of("box_1")), 150)
        # near the base (radius 0.40 m here covers the block at 0.374 m)
        _hb, _pb, sb = RHM.build(depth, K, T, [m_box, m_bin], ["box_1", "bin_1"], 0.0, res=0.003, stride=1,
                                 base_exclude_m=0.40)
        self.assertEqual(sb["unidentified"], [])
        self.assertGreater(sb["near_base_points"], 100)
        print("[B3] arm-leak / outside-fence / base points are not obstacles; the plain scene keeps the obstacle")

    def test_b4_footprint_clip(self):
        import NERO_V413_Real_HeightMap as RHM
        import NERO_V49_Geometry as G49
        from test_v4_13 import _synthetic
        depth, K, T, m_box, m_bin, _m = _synthetic()
        hm, _p, _st = RHM.build(depth, K, T, [m_box, m_bin], ["box_1", "bin_1"], 0.0, res=0.003, stride=1)
        g = G49.describe(hm, "box_1", 0.0, None)
        self.assertIsNone(RHM.footprint_suspect(g, (-0.40, 0.08), [60, 40]))
        why = RHM.footprint_suspect(g, (-0.40, 0.08), [30, 30])
        self.assertIn("1.3 x detection", why)
        n0 = len(hm.cells_of("box_1"))
        n = RHM.clip_footprint(hm, "box_1", (-0.40, 0.08), [30, 30], "unidentified_9")
        self.assertGreater(n, 50)
        self.assertEqual(len(hm.cells_of("box_1")) + len(hm.cells_of("unidentified_9")), n0)
        g2 = G49.describe(hm, "box_1", 0.0, None)
        self.assertLess(max(g2["size_mm"]), max(g["size_mm"]))
        src = inspect.getsource(__import__("NERO_V365_Real_Cup_Task").RealIO._general_heightmap)
        self.assertIn("RHM.footprint_suspect", src)
        self.assertIn("fence_poly=cam.get(\"fence_poly\")", src)
        print(f"[B4] footprint 1.3 x the detection -> {n} cells split off as an unidentified obstacle (kept in the map)")

    def test_b5_h1_facts(self):
        import NERO_V489_General_Pick_Place as GP
        self.assertEqual(GP._clean_prompts("cup_1, cup_2"), ["cup"])
        self.assertEqual(GP._clean_prompts(["egg 2", "egg carton"]), ["egg", "egg carton"])
        self.assertEqual(GP._clean_prompts(["7"]), ["7"])
        sk, io, _m = B_H1._gp(self, [{"held": False}])
        sk.last_obs = {"table_z_m": 0.0, "calibration_check": {"status": "check_calibration",
                                                               "table_tilt_deg_median": 1.3,
                                                               "table_offset_mm_median": -13.0,
                                                               "est_position_error_mm": 18.2}}
        seen = [{"object_id": "cup_1", "center_xyz_m": [-0.33, -0.12, 0.05], "size_mm": [95, 95]}]
        other = [{"object_id": "unidentified_1", "center_xyz_m": [-0.36, -0.06, 0.05], "top_z_m": 0.1, "size_mm": [30, 20]},
                 {"object_id": "unidentified_2", "center_xyz_m": [0.04, -0.07, 0.1], "top_z_m": 0.2, "size_mm": [40, 40]},
                 {"object_id": "unidentified_3", "center_xyz_m": [-0.33, -0.25, 0.0], "top_z_m": 0.005, "size_mm": [6, 8]}]
        keep, far = sk._near_others(other, seen)
        self.assertEqual([o["object_id"] for o in keep], ["unidentified_1"])
        self.assertEqual((far["count"], far["specks_not_listed"]), (1, 1))
        fm = sk._fingers()
        d = {"size_mm": [95.0, 95.0], "open_cavity": {"opening_half_width_mm": {"+a": 45.0, "-a": 45.5, "+b": 45.0,
                                                                                  "-b": None}}}
        w = sk._width_facts(d, fm)
        self.assertFalse(w["narrowest_width_vs_open_pads_mm"]["fits_between_pads"])
        self.assertAlmostEqual(w["rim_wall_thickness_estimate_mm"], 2.5, delta=0.3)
        r = sk._res("plan_grasp_chunk", False, {}, reason="GRASP_PLAN_FAILED")
        self.assertEqual(r["physical_verification"]["calibration_check"]["est_position_error_mm"], 18.2)
        for k in ("narrowest_width_vs_open_pads_mm", "rim_wall_thickness_estimate_mm", "other_objects_far"):
            self.assertIn(k, GP.DESC_LEGEND)
        print("[B5] prompts without the index; far objects counted; width / wall facts; calibration in failures")

    def test_b6_preview_budget(self):
        import NERO_V489_General_Pick_Place as GP

        class Agent:
            N = 35

            def __init__(self):
                self._lock = threading.Lock()
                self._running = False
                self._stop_event = threading.Event()
                self._last_response_id = None
                self._usage_totals = {}
                self.n = 0

            def api_key_status(self, *_a):
                return True, "ok"

            def _post_responses(self, payload, key):
                self.n += 1
                return {"id": f"r{self.n}"}

            def _log_usage(self, *_a):
                pass

            def _function_calls(self, resp):
                if self.n <= self.N:
                    return [{"name": "preview_grasp", "arguments": "{}", "call_id": f"c{self.n}"}]
                return []

            def _extract_text(self, resp):
                return "" if self.n <= self.N else "done"
        sk, io, _m = B_H1._gp(self, [{"held": False}])
        io.stop_ev = threading.Event()
        io.skills = None
        out = GP.run_general_pick_place(io, "put cup_1 into cup_2", mode="plan", agent=Agent(),
                                        llm_cfg={"model": "m", "max_tool_steps": 10})
        self.assertEqual(out["final"], "done")
        self.assertEqual(GP.TASK_STATS["steps"], 35)
        Agent.N = 45                                     # their own allowance: max(40, 2 x steps)
        with self.assertRaises(RuntimeError) as cm:
            GP.run_general_pick_place(io, "put cup_1 into cup_2", mode="plan", agent=Agent(),
                                      llm_cfg={"model": "m", "max_tool_steps": 10})
        self.assertIn("preview budget 40", str(cm.exception))
        self.assertIn("own allowance", GP.GENERAL_SYSTEM_INSTRUCTIONS_V1)
        print("[B6] 35 preview_grasp calls with 10 tool steps: finished; the previews' own allowance is 40")

    def test_b7_calibration_and_topview(self):
        import NERO_V365_Real_Cup_Task as RT
        import NERO_V49_Geometry as G49
        io = RT.RealIO.__new__(RT.RealIO)
        logs = []
        io.emit = logs.append
        for tilt, off in ((1.31, -13.0), (1.28, -12.0), (0.2, -1.0)):
            io.table_offset_mm = off
            out = {"heightmap_stats": {"table_plane": {"tilt_deg": tilt}}}
            chk = io._calib_check(out)
        self.assertEqual(chk["status"], "check_calibration")
        self.assertAlmostEqual(chk["table_tilt_deg_median"], 1.28, 2)
        self.assertEqual(chk["table_offset_mm_median"], -12.0)
        self.assertEqual(sum("标定提醒（不拦截）" in s for s in logs), 1)
        io.reset_object_memory()
        io.table_offset_mm = 1.0
        self.assertEqual(io._calib_check({"heightmap_stats": {"table_plane": {"tilt_deg": 0.1}}})["status"], "ok")
        d = tempfile.mkdtemp(prefix="nero_v4132_tv_")
        io.topview_dir = d
        H = np.zeros((60, 80))
        own = -np.ones((60, 80), int)
        H[20:30, 20:30], own[20:30, 20:30] = 0.1, 0
        hm = G49.HeightMap(-0.6, -0.2, 0.005, H, own, ["cup_1"], 0.0)
        p = io._save_topview({"heightmap": hm, "table_z_m": 0.0}, {"fence_poly": [(-0.55, -0.15), (-0.25, -0.15),
                                                                                (-0.25, 0.15), (-0.55, 0.15)]},
                             "general observe (cup)")
        self.assertTrue(p and os.path.getsize(p) > 500, p)
        self.assertIn("look_01_", os.path.basename(p))
        src = inspect.getsource(RT)
        self.assertIn("io.topview_dir = rec.folder if rec is not None else None", src)
        print("[B7] calibration median warned once (never blocks); top view PNG per look in the task folder")


class C_UI(unittest.TestCase):
    def test_c1_llm_menu_clear_log(self):
        import NERO_V365_Real_Cup_Task as RT
        import NERO_V410_Console_Sim as CS
        src = inspect.getsource(RT.RealCupTaskTabUI._build)
        self.assertIn("CS410.LLMSettingsPanel(", src)
        self.assertIn("dry_run=False", src)
        self.assertIn('text="Clear Log", command=self.clear_log', src)
        with open(os.path.join(HERE, "NERO_V312_Console.py"), encoding="utf-8") as f:
            c = f.read()
        self.assertEqual(c.count('text="Clear Log"'), 4)
        self.assertIn("def clear_text(txt)", c)
        with open(os.path.join(HERE, "NERO_V4_Console_Tab.py"), encoding="utf-8") as f:
            self.assertIn('text="Clear Log", command=self.clear_log', f.read())
        rs = inspect.getsource(CS.LLMSettingsPanel.refresh_models)
        self.assertIn("err = str(exc)[:160]", rs)
        self.assertNotIn("{str(exc)[:160]}\"))", rs)
        sig = inspect.signature(CS.LLMSettingsPanel.__init__)
        for k in ("title", "dry_run", "init", "steps_max"):
            self.assertIn(k, sig.parameters)
        print("[C1] real page uses the simulation's LLM panel; Clear Log next to every Copy Log; refresh error fixed")

    @unittest.skipUnless(os.environ.get("DISPLAY"), "needs a display (GUI part in test_v4_13_2_gui.py)")
    def test_c1b_panel_live(self):
        pass

    def test_c2_versions(self):
        import NERO_V312_Console as C
        import NERO_V313_Real_Robot as RR
        import NERO_V489_General_Pick_Place as GP
        import NERO_V413_Real_HeightMap as RHM
        with open(os.path.join(HERE, "VERSION")) as f:
            v = f.read().strip()
        self.assertEqual((v, RR.VERSION), (C.VERSION, C.VERSION))
        self.assertIn(v, ("V4.13.2", "V4.13.3"))
        self.assertEqual(GP.VERSION, v)
        self.assertEqual(RHM.VERSION, v)
        print(f"[C2] versions {v}")


if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=2).result
    if r.wasSuccessful():
        print("ALL V4.13.2 TESTS PASSED")
    sys.exit(0 if r.wasSuccessful() else 1)
