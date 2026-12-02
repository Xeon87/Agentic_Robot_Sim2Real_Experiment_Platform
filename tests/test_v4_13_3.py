#!/usr/bin/env python3
"""NERO V4.13.3 offline tests (user live demo 2026-12-02 14:30, egg task, fixed flow + Try harder: 「LLM规划了半天都没有
规划出下一步 ... 我强行终止当前任务也慢吞吞的」 then 「你给我改。像这种抓鸡蛋、叠杯子演示，都是写死的，我要必须保证成功率和运行速度」).

S1 stop during the egg plan search: the planner ends within ~1 s (every IK call sees the stop), no result.
S2 stop during a motion with Try harder on: the task ends at once - no re-observe, no re-plan, no other tool, no
   further arm motion (14:30: STOPPED_BY_USER was taken for a failed pick and retried with a new 60 s plan, 10x).
S3 stop while waiting for the LLM: the request is abandoned within ~0.3 s (it can take minutes).
S4 general pick & place: stop while the LLM "thinks" ends the task within ~1 s.
S5 cup stack plan search: stop ends it within ~1 s; the cup run_tool does not turn the stop into a tool failure.
S6 egg plan speed with a real-like cuRobo server (0.15 s per refused request): FastIK first, cuRobo only within its
   budget; the insertion that worked last is tried first (second plan of the same layout much faster); the time /
   solver line is logged; nothing found -> the carton position is reported.
S7 versions / markers.
"""
from __future__ import annotations

import inspect
import os
import sys
import tempfile
import threading
import time
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
TESTS = os.path.dirname(os.path.realpath(__file__))
for p in (HERE, TESTS):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("NERO_CALIB_DIR", tempfile.mkdtemp(prefix="nero_v4133_calib_"))
os.environ.setdefault("NERO_V368_TASK_DIR", tempfile.mkdtemp(prefix="nero_v4133_task_"))

import test_v4_8_4 as T84                     # noqa: E402  (AgxGripper config in a temp file)
import test_v4_6_8 as T8                      # noqa: E402
import NERO_V362_Cup_Skills as CK             # noqa: E402
import NERO_V365_Real_Cup_Task as RT          # noqa: E402
import NERO_V487_CuRobo_IK as C487            # noqa: E402

USER_SLOTS = [(-0.297, 0.190), (-0.342, 0.199), (-0.387, 0.208), (-0.307, 0.143), (-0.352, 0.153), (-0.397, 0.162)]
USER_EGG = [-0.254, -0.196, 0.021]                    # the 14:30 demo (log: egg_1 and the six slot centres)


def _slow_refusing_curobo(lat=0.15):
    def fn(q, pos, quat, R):
        time.sleep(lat)
        return None
    return fn


def egg_scene(slots=USER_SLOTS):
    T84.use("agx_gripper")
    T8.SLOTS = list(slots)
    sk, io = T8.make(T8.Scene(eggs=[list(USER_EGG)]))
    sk.observe_scene()
    return sk, io


def _run_bg(fn):
    box = {}

    def work():
        t0 = time.time()
        try:
            box["r"] = fn()
        except BaseException as exc:          # noqa: BLE001
            box["e"] = exc
        box["t_end"] = time.time()
        box["t0"] = t0
    th = threading.Thread(target=work, daemon=True)
    th.start()
    return th, box


class Base(unittest.TestCase):
    def setUp(self):
        RT._EGG_LAST_PLACE.clear()
        C487.set_mock_solver(None)

    def tearDown(self):
        C487.set_mock_solver(None)
        CK.STOP_HOOK.update(fn=None, exc=None)
        T84.TC.find_handeye = T84._find


class S_Stop(Base):
    def test_s1_stop_in_egg_plan(self):
        C487.set_mock_solver(_slow_refusing_curobo(0.15))
        sk, io = egg_scene([(x + 0.03, y - 0.08) for x, y in USER_SLOTS])
        RT.EGG_CUROBO_BUDGET_S, old = 60.0, RT.EGG_CUROBO_BUDGET_S       # make the search long on purpose
        try:
            th, box = _run_bg(lambda: sk.plan_egg_place(source_egg="egg_1", target_slot="slot_1"))
            time.sleep(0.8)
            t_stop = time.time()
            io.stop_ev.set()
            th.join(5.0)
        finally:
            RT.EGG_CUROBO_BUDGET_S = old
        self.assertFalse(th.is_alive())
        self.assertIsInstance(box.get("e"), RT.StopRequested, box)
        self.assertLess(box["t_end"] - t_stop, 1.0)
        print(f"[S1] stop during the egg plan: ended {box['t_end'] - t_stop:.2f} s after the stop")

    def test_s2_stop_with_try_harder(self):
        sk0, io = egg_scene()
        calls, moves = [], []
        orig_mj = io.move_joints

        def mj(label, q, slow=None):
            moves.append(label)
            if "pregrasp" in label and not io.stop_ev.is_set():
                io.stop_ev.set()                        # the user presses stop while the arm goes to the egg
                return {"ok": False, "label": label, "error": "STOPPED_BY_USER"}
            return orig_mj(label, q, slow=slow)
        io.move_joints = mj
        orig_make = RT.make_skills

        def make(io_, *a, **k):
            s = orig_make(io_, *a, **k)
            o = s.run_tool

            def rt(name, args=None):
                calls.append(name)
                return o(name, args)
            s.run_tool = rt
            return s
        RT.make_skills = make
        try:
            t0 = time.time()
            with self.assertRaises(RT.StopRequested):
                RT.run_execute(io, "egg_1", "slot_1", scene="fill_egg_holder", try_harder=True)
            dt = time.time() - t0
        finally:
            RT.make_skills = orig_make
        self.assertEqual(calls, ["observe_scene", "plan_egg_place", "pick_egg"], calls)
        i_stop = next(i for i, m in enumerate(moves) if "pregrasp" in m)
        self.assertEqual(moves[i_stop + 1:], [], moves)                  # no motion after the stop
        self.assertTrue(any("V4.13.3 STOP" in s for s in io.logs))
        self.assertFalse(any("TRY HARDER] 夹取失败" in s for s in io.logs))
        print(f"[S2] stop during the pick with Try harder: task ended ({dt:.1f} s total), tools {calls}, no retry")

    def test_s3_llm_request_abandoned(self):
        class Agent:
            def _post_responses(self, payload, key):
                time.sleep(10.0)
                return {"id": "late"}
        ev = threading.Event()
        CK.STOP_HOOK.update(fn=None, exc=RT.StopRequested)
        th, box = _run_bg(lambda: CK.post_abortable(Agent(), {}, "", [ev.is_set]))
        time.sleep(0.3)
        t_stop = time.time()
        ev.set()
        th.join(2.0)
        self.assertIsInstance(box.get("e"), RT.StopRequested)
        self.assertLess(box["t_end"] - t_stop, 0.3)
        print(f"[S3] LLM request abandoned {box['t_end'] - t_stop:.2f} s after the stop")

    def test_s4_general_stop_while_llm_thinks(self):
        import NERO_V489_General_Pick_Place as GP
        import test_v4_13_2 as T2

        class Agent:
            def __init__(self):
                self._lock = threading.Lock()
                self._running = False
                self._stop_event = threading.Event()
                self._last_response_id = None
                self._usage_totals = {}

            def api_key_status(self, *_a):
                return True, "ok"

            def _post_responses(self, payload, key):
                time.sleep(20.0)
                return {"id": "x"}
        sk, io, _m = T2.B_H1._gp(self, [{"held": False}])
        io.stop_ev = threading.Event()
        ag = Agent()
        th, box = _run_bg(lambda: GP.run_general_pick_place(io, "put cup_1 into cup_2", mode="execute", agent=ag,
                                                            llm_cfg={"model": "m", "max_tool_steps": 10}))
        time.sleep(0.4)
        t_stop = time.time()
        io.stop_ev.set()
        th.join(3.0)
        self.assertFalse(th.is_alive())
        self.assertIn("stopped", str(box.get("e")))
        self.assertLess(box["t_end"] - t_stop, 1.0)
        self.assertFalse(ag._running)
        print(f"[S4] general pick & place: stop while the LLM thinks -> ended {box['t_end'] - t_stop:.2f} s later")

    def test_s5_cup_plan_stop(self):
        import test_v4_13_2 as T2
        sk, io = T2._cup_skills([{"cups": [T2._cup(-0.494, 0.158), T2._cup(-0.33, -0.12)]}], [])
        sk._perceive("observe_scene")
        ev = threading.Event()
        CK.STOP_HOOK.update(fn=ev.is_set, exc=RT.StopRequested)
        C487.set_mock_solver(_slow_refusing_curobo(0.15))
        th, box = _run_bg(lambda: sk.run_tool("plan_cup_stack", {"source_cup": "cup_2", "target_cup": "cup_1"}))
        time.sleep(0.6)
        t_stop = time.time()
        ev.set()
        th.join(3.0)
        self.assertIsInstance(box.get("e"), RT.StopRequested, box)
        self.assertLess(box["t_end"] - t_stop, 1.0)
        print(f"[S5] cup plan search: stop -> ended {box['t_end'] - t_stop:.2f} s later (not a tool failure)")


class S_Speed(Base):
    def test_s6_egg_plan_speed(self):
        C487.set_mock_solver(_slow_refusing_curobo(0.15))
        sk, io = egg_scene()
        t0 = time.time()
        r1 = sk.plan_egg_place(source_egg="egg_1", target_slot="slot_1")
        t1 = time.time() - t0
        st = dict(sk._egg_ik_stats)
        t0 = time.time()
        r2 = sk.plan_egg_place(source_egg="egg_1", target_slot="slot_1")
        t2 = time.time() - t0
        self.assertTrue(r1["ok"] and r2["ok"], (r1, r2))
        self.assertLessEqual(st["cu_s"], RT.EGG_CUROBO_BUDGET_S + 0.5)
        self.assertGreater(st["fast"], 0)
        self.assertLess(t2, t1)
        self.assertLess(t1, 12.0)
        self.assertTrue(any("V4.13.3 EGG PLAN] 规划用时" in s for s in io.logs))
        # an impossible layout (every slot inside 0.285 m of the base): no slot, the carton position is reported
        sk3, io3 = egg_scene([(x + 0.15, y - 0.12) for x, y in USER_SLOTS])
        r3 = sk3.plan_egg_place(source_egg="egg_1", target_slot="slot_1")
        self.assertFalse(r3["ok"])
        self.assertIn("离基座", r3["physical_verification"]["carton"])
        print(f"[S6] egg plan with a 0.15 s cuRobo: first {t1:.1f} s (cuRobo {st['cu']} x, {st['cu_s']:.1f} s), "
              f"second {t2:.1f} s; impossible layout -> {r3['reason']} with the carton position")

    def test_s7_markers(self):
        src = inspect.getsource(RT)
        self.assertIn("def _stop_guard(sk, io)", src)
        self.assertIn("CK.STOP_HOOK.update(fn=self.stop_ev.is_set, exc=RT.StopRequested)".replace("RT.", ""), src)
        self.assertIn("stop_point()", inspect.getsource(CK.FastArm.ik))
        import NERO_V489_General_Pick_Place as GP
        self.assertIn("post_abortable", inspect.getsource(GP.run_general_pick_place))
        self.assertIn("post_abortable", inspect.getsource(CK.run_cup_task))
        with open(os.path.join(HERE, "VERSION")) as f:
            self.assertEqual(f.read().strip(), "V4.13.3")
        print("[S7] markers / version")


if __name__ == "__main__":
    r = unittest.main(exit=False, verbosity=2).result
    if r.wasSuccessful():
        print("ALL V4.13.3 TESTS PASSED")
    sys.exit(0 if r.wasSuccessful() else 1)
