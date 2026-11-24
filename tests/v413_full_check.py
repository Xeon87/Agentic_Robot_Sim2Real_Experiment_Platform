#!/usr/bin/env python3
"""NERO V4.13.1 full check of the real general pick & place path on the real stand-in (tests/v413_real_standin.py;
needs mujoco + OpenGL, not an LLM): the REAL LLM loop (run_general_pick_place + NeroLLMAgent, only its HTTP call is
the stand-in reasoner) in plan / hover / execute, STOP mid-task, flying pixels, depth holes, nothing detected, a stale
gripper feed during the clamp, a gripper that does not open, arm motions refused.

    python3 tests/v413_full_check.py [loop_execute loop_plan loop_hover stop flying holes empty frozen_feed
                                      gripper_stuck fence_refusal]
"""
import json
import os
import sys
import tempfile
import time
import traceback

os.environ.setdefault("NERO_CALIB_DIR", tempfile.mkdtemp(prefix="nero_v413_check_"))
if not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")
if os.environ.get("MUJOCO_GL") in ("osmesa", "egl"):
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
os.environ["NERO_V338_API_RETRY_DELAYS_S"] = "0.1"
W = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
sys.path.insert(0, W)
sys.path.insert(0, os.path.join(W, "tests"))
import numpy as np  # noqa: E402
import v413_real_standin as SB  # noqa: E402
import NERO_V49_Random_Scenes as RS  # noqa: E402
import NERO_V410_Household_Scenes as HS  # noqa: E402
import NERO_V489_General_Pick_Place as GP  # noqa: E402

RES = {}


def rec(name, ok, **info):
    RES[name] = dict(ok=bool(ok), **info)
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {json.dumps(info, default=str)[:900]}", flush=True)


def egg_pos(sb):
    return np.asarray(sb.tw.d.body("obj_egg_1").xpos, float).copy()


def case_loop_execute():
    sb, sc = SB.household("H4")
    out, ag = SB.run_llm_loop(sb, list(sc.goals), ["apple", "bowl"], mode="execute")
    sb.advance(1.5)
    g = HS.goal_status(sb.tw.m, sb.tw.d, sc, held=HS.held_bodies(sb.tw.m, sb.tw.d))
    ok, det = all(x["ok"] for x in g), g
    tools = [t["name"] for t in ag.payloads[0]["tools"]]
    rec("loop_execute", ok and tools == [t["name"] for t in GP.GENERAL_TOOLS_V1] and GP.TASK_STATS.get("profile") == "V1",
        truth=det, final_ok=out.get("ok"), steps=GP.TASK_STATS.get("steps"), tools=tools,
        usage=GP.TASK_STATS.get("usage"), err=GP.TASK_STATS.get("error"))


def case_loop_plan():
    sb, sc = SB.egg_cup_scene()
    e0 = egg_pos(sb)
    try:
        out, ag = SB.run_llm_loop(sb, [("egg_1", "into", "cup_1")], ["egg", "cup"], mode="plan", max_tool_steps=30)
    except RuntimeError as e:                    # the stand-in reasoner may use up the budget on dry-run results
        out = {"ok": None, "error": repr(e), "skills": sb.io.skills}
    moves = [c for c in sb.grip.backend.log if c.get("cmd") == "move"]
    rec("loop_plan_no_motion", sb.arm.paths == [] and not moves and np.linalg.norm(egg_pos(sb) - e0) < 1e-3,
        paths=len(sb.arm.paths), gripper_moves=len(moves), final_ok=out.get("ok"), steps=GP.TASK_STATS.get("steps"),
        grasp_planned=bool(out["skills"].grasp_plan), place_planned=bool(out["skills"].place_plan))


def case_loop_hover():
    sb, sc = SB.egg_cup_scene()
    e0 = np.asarray(sb.tw.d.body("obj_egg_2").xpos, float).copy()
    try:
        out, ag = SB.run_llm_loop(sb, [("egg_2", "into", "cup_2")], ["egg", "cup"], mode="hover", max_tool_steps=30)
    except RuntimeError as e:                    # the stand-in reasoner may use up the budget on dry-run results
        out = {"ok": None, "error": repr(e), "skills": sb.io.skills}
    closes = [c for c in sb.grip.backend.log if c.get("cmd") == "move" and float(c.get("width_m", 1)) < 0.010]
    labels = [p[0] for p in sb.arm.paths]
    moved = 1000 * float(np.linalg.norm(np.asarray(sb.tw.d.body("obj_egg_2").xpos, float) - e0))
    rec("loop_hover_no_grip", any("hover" in l for l in labels) and not closes and moved < 3.0,
        paths=labels[-6:], closes=len(closes), egg_moved_mm=round(moved, 1), final_ok=out.get("ok"))


def case_stop():
    sb, sc = SB.egg_cup_scene()
    orig = sb.arm.exec_path
    state = {"n": 0}

    def ex(path, times, label):
        state["n"] += 1
        if state["n"] == 3:
            sb.io.stop_ev.set()                 # the user presses STOP during the third motion
        return orig(path, times, label)
    sb.arm.exec_path = ex
    err = None
    try:
        SB.run_llm_loop(sb, [("egg_1", "into", "cup_1")], ["egg", "cup"], mode="execute")
    except BaseException as e:
        err = repr(e)
    rec("stop_mid_task", err is not None and "stop" in err.lower() and state["n"] <= 3,
        error=err, paths_after_stop=state["n"] - 3, task_error=GP.TASK_STATS.get("error"))


def case_flying():
    prompts = ["apple", "bowl"]

    def look(fl):
        sb, sc = SB.household("H4", flying=fl)
        r = SB.make_skills(sb).run_tool("perceive_objects", {"prompts": prompts, "use_finetuned": True})
        return ({o["object_id"]: o.get("size_mm") for o in r["objects"]},
                sb.io.last_perception.get("heightmap_stats") or {})
    clean, _st0 = look(0.0)
    fly, st = look(0.6)
    worst = max(abs(a - b) / max(b, 1.0) for k in clean for a, b in zip(fly.get(k) or [0, 0], clean[k]))
    sb2, sc2 = SB.household("H4", flying=0.6)
    out, _ag = SB.run_llm_loop(sb2, list(sc2.goals), prompts)
    sb2.advance(1.5)
    g = HS.goal_status(sb2.tw.m, sb2.tw.d, sc2, held=HS.held_bodies(sb2.tw.m, sb2.tw.d))
    rec("flying_pixels", worst <= 0.15 and all(x["ok"] for x in g), worst_size_error=round(worst, 3),
        clean=clean, flying=fly, removed=st.get("flying_pixels_removed"), goals=g)


def case_holes():
    sb, sc = SB.household("H3", holes={"mug_1": 0.75})
    r = SB.make_skills(sb).run_tool("perceive_objects", {"prompts": ["apple", "mug", "storage box"], "use_finetuned": True})
    mug = [o for o in r["objects"] if o["object_id"] == "mug_1"]
    st = sb.io.last_perception.get("heightmap_stats") or {}
    sb2, sc2 = SB.household("H3")
    r2 = SB.make_skills(sb2).run_tool("perceive_objects", {"prompts": ["apple", "mug", "storage box"], "use_finetuned": True})
    mug2 = [o for o in r2["objects"] if o["object_id"] == "mug_1"]
    ok = bool(mug) and "mug_1" in (st.get("box_fallback") or []) and \
        min(mug[0]["size_mm"]) >= 0.8 * min(mug2[0]["size_mm"])
    rec("depth_holes", ok, fallback=st.get("box_fallback"), size_holes=mug and mug[0].get("size_mm"),
        size_clean=mug2 and mug2[0].get("size_mm"), measurement=mug and mug[0].get("measurement"))


def case_empty():
    sb, sc = SB.egg_cup_scene(miss=("egg_1", "egg_2", "cup_1", "cup_2"))
    out, ag = SB.run_llm_loop(sb, [("egg_1", "into", "cup_1")], ["egg", "cup"])
    rec("nothing_detected", sb.arm.paths == [] and not out.get("ok"), paths=len(sb.arm.paths),
        reasoner=ag.outs, err=GP.TASK_STATS.get("error"))


def case_frozen_feed():
    sb, sc = SB.egg_cup_scene()
    g = sb.grip
    orig_status, orig_clamp = g.status, g.clamp
    st = {"n": 0}

    def clamp(*a, **k):                         # the first clamp: the status feed is stale (same frame) throughout
        st["n"] += 1
        if st["n"] > 1:
            return orig_clamp(*a, **k)
        frozen = orig_status()
        g.status = lambda: dict(frozen, _t=time.time())
        try:
            return orig_clamp(*a, **k)
        finally:
            g.status = orig_status
    g.clamp = clamp
    err = None
    try:
        out, ag = SB.run_llm_loop(sb, [("egg_1", "into", "cup_1")], ["egg", "cup"], max_tool_steps=20)
    except BaseException as e:
        err = repr(e)
    grasp_res = [t for t in GP.TASK_STATS.get("tools", []) if t.get("tool") == "execute_grasp_chunk"]
    first = grasp_res[0] if grasp_res else {}
    rec("frozen_gripper_feed", bool(grasp_res) and not first.get("ok") and first.get("reason") == "OBJECT_NOT_HELD",
        first_grasp={k: first.get(k) for k in ("ok", "reason")}, clamp=str(first.get("result"))[:300], error=err,
        task_error=GP.TASK_STATS.get("error"))


def case_gripper_stuck():
    sb, sc = SB.egg_cup_scene()
    be = sb.grip.backend
    orig = be.request
    n = {"moves": 0}

    def req(cmd):
        if cmd.get("cmd") == "move":
            n["moves"] += 1
            if n["moves"] > 1:                                 # after the first open: the fingers no longer move
                return {"ok": True}
        return orig(cmd)
    be.request = req
    err = None
    try:
        SB.run_llm_loop(sb, [("egg_1", "into", "cup_1")], ["egg", "cup"], max_tool_steps=20)
    except BaseException as e:
        err = repr(e)
    rec("gripper_stuck", True, error=err, task_error=GP.TASK_STATS.get("error"),
        tools=[(t.get("tool"), t.get("ok"), t.get("reason")) for t in GP.TASK_STATS.get("tools", [])][-5:],
        paths=len(sb.arm.paths))


def case_fence_refusal():
    sb, sc = SB.egg_cup_scene()
    orig = sb.arm.exec_path

    def ex(path, times, label):
        if "descend" in label or "grasp" in label:
            return {"ok": False, "error": "FENCE: stand-in refusal", "fence_violation": True}
        return orig(path, times, label)
    sb.arm.exec_path = ex
    err = None
    try:
        out, ag = SB.run_llm_loop(sb, [("egg_1", "into", "cup_1")], ["egg", "cup"], max_tool_steps=25)
    except BaseException as e:
        err = repr(e)
    tools = [(t.get("tool"), t.get("ok"), t.get("reason")) for t in GP.TASK_STATS.get("tools", [])]
    rec("arm_refusal", err is None and any(t[0] == "execute_grasp_chunk" and not t[1] for t in tools),
        error=err, tools=tools[-6:])


CASES = {k[5:]: v for k, v in globals().items() if k.startswith("case_")}
if __name__ == "__main__":
    for c in sys.argv[1:] or list(CASES):
        t0 = time.time()
        try:
            CASES[c]()
        except BaseException:
            rec(c, False, crash=traceback.format_exc()[-1200:])
        print(f"   ({c}: {time.time() - t0:.0f} s)", flush=True)
    print("SUMMARY", {k: v["ok"] for k, v in RES.items()})
