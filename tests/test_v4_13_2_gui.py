#!/usr/bin/env python3
"""V4.13.2 GUI test (needs tkinter + DISPLAY; skips otherwise) - user 2026-12-02: 「Agent实机任务模式下，LLM source和
模型都不能选，不能刷新。要改成和仿真模式下类似的菜单。」「copy log按钮旁边增加一下 clear log 按钮」
G1 the real task page has the simulation's LLM panel: every provider, the chosen provider's own models, 「刷新模型列表」,
   key check / keyring buttons, no Dry run; switching the provider switches the model list; the task run reads
   provider / model / key / effort / steps from the panel (same variables).
G2 a failing model-list refresh shows the error (V4.10: NameError in the Tk callback).
G3 「Clear Log」 next to 「Copy Log」 empties the page log; the copy then holds only the new lines.
G4 nothing inside the release folder changed.
"""
import hashlib
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

try:
    import tkinter as tk
    from tkinter import ttk
    import numpy as np
    if not os.environ.get("DISPLAY"):
        print("[SKIP] test_v4_13_2_gui: no DISPLAY")
        sys.exit(0)
except Exception as exc:
    print(f"[SKIP] test_v4_13_2_gui: {exc}")
    sys.exit(0)

TMP = Path(tempfile.mkdtemp(prefix="nero_v4132_gui_"))
os.environ["NERO_V360_USER_STRATEGY_DIR"] = str(TMP / "user")
os.environ["NERO_V360_ACTIVE_STRATEGY_FILE"] = str(TMP / "logs" / "active.json")
os.environ["NERO_CALIB_DIR"] = str(TMP / "cameracalib")
os.environ["NERO_V368_TASK_DIR"] = str(TMP / "task")
H = lambda b: hashlib.sha256(b).hexdigest()
SNAP0 = {str(p.relative_to(ROOT)): H(p.read_bytes()) for p in ROOT.rglob("*")
         if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and "logs" not in p.parts}

import NERO_V325_Camera as CAM               # noqa: E402
import NERO_V365_Real_Cup_Task as RT         # noqa: E402

KK = {"width": 1280, "height": 720, "fx": 900.0, "fy": 900.0, "ppx": 640.0, "ppy": 360.0}


class Src:
    K = KK

    def __init__(self, shade):
        self.fid, self.shade = 0, shade

    def running(self):
        return True

    def frames(self):
        self.fid += 1
        time.sleep(0.01)
        return np.zeros((720, 1280, 3), np.uint8) + self.shade, np.full((720, 1280), 0.9, np.float32), self.fid

    def display_ppm(self, view="color", size=(560, 315)):
        return CAM.ppm_bytes(np.zeros((size[1], size[0], 3), np.uint8) + self.shade)


class Det:
    info = {"device": "CPU"}

    def detect(self, rgb, mode, path, ref=None, prompts=None, conf=0.25):
        time.sleep(0.5)
        return []


class _V:
    def __init__(self, v):
        self.v = v

    def get(self):
        return self.v


MD = TMP / "objectmodels"
MD.mkdir(parents=True)
(MD / "yoloe-26s-seg.pt").write_bytes(b"fake")


class Cam:
    result, worker = None, None
    calib = {"T_base_cam": np.eye(4).tolist()}

    def __init__(self):
        self.src, self.wrist_src = Src(80), Src(50)
        self.det_yolo = Det()
        self.v_ydir, self.v_ymodel, self.v_yconf = _V(str(MD)), _V("yoloe-26s-seg.pt"), _V("0.25")

    def _fence(self):
        return {"z_table": 0.0, "polygon": [[-0.8, -0.4], [-0.1, -0.4], [-0.1, 0.4], [-0.8, 0.4]]}

    def _calib_note(self):
        return None

    def on_connect(self):
        pass

    def on_wrist_connect(self):
        pass


class Pipe:
    teach_mode = False

    def lamp(self, k):
        return "green"

    def supports_joint_path(self):
        return True

    def actual_arm_deg(self, m):
        return [0.0] * 7

    def move_busy(self):
        return False

    def cancel_move(self):
        pass


class JP:
    model = {"joints": [f"joint{i}" for i in range(1, 8)], "limits": [(-3.0, 3.0)] * 7}


root = tk.Tk()
root.geometry("1500x1000")
nb = ttk.Notebook(root)
nb.pack(fill="both", expand=True)
fr = ttk.Frame(nb, padding=6)
nb.add(fr, text="Agentic实机任务")
tab = RT.RealCupTaskTabUI(tk, ttk, fr, Pipe(), JP(), Cam(), log=lambda s: None, ask=lambda a, b: True)
root.update()

# G1
lp = tab.llm_panel
assert lp is not None, "LLM panel missing"
import NERO_V2_7_1_Agent as AG          # noqa: E402
assert set(lp.labels) == set(AG.LLM_PROVIDERS), lp.labels
assert str(lp.c_prov.cget("state")) == "readonly"
assert lp.b_refresh.winfo_manager() == "grid" and lp.c_dry.winfo_manager() == "", "refresh shown, dry run hidden"
assert tab.v_prov is lp.v_prov and tab.v_model is lp.v_model and tab.v_key is lp.v_key and tab.v_steps is lp.v_steps
lp.v_prov.set(lp.labels["deepseek"])
lp._on_provider()
vals = list(lp.c_model.cget("values"))
assert vals == list(AG.LLM_PROVIDERS["deepseek"]["models"]), vals
assert lp.v_model.get() == vals[0]
st = tab.settings() if hasattr(tab, "settings") else None
prov = next((k for k, v in tab.provs.items() if v == tab.v_prov.get()), None)
assert prov == "deepseek", prov
print(f"[G1] real page LLM panel: {len(lp.labels)} providers, DeepSeek models {vals}, refresh button, no Dry run")

# G2
class _BadAgent:
    def list_available_models(self, api_key=""):
        raise RuntimeError("HTTP 401 invalid key")
lp._agent = lambda: _BadAgent()
lp.refresh_models()
t_end = time.time() + 5
while time.time() < t_end and "失败" not in lp.v_status.get():
    root.update()
    time.sleep(0.05)
assert "读取模型列表失败" in lp.v_status.get() and "401" in lp.v_status.get(), lp.v_status.get()
print("[G2] a failing refresh shows: " + lp.v_status.get())

# G3
def buttons(w, out):
    for c in w.winfo_children():
        try:
            if c.winfo_class() == "TButton":
                out.append(c)
        except Exception:
            pass
        buttons(c, out)
    return out
bl = buttons(fr, [])
txts = [str(b.cget("text")) for b in bl]
assert "Clear Log" in txts and "Copy Log" in txts, txts
tab.txt.insert("end", "old line\n")
next(b for b in bl if str(b.cget("text")) == "Clear Log").invoke()
assert tab.txt.get("1.0", "end").strip() == "", tab.txt.get("1.0", "end")
tab.txt.insert("end", "new line\n")
tab.copy_log()
assert root.clipboard_get().strip().startswith("new line"), root.clipboard_get()
print("[G3] Clear Log empties the page log; Copy Log then has only the new lines")

root.destroy()
SNAP1 = {str(p.relative_to(ROOT)): H(p.read_bytes()) for p in ROOT.rglob("*")
         if p.is_file() and ".git" not in p.parts and "__pycache__" not in p.parts and "logs" not in p.parts}
assert SNAP0 == SNAP1, set(SNAP0.items()) ^ set(SNAP1.items())
print("[G4] release folder unchanged")
print("ALL V4.13.2 GUI TESTS PASSED")
