# NERO 项目开发与交接文档（V4.13.3 · 交接版）

> 本文件放在仓库根目录，名为 `AGENTS.md`（Codex 和其他开发 Agent 会自动读取）。
> 更新时间：2026-12-02。当前交付版本：**V4.13.3**（实机通用 pick & place 用 H1 V1 + 实机高度图；H1 V2 = V4.12 仍在代码里，用 `NERO_H1_PROFILE=V2` 选；只给 LLM 测量事实，见 H8）。V4.8.6–V4.8.11 是用户在别的开发会话里做的，本文件按它们的 CHANGELOG 补录（第二部分第 0 节）。仓库：`Xeon87/Agentic_Robot_Sim2Real_Experiment_Platform`，开发分支 `claude/charming-euler-eoqyme`。
> “用户”指项目所有者 Jimmy。文件分两部分：
> - **第一部分**：交接速览，给接手工程师先读，约 15 分钟。
> - **第二部分**：详细规则、不变量和逐版本记录。原文档持续追加，第 1、2、4 节仍然有效。
>
> 修改代码前，至少读完第一部分，再读第二部分的第 1 节（沟通规则）、第 2 节（开发纪律）、第 4 节（不变量）。

---

# 第一部分：交接速览

## H1. 项目是什么，现在到哪一步了

硬件是 NERO 7 自由度机械臂（AgileX，CAN）、一个固定主相机和一个腕部相机。软件是一个 Tk 控制台 `NERO_V312_Console.py`，里面有这些页：

- 仿真
- 实机NERO调试
- Camera调试
- Agentic实机任务
- Smol VLA实机任务

各任务的状态（截至 2026-11-12）：

| 任务 / 功能 | 在哪 | 状态 |
| :--- | :--- | :--- |
| 叠杯子 cups（原装夹爪） | Agentic实机任务 | 真机跑通过，用的是 `CK.OFFICIAL_PROFILE` 加实机保护。12-02 实机：鸡蛋被当成杯子、规划 19 次相同失败、编号跳到瓶子误报「杯子被推动」，V4.13.2 已改，待实机复测 |
| 鸡蛋入蛋托 eggs（原装夹爪） | Agentic实机任务 | 真机能完成，但偶尔要重试。V4.8.4–V4.8.5 改了夹持位置，现在端距约 13 mm，比原来更靠近蛋的中段，**还没在真机上复测**（见 H6-1） |
| 分拣 sort | Agentic实机任务 / 仿真 | 仿真可用。原装夹爪下，实机只做规划 |
| 桌面整理 tidy_desk（V4.8.3） | 仿真孪生 + Agentic实机 ④ | 只在 MuJoCo 孪生里验证过。实机 ④ 没在硬件上跑过 |
| Softfin 软指（V4.8.4） | 两个实机任务的夹爪下拉框 | 几何已接进算法，**真机完全没测**。叠杯子够不着，桌面整理的远排够不着 |
| Smol VLA | Smol VLA实机任务 | 示教采集、浏览、回放、训练入口已有。原装夹爪的 VLA 数据接口在 V4.8.2 改过，仿真里的官方夹爪还没做（“V4.8 第 3 部分”）。**原装夹爪的实机示教录制目前不能用**：示教模式下夹爪不执行命令，录到的夹爪值和实际不符（见 H6 第 0 项） |
| 通用 pick & place（V4.8.9–V4.9） | Agentic实机任务 ⑤ / 仿真 general_pick_place | V4.9：LLM 只拿测量事实（几何、`preview_grasp` 试算、执行实测），没有写死的技能。MuJoCo 孪生随机场景（测试替身推理，不是真 LLM）成功率见 H8。后端 GUI 仿真 + 真实 LLM（11-16，各 1 次）：gpt-5.6-luna 叠杯失败（没想到夹杯壁），gpt-6.1-sol / high 成功（33 次调用）。**12-02 真机（V4.13.1，gpt-5.6-luna）叠杯失败**：杯旁 423 mm 的假障碍（漏出的机械臂点）、约 40 次预览、夹住杯壁后被误判「掉了」在空中松手；V4.13.2 已改，待实机复测 |
| 运动规划 | — | 实机：V4.8.7 起默认 cuRobo IK（`NERO_V487_CuRobo_IK.py`，127.0.0.1:8765），不可用时回退 45 种子 FastArm；执行仍走 MoveIt `/execute_trajectory` + 路径围栏。SmolVLA / 训练前自动关掉 cuRobo 让出显存 |

## H2. 硬件和环境（已确认的事实）

**电脑**
- Ubuntu 22.04，RTX 4060 Laptop 8 GB。
- 控制台用 `/usr/bin/python3` 3.10（tk 8.6）。torch / ultralytics / pyrealsense2 装在 `~/.local`。
- ROS2 Humble + MoveIt。

**机械臂**
- NERO，固件 V1.2.1，接口 `can0`，用 pyAgxArm。
- **软件绝不自动使能**。使能只能由用户在「实机NERO调试」页手动做。

**夹爪**
- 当前是 NERO 原装 AgxGripper：**70 mm 行程版**，CAN 夹爪 ID 10（0x51A / 0x52A），只通过 pyAgxArm 控制。ROS2 驱动固定 `effector_type:=none`。
- SDK 力度 0.5–3.0 不是牛顿数。
- 开合速度由程序按 25 Hz 发中间目标来限制，默认 30–40 %。
- 用户还没做夹爪归零。
- SO-101（STS3215）仍然能通过开关切换，但用户已经不用了。

**夹爪选项**
- `NERO_V48_Gripper.CHOICES = ("so101", "agx_gripper", "agx_softfin")`。
- Softfin 的硬件类型仍然是 `agx_gripper`，区别只在设置 `agx.fingers = "softfin"`。
- **示教模式下的夹爪（2026-11-13 用户实测）**：①软件发的开合命令不执行（日志：命令照发，开口一直 69.7 mm；出示教模式后同一夹爪正常 0.15 ↔ 69.2 mm），「测试：示教模式下夹爪能动吗」也确认不跟随；②手指**可以用手开合**；③界面上的开口读数不变。原因未证实，推测：示教模式下机械臂按“主臂（leader）”工作，夹爪听手柄 / 主臂，反馈可能停发或改走 leader 帧（与 V3.21 关节角走 `/feedback/leader_joint_states` 类似）。
- 指尖到法兰的距离：原装 144 mm，Softfin 205.4 mm。

**固定主相机**
- RealSense D435i，序列号 261222075224。
- 启动默认 848×480 + Default。

**腕部相机**
- Innomaker 4MP UVC，装在用户自己的支架上（STEP V7.1：相机托架倾斜 30°）。
- 腕部手眼标定 link7→cam 约为 (+122.1, −53.7, −25.0) mm。
- 换 ArUco 纸后，**先重做腕部内参，再做腕部手眼标定**。

**用户数据目录（程序运行时只能写这些地方，不能写发布文件夹）**
- `~/Downloads/cameracalib/`（`NERO_CALIB_DIR`）放这些内容：
  - 手眼标定、内参、安全区
  - `teach_gravity.json`、`tidy_prefs.json`、`tidy_layout.json`
  - `carton_diag/` 诊断图、`vision_check/`
- `~/Downloads/objectmodels/` 放 YOLOE 原模型。精调模型在 `finetuned/<名字>/`，每个模型带一个 `model_card.json`。11-09 到 11-10 之间这个目录丢过一次，原因不明。用户已重新训练。
- LeRobot / SmolVLA 的全部内容放在卷标为 `EMBODIED_AI` 的移动硬盘的 `<盘>/nero_lerobot/` 下（`NERO_V44_Storage.py`）。硬盘不在时，大文件操作一律拒绝。

**用户场景的已知数值（从日志得到）**
- 安全区 `z_table` 比相机测得的桌面高 9–11 mm（办公室）。
- 蛋托规格：2×3，孔距 46 × 47 mm，高 30 mm，写在 `config/egg_carton.json`。
- 鸡蛋约 55 × 42 mm。

## H3. 怎么运行

```bash
./start_nero.sh            # 控制台
./start_nero.sh --real     # 直接打开实机NERO调试页
./start_nero.sh --no-vla   # 不建 Smol VLA 页（应急）
./start_nero.sh --sim      # 只跑仿真链路
```

用户报闪退时，要这三个文件：
- `logs/crash.log`
- `logs/stderr.log`
- `logs/native_crash.log`

## H4. 代码地图（V3.61 之后新增 / 现在常改的模块）

V3.60 之前的模块见第二部分第 5 节。文件名里的版本号是该模块**首次出现**的版本，不是最后修改的版本。

| 文件 | 作用 |
| :--- | :--- |
| `NERO_V312_Console.py` | 控制台主程序，`VERSION` 在这里 |
| `NERO_V313_Real_Robot.py` | 实机启动流程、`move_joint_path`（`/execute_trajectory` + 路径围栏）、`move_and_settle`。启动时会结束残留的 GPU planner 进程。`VERSION` 也在这里 |
| `NERO_V365_Real_Cup_Task.py` | **Agentic实机任务的核心**：`RealIO`、`RealCupTaskTabUI`、`RealEggSkills`（鸡蛋：选蛋 → 候选夹取方向 → IK → 围栏 → 搬运 → 立蛋插入 → 验证）、`_run_tidy`。鸡蛋常数集中在约 1110–1150 行 |
| `NERO_V366_Real_Cup_Yolo.py` | 实机识别，走 Camera调试页的 YOLOE 流水线。`missing_finetuned`：勾选的精调模型文件不存在时，任务日志里出 WARN |
| `NERO_V347_Yolo_Perception.py` | YOLOE 检测器，支持原模型和精调模型组合 |
| `NERO_V384_Object_Tracker.py` | 多帧跟踪、egg carton 6 孔定位 |
| `NERO_V48_Gripper.py` / `NERO_V48_Gripper_UI.py` | 夹爪抽象（SO-101 / AgxGripper / Softfin）：`set_choice`、`current_choice`、`is_softfin`、`tip_from_flange_mm`、速度限制；「实机NERO调试 → 夹爪」页 |
| `NERO_V481_Agx_Geom.py` | 原装夹爪和 Softfin 几何：`T_tcp_grasp(v)`、`boxes_in_G`、`finger_footprint_mm`、`egg_held_gap_mm`、`egg_offset_needed_mm`、`AgxToolModel`。`SOFTFIN` 字典来自用户的 CAD 文件 NERO_SoftFin_Adapter |
| `NERO_V4613_Tool_Collision.py` | 腕部支架和相机头的碰撞方块，用来检查与桌面的距离 |
| `NERO_V375_Collision_Check.py` | 碰撞预检：`agx_parts(v=)`、MoveIt `/check_state_validity` |
| `NERO_V362_Cup_Skills.py` / `NERO_V372_Sort_Skills.py` | 叠杯子 / 分拣技能。仿真和实机共用同一份代码 |
| `NERO_V483_Tidy.py` | 桌面整理意图层：规则 + LLM → 计划 → 预览 → 提问 → `TidyRunner` → 汇报 → 偏好记忆。`twin_tidy` 是 MuJoCo 孪生 |
| `NERO_V343_Scenes.py` | 仿真场景，含 `tidy_desk` 变体和 `set_sort_layout` |
| `NERO_V472_Wrist_Calib.py` | 腕部标定流程的修复。它在类上替换 V325 的方法，因为 V325 冻结、不能改 |
| `NERO_V464_Vision_Check.py` | 视觉精度验证：合爪悬停，由用户填 dx / dy |
| `NERO_V462_Teach_Gravity.py` | 示教栏。注意：NERO 驱动没有负载接口 |
| `NERO_V4_Console_Tab.py`、`NERO_V4_*.py`、`NERO_V44_*.py`、`NERO_V47_VLA_Tools.py`、`NERO_V474_Episode_Tools.py` | Smol VLA 页：准备、示教采集、Episode 浏览和回放、训练、执行、评估。推理在移动硬盘 venv 的子进程里 |
| `NERO_V4_Dataset_Recorder.py` | 示教数据记录。夹爪名写 "AgxGripper" 或 "AgxGripper-Softfin" |
| `NERO_GPU_Planner_Server.py` / `_Client.py`、`NERO_V71_Hybrid_GPU_Planner_Core.py` | cuRobo 规划服务（仿真；V4.8.7 起实机也用） |
| `NERO_V487_CuRobo_IK.py` | 实机 cuRobo IK：`ensure/stop_curobo_server`、`solve_pose` / `solve_chain`（FK 复核 + 45 种子回退） |
| `NERO_V489_General_Pick_Place.py` | 通用 pick & place（H1）：`GeneralPickPlaceSkills(io, profile="V1"/"V2")`（V1 7 个工具 / V2 9 个）、`GENERAL_TOOLS_V1` / `GENERAL_TOOLS`（V2）及各自的系统提示、`run_general_pick_place`（LLM 循环）、`SimGeneralIO`（后端）/ `TwinGeneralIO`（孪生，任意场景）、`ProbeVision` |
| `NERO_V413_Real_HeightMap.py` | V4.13 实机高度图：深度 + 掩膜 → `G49.HeightMap`（去机械臂、桌面平面、阴影上界、未识别障碍）、`side_fn_from_points`、`match_ids`（稳定编号）。由 `RealIO._general_heightmap` 调用 |
| `NERO_V49_Geometry.py` | V4.9 测量几何：`FingerModel`、`HeightMap`、`MjProbe`、`describe`、`preview_grasp`、`cloud_clearance`、`relations`。**不认识任何物体类别** |
| `NERO_V49_Random_Scenes.py` | V4.9 随机场景 + 任务 + 真值判成功（孪生用） |
| `NERO_V410_Household_Scenes.py` | V4.10 家居场景（固定 H1–H5 / 随机种子）、孪生、复位钩子；V4.11 真值检查 `evaluate` / `eval_hook` / `request_eval`、`parse_goals` |
| `NERO_V410_Console_Sim.py` / `NERO_V410_Sim_Bridge.py` | 控制台 LLM 设置 + 场景对话框；仿真窗口一侧的桥接（填 SimAgent 面板、任务文件通道、V4.11 每任务 LLM / stop / ready / stats） |
| `NERO_V411_Snapshot.py` | V4.11.2 DOE 结束时刻的截图：物理进程存的模型 + qpos，在单独进程里离屏渲染（egl / osmesa / glfw 依次试），PNG 用 zlib 写 |
| `NERO_V411_Sim_DOE.py` | V4.11 仿真 DOE：计划展开、判定分类、Wilson 区间、报告；`DOERunner`（状态机，tick 驱动，可用假仿真测试）；`DOETab`（控制台页） |
| `tests/v49_reasoner.py`、`tests/v49_random_eval.py` | 测试替身推理（只用工具返回值，不是 LLM、不进产品）+ 批量评测 |
| `NERO_V325_Camera.py` | Camera调试页。**冻结**，测试会校验 sha256 |

## H5. 修改和发布流程（每个版本都照这个做）

1. 复制上一版的平铺文件夹，命名为 `NERO_V4_x_y`。
2. 把版本号改成新版本，三个地方要一致：
   - `VERSION` 文件
   - `NERO_V312_Console.py` 里的 `VERSION = "V4.x.y"`
   - `NERO_V313_Real_Robot.py` 里的 `VERSION = "V4.x.y"`
3. 扩展老测试的版本白名单：
   - 在 `tools/dev/fix_whitelists.py` 的 `NEW` 列表末尾加上新版本号，再运行：
     ```bash
     python3 tools/dev/fix_whitelists.py .
     ```
   - 上一版测试里有一句断言版本号相等，例如 `assertEqual((v, C.VERSION, RR.VERSION), ("V4.8.5", ...))`。把它改成两句：
     ```python
     assertEqual((v, RR.VERSION), (C.VERSION, C.VERSION))
     assertIn(v, (...))
     ```
   - **漏掉这一步，很多 V3 测试一开头就会停。** V4.4–V4.6 出过这个问题。
   - `fix_whitelists.py` 只改含 `"V3.x"` 的元组，而且跳过 `startswith(` 的行。另外两种要手改（V4.9 时漏过）：
     - 只含 V4 版本的元组：`grep -rl '"V4.8.11")' tests | xargs sed -i 's/"V4.8.11")/"V4.8.11", "V4.9")/g'`
     - `startswith((..., "V4.8"))`：主版本号变了（V4.8 → V4.9）时，给这些行补上新的前缀。
4. 每个改动块加版本标记注释（`# V4.x.y ...`）。给用户看的日志用 `[OK]/[INFO]/[WARN]/[FAIL] [V4.x.y 模块] 中文说明` 的格式。
5. 新建 `tests/test_v4_x_y.py`。文件开头的 docstring 逐条写清测试项，并写清是用户哪次实测引出的问题。把这个测试和标记 grep 行加进 `tests/check_release.sh`。
6. 写 `README.md` / `CHANGELOG.md` 顶部的本版说明，并在本文件第二部分第 0 节末尾追加一段。
7. 运行回归，并和上一版的结果逐行对比。没有新增失败才能交付：
   ```bash
   bash tools/dev/run_tests.sh .       # 非 GUI，较慢（含 MuJoCo 孪生测试）
   bash tools/dev/run_tests.sh . gui   # GUI，需要 DISPLAY 或 xvfb-run
   ```
   **已知的老失败（V4.9 交付时，非 GUI）**：与 V4.8.11 原包完全相同的 17 个，V4.9 没有新增：
   - `test_v3_60`、`test_v3_61`、`test_v3_62`（文件哈希检查，对应文件后来被有意修改过）；
   - `test_v3_67`、`test_v3_68`、`test_v3_75`、`test_v3_76`、`test_v4_1`、`test_v4_2`、`test_v4_5`、`test_v4_6`、`test_v4_6_1`、`test_v4_6_4`、`test_v4_6_8`、`test_v4_6_9`、`test_v4_6_10`、`test_v4_6_13`：V4.8.5 时还是通过的，是 V4.8.6–V4.8.11 期间（别的开发会话）引入的，原因没查。**接手时应先查清**（见第二部分 V4.7.2 的教训：已知失败不能一直放着）。
   - GUI 测试在 V4.9 没重跑（V4.9 没改界面代码）；V4.8.5 时已知 `test_v3_56_gui` 失败。
   - 其余测试必须全部通过。
   - `tests/test_v4_8_3_twin.py` 需要 mujoco，跑一次要好几分钟。设 `NERO_V483_TWIN=quick` 只跑 W1。
8. 清理发布目录：
   ```bash
   rm -rf logs task; find . -name __pycache__ -exec rm -rf {} +
   ```
9. 重新生成 `SHA256SUMS.txt`。命令见第二部分 2.4 第 5 步。
10. 打包 `NERO_V4_x_y.zip`，保留 `.sh` 的可执行权限。
11. 推到 `claude/charming-euler-eoqyme` 分支。用户通过 GitHub 分支 zip 或附件下载。**不要把文件直接放进用户的文件夹**，用户自己下载、自己替换。

**离线测试要点**
- 测试绝不能读写用户的真实目录。
- 用 `NERO_CALIB_DIR` 和 `NERO_V368_TASK_DIR` 指向临时目录。
- ultralytics 一律用 `tests/v347_fake.py` 或 `tests/v381_fake_yolo.py`。
- 用户真实画面的离线复现数据在 `tests/data/`，例如 `v4612_real_carton.npz`。
- 鸡蛋规划的回归场景是 `tests/test_v4_8_4.py` 的 `T13.user_scene()`，里面是用户的腕部手眼参数和真实槽位。

## H6. 未完成事项（按优先级）

**V4.13.2 之后（等下次实机日志）**：
- 看 `[V4.13.2 REAL HEIGHT MAP] 不当障碍的高点` 和任务文件夹里的 `look_NN_*_top.png`：漏出的机械臂点有没有去干净、有没有把真实小物体当成机械臂点去掉（余量 3–7 cm 按 11:39 一次日志定的）。
- 夹爪空夹合拢读数要 < 0.6 mm，否则「掉了」判不出（用户还没做夹爪归零）；先在「实机NERO调试 → 夹爪」空夹合拢看读数。
- 标定提醒：12-02 两次都是倾斜约 1.3°、桌面 −12/−13 mm（估算物体位置偏约 18 mm），建议重做主相机手眼标定后再比较。
- 远杯（约 0.52 m）到底够不够得着：看 V4.13.2 规划日志里三段是否都搜完、`GRASP_UNREACHABLE` 是否写「all N tried」。

**V4.13 之后（上实机前后）**：
- 强飞点下容器开口可能量不出来（安全方向的失败），固定相机看不到箱底的收纳盒也一样；实机先核对 `open_cavity`。
- 替身里的飞点模型是假设的；真实 D435i 的飞点强度要从第一次实机日志里的 `flying_pixels_removed` 和物体尺寸判断。
- 第一次实机按 README「第一次上实机怎么做」：plan → hover → execute，先用乒乓球 / 塑料蛋。
- 原装手指伸不进 95 mm 纸杯，鸡蛋会从杯口高度落下约 10 cm：要么用开口更大的容器，要么换 Softfin 手指再评估。
- 实机跑完后，对比日志里 `[V4.13 REAL HEIGHT MAP]` 的倾角、未识别障碍，以及物体尺寸和实物是否一致。
- 真实 LLM 在实机上的成功率要用 API key 的机器跑。

**H1 V2（V4.12）之后**：
- 抓取 / 放置还没改写成运动片段的组合（现在只共用扫掠、IK、密集直线和安全停止检查）。
- H6 / H7 没在 GUI 仿真和真实 LLM 上跑过；下一次 DOE 可以加这两个任务行。
- 仿真夹爪的居中一步只在仿真里做；真机夹爪按位置合拢，实机上要先确认一侧先碰到时物体被推多远。
- `test_v4_8_9` 第 4 项（不可达目标在 3 s 内失败）在容器里新旧两版都是 2.5–2.9 s，负载高时会超时，属于不稳定项。

**Smol VLA 示教的夹爪问题（2026-11-13 发现，最优先；用户说先别改，下面是已分析好的方案）**

0. 现象和证据见 H2「示教模式下的夹爪」。代码里确认的两个问题：
   - `NERO_V48_Gripper.py` 的 `status()` 直接用 pyAgxArm `get_gripper_status()` 的**最后一帧**，不检查是否过时 → 反馈停了界面也显示旧值；`clamp()` 把“停在原位不动”判成 `held: True, how: stalled`（误报夹住）。
   - `NERO_V4_Dataset_Recorder.py` 的夹爪动作记的是**命令值**（norm 0/1，`示教夹爪独立指令`），不是实测开口 → 示教模式下录到的夹爪数据与录像不符，不能用来训练（用户那两次已放弃，没有保存）。
   - **下一步（等用户数据）**：用户在示教模式下采两段 CAN（`timeout 5 candump -L can0 > ~/teach_idle.log`，手指不动；`timeout 8 candump -L can0 > ~/teach_grip.log`，手动开合），并看夹爪页「反馈 xx Hz」和「已使能」灯。对比两段找随手指变化的 CAN ID。
   - 找到 leader 夹爪帧 → 示教模式下从它读开口：界面实时显示，录制记**实测开口**，用户用手开合即示教（首选）。
   - 没有帧在变 → A 方案：按空格时短暂退出示教（保持姿态）→ 夹爪动作 → 再进入，每次停顿约 1–2 s。
   - 两种情况都要做：读数超过约 0.5 s 未更新显示“夹爪反馈已停”、不误报夹住；录制时记录实测开口。
   - 可问 AgileX：拖动模式下夹爪能否接收 CAN 命令 / 有无固件开关。

**等用户在真机上验证或操作的（先问用户结果）**

1. **鸡蛋夹持位置复测（最重要）**：V4.8.5 的端距是按用户 11-12 的日志离线算出的，从 23 mm 降到 13 mm。要看真机日志里的 `egg_offset_mm` 和 `table_z_source`，确认鸡蛋不再滑脱。V4.8.4 的教训是：离线“修好”了，在用户场景里只从 24 降到 23。**改算法后，一定要用用户真实日志里的数值复核。**
2. 安全区桌面比相机桌面高 9–11 mm：建议快速复核主相机手眼标定，或者在安全区编辑器里把 `z_table` 改成实测值。代码只信任差值 ≤ 15 mm（`CARTON_TABLE_MAX_DIFF_M`）。
3. 原装夹爪归零：在「实机NERO调试 → 夹爪 → 归零向导」里做。
4. Camera调试页模型下拉框里，取消勾选车库时期的旧精调模型。
5. egg carton 识别不够准，需要补采数据。用户说“似乎没法直接补充照片了”，具体卡在哪一步还没问清。可能有关的线索：V379「拍一张」按钮的文字里有 emoji，而 Tk + libXft 遇到 emoji 会崩。
6. Softfin 的实测参数：`SOFTFIN_GRASP_FROM_TIP_MM`（目前 25）、夹住鸡蛋时的读数范围 `SOFTFIN_EGG_HELD_GAP_MM`（目前 8–46）。这些都在 `NERO_V481_Agx_Geom.py`。
7. 原装夹爪开合速度的实测（100 % ≈ 150 mm/s 是估计值）。

**已提出方案、等用户点头才做的**

8. 叠杯子「让开视线」：直线走廊经常失败，改为关节运动回 `ready_to_work`（`config/real_poses.json`）。
9. 日志“靠近底座内侧不可达”有误导，要改措辞。
10. 0 检出时把 YOLO 前几名候选打印出来，方便诊断。
11. **cuRobo 用于实机 IK（B 方案）**：FastArm 多种子都失败时，第二步调用 cuRobo。需要在实机环境起 GPU planner，并解决它与控制台进程、显存的共存。
12. 鸡蛋放不下时，自动“放回再换方向夹”（regrasp）。现在只提示用户“把鸡蛋转 90° 或挪近一点”。
13. 仿真里的原装夹爪 + Smol VLA 第 3 部分（数据和仿真）。
14. 用 `move_mit` 做软件零力拖动、补偿重力。用户说“暂时不动这块”。

**通用 pick & place（V4.9）待办**

15. **用真实 LLM 多跑几次**：容器里没有 API key，孪生成功率是 `tests/v49_reasoner.py` 替身推理测的。11-16 GUI 仿真各跑 1 次：gpt-5.6-luna 失败、gpt-6.1-sol / high 成功。要按模型 × 思考档位（× V4.9.1 可达性表）各跑 3–5 次统计；也可以考虑上次提的 A/B/C（壁厚、真实插入深度、合拢线上的材料段，都是事实）。请用户在 GUI 仿真 general_pick_place 用真实模型跑「Put egg_1 into cup_1.」「Pick up cup_1 and stack it into cup_2.」，看日志里 `preview_grasp` / `plan_*` 的调用和 `[V4.9 GENERAL] clamp` 行。
16. **实机感知没有高度图**：`RealIO.perceive_general` 只有检测框，V4.9 退化成「每个物体 = 实心盒子」（空心物体的杯壁夹法会被手指检查拒绝）。要做：用主相机深度点云生成 `HeightMap`（同一个 `describe` 就能用）。
17. **随机场景只在孪生里**：后端 GUI 仿真仍是固定的 general_pick_place。接入时注意后端冻结的 V2-44 R2 BASKET RIM 规则会削薄长壁（半长 ≥ 45 mm 的薄盒子，见 `SC.legacy_rim_hits`），以及 TF 名 `sim_obj_*`。
18. 仿真的夹持是球铰（CONNECT 在物体原点）：夹杯壁时杯子能绕杯口中心转，搬运时绕竖直轴转会甩起来——V4.9 搬运优先走保持姿态的直线。真机没有这个问题，但要注意仿真结论别直接套到真机。

19. **后端时间空档重同步（选项 E，等用户同意，要改后端）**：V4.9.2 GUI 运行里 J5 失控前，diag CSV 的仿真时间线有 2.3 s 空档（151.911 → 154.209 s），随后多行相同、力矩跳变、J5 力矩饱和并加速；之前已有 J5 抖振（qacc_act ±177 对命令 ±3），全程 hold = 1。空档原因未查明。V4.9.3 的奇异检查防不住这次事故。

20. **Sim DOE 页已交付（V4.11）**：`NERO_V411_Sim_DOE.py`，用法见 README 顶部。**还没在真实 GUI 里跑过**（容器起不了后端）。第一次跑建议先做 1 个任务 × 1 个模型 × 2 次，确认 ready / 任务通道 / 真值检查都正常（DOE 日志里每次运行都有「goals n/m」）。之后待做：①真实运行后看报告格式是否够用；②发散自动重启的阈值（现在 > 5 次安全停止）要看数据再定；③原通用场景 G0（鸡蛋 / 纸杯）还不支持 DOE（没有结构化目标）。
21. **夹持**：V4.10.2 起 GUI 仿真的 general / household 场景是 weld 刚性夹持（`SC.rigid_hold()` / `SC.wrap_activate_hold`），其他场景仍是球铰。孪生默认球铰，家居场景孪生默认刚性。工具用 `hold_kind` / `held_object_turns_with_gripper` 如实告诉 LLM。V4.10.3：weld 参数集中在 `SC.weld_params()`（solref 0.012 1、torquescale 1；环境变量 `NERO_V4103_WELD_SOLREF` / `NERO_V4103_WELD_TORQUESCALE` 可改）。0.02 / 0.3 会让一端夹住的遥控器下垂、插不进马克杯，不要用。
22. **桥接在真实后端界面上未实测**：找控件的测试用的是按后端布局搭的面板；用户启动后看日志 `[V4.10 LLM] settings from the console` / `[V4.10 TASK CHANNEL] watching`。

**已知限制（不是 bug）**
- 原装夹爪的 TCP 是 155 mm，可达范围很小：俯抓只到 x −0.34…−0.46 m、|y| ≤ 0.18。Softfin 再长 56 mm，所以叠杯子返回 `PLACE_UNREACHABLE`。
- 示教时 J7 可能被拖出限位，零力拖动不受 URDF 限位约束。录制时会报警，回放前会检查。
- 空格键夹爪：按键本身是好的（V4.6.11 的 bindtags 修复有效），每次都发出了命令；不动的原因是上面的示教模式问题。

## H7. 和用户合作的要点（详见第二部分第 1 节）

**回复方式**
- 用中文，简洁，先给结论再给依据。
- 用户说“先分析 / 先别改”，或者只是报告现象时：**只分析，给方案，等确认**。
- 不夸大：只在离线、替身或模拟上验证过的，要明确说“真机未验证”。
- 不要从单个读数推断硬件状态。新的判断规则要先用实测数据验证。

**代码硬规则**
- **Tk 控件文字不用 emoji**（Ubuntu 22.04 libXft 会段错误）。
- 工作线程不读写 Tk 变量。
- 不创建 `tkinter.font.Font`。
- **`NERO_V325_Camera.py` 冻结**。`NERO_V308`、后端 B 段等不变量见第二部分第 4 节。

**沟通习惯**
- 用户是机械博士，讲清“为什么”和“怎么验证”：点哪里、看日志里的哪个字段。
- 用户发来的日志是第一手数据。回复时引用里面的数值，例如 `egg_offset_mm`、`table_z_source`、`[V4.6.13 PLACE]` 的否决原因。

## H8. 通用 pick & place 的设计原则（V4.9，用户要求：不写死技能、不给经验、最大化利用 LLM 推理）

- **判断标准**：代码只报告测量值和安全约束，怎么抓、怎么放由 LLM 决定。新增任何东西前先问：这是事实 / 安全约束，还是策略 / 经验？后者不许写进工具说明、系统提示或默认值。
- **三类工具**：
  - 感知 `perceive_objects`：测量几何（中心 / 顶 / 底、主轴尺寸、俯视截面、侧面轮廓、开口空腔、物体间关系）+ 夹爪几何。
  - 试算 `preview_grasp` / `plan_grasp_chunk` / `plan_place_chunk`：机械臂不动，回报碰撞、各指垫在哪碰到什么、会把物体推多远、间隙、拒绝原因。
  - 执行 `execute_*` / `verify_and_park_chunk`：回报实测（接触、力、开口、物体动了多少、是否跟着升起、几何关系）。
- **规划 = 执行**（V4.9.1）：执行时会走的每段直线，规划时都用 `_dense_line` 按同样的密度和更严的余量（≥ 5°）检查；新加任何运动段都要照做。
- **允许写死的只有安全约束**：指尖离桌 ≥ 5 mm（`RT.TIP_PLAN_CLEAR_M`）、关节余量（规划抓取 ≥ 8°、放置 ≥ 5°，执行路径 ≥ 4°）、安全区、手指不许插进物体、搬运路径间隙 ≥ 5 mm。都在 LLM 能看到的结果里写明。
- **夹住的判断**：仿真 = `hold_active` 或两个指垫都接触；实机 = 夹爪自己的 `held`（没有时才用开口区间）。**不许再用「开口 ≥ 4 mm」判断仿真夹住**（V4.8.11 的根因）。
- **安全停止即停**（V4.9.3）：执行工具里每段运动后检查安全事件，发生了就返回 `SAFETY_STOP`，不许再自动换一种运动（V4.9.2 退回 `move_joints` 导致 18° 跟踪误差）。只有直线「执行前被拒」才可以退回关节运动。新加运动段也要照做（`_safety_hit` / `_safety_stop`）。
- **奇异位形**（V4.9.3）：NERO 的奇异位形是 J4 = 0（肘）和 J6 = ±90°（腕，J5 ∥ J7）；**J6 = 0 不是**。规划用雅可比最小奇异值 ≥ `SINGULAR_SIGMA_MIN`（0.08）检查（`_sing_check`，在 `_dense_line` 和关节空间搬运里）。
- **任务开始自恢复**（V4.9.3）：GUI 每次 RUN TASK 先 `recover_for_task`（STOP+RECOVER → 松夹持 → 回家 → J1 ±2° 探测，失败重试一次），只有仍不响应才报「restart the simulation」。
- **家居场景**（V4.10）：`NERO_V410_Household_Scenes.py` + `assets/household/`（GSO / YCB 扫描，来源和许可在 meta.json）。原装夹爪行程 **70 mm**（两指之间最多约 62 mm）。扫描只作显示，碰撞体不透明、放在 group 3（mj_ray 跳过 alpha 0 的几何体）。场景有固定 H1–H5 和随机种子，带结构化目标（仿真真值判定）。复位物品挂在 `SC.planning_rotated_boxes`（后端物理循环每 2 秒调用一次）。
- **后端整个文件被哈希钉死**（17 个测试 + test_v3_61/62/63/72 的去钩子哈希；V4.10.2 经用户同意改过一次并更新了这些哈希），没有用户同意不要改。要在仿真界面里加东西，从后端已经调用的外部模块挂（V4.10：`NERO_V359_Strategy.add_sim_strategy_tab` → `NERO_V410_Sim_Bridge`，按控件树找 SimAgent 控件）。
- **被夹物体的形状**（V4.10.1）：放置碰撞用的点云 = 侧面轮廓各高度的椭圆 + 感知占地轮廓里超出椭圆一个格子以上的部分（`_outline_ab`，内部字段，不发给 LLM）。不要退回固定 24 点椭圆：长方形物体的角会漏掉（遥控器宽度少算约 30 mm）。
- **只给事实**（V4.11）：工具结果里不再有 `recommended_next_actions`，也没有「先 perceive」「先看一眼」这类建议；note 只写测到了什么、怎么测的、哪些还没测。以后加字段也照此办：不写「应该 / 建议 / 先做」。
- **评测只认仿真真值**（V4.11 DOE）：成功 = 结构化目标在物理进程里检查全部达成。LLM 说完成、harness 到 VERIFIED 但真值不对，记为 `claimed_but_not_done`。仿真 / API 的问题记为「无法判定」，不算进成功率。
- **测试替身**：`tests/v49_reasoner.py` 是一段几何推理，只读工具返回值，用来离线验证「工具给的信息够不够」。它的规则不能搬进产品代码或提示词。
- **真实 LLM 评测**（V4.9.2）：`tests/v49_llm_eval.py`，用法见 README 顶部；替身评测加 `--noise` 模拟真机感知。
- **怎么跑评测**（需要 mujoco；容器里是 `scratchpad/mj` venv）：
  ```bash
  python3 tests/v49_random_eval.py 101 50 out.json
  ```
  V4.9 交付时的结果见第二部分第 0 节 V4.9 条。

---

# 第二部分：详细规则与历史（原文档，持续追加）

## 0. 逐版本记录（V3.13–V4.8.5，新版本在本节末尾追加）

NERO 7 自由度机械臂（AgileX）+ MuJoCo 仿真 + GPT Agent 做“鸡蛋放进蛋托”及通用操作任务。以下按版本记录每次的改动、原因和教训（早期条目里“当前状态”的说法以第一部分 H1 为准）。
- **已完成（V3.13–V3.58）**：CAN 驱动（固件 V1.2.1 `NeroFW.V121` 兼容）、ROS2 / MoveIt2、关节控制、示教平滑进出、待断电位置（Park Pose D）、3D 安全围栏（Fence + `z_table` + 路径碰撞检查）、固定主相机 D435i（Eye-to-Hand 6× 快速标定 + YOLOE-26 轮廓与局部桌面平面 3D 定位）、4 姿态碰点 TCP 标定、以及独立实机腕部广角相机模块 `NERO_V349_Real_Wrist_Camera.py`（双画面同屏、静止/清晰度门禁、TCP 准星投影、零先验 6 孔蛋托识别 `locate_egg_holder`、粗到精定位 `wrist_refine_target`、运动学锚定广角内参 + ChArUco 手眼一键联合标定）。
- **V3.59 / V3.60（阶段 1，已交付）**：`NERO_V359_Strategy.py` 45 项技能旋钮 + 技能名片 + 无夹爪多点悬停预演（V3.59）；V3.60 把默认技能 **EB** 改为严格还原 V3.58（悬停 100 mm、表格顺序 + 可信优先），加技能编号（EB/DP/HD/QH）、发布包运行时只读、仿真注入 6 个后端已有环境变量、仿真窗口技能页、每次仿真任务打分 `Y = s/(t*z)*100`。
- **V3.61（已交付）**：第三个仿真场景 `stack_cups`（叠杯子，RoboDojo；两只 16 oz 红色 party 杯）；新模块 `NERO_V361_Cup_Stack.py` 离线 MuJoCo 松手试验 + URDF 严格 6-DoF 可达性试验，得出技能 **CS**（Cup Stack）9 个旋钮（第 ⑥ 组，`wired="study"`，**尚无运行代码读取**）；技能页每个区域可折叠 + 一键全部折叠/展开；技能名称后带 `[XX]` 缩写（控制台与仿真窗口一致）。**后端未改，机械臂在仿真里还不会自动叠杯子**（待 V3.62 加后端工具，需先和用户确认接入方式）。
- **V3.62（已交付）**：叠杯子 Agent 技能 `NERO_V362_Cup_Skills.py`（6 个工具的技能契约 + 复用 `NeroLLMAgent` 通信层的 Agent 循环 + 后端适配 `BackendIO` + 无界面 MuJoCo 替身 `TwinIO`）；后端只在 RUN TASK 的已有 A2 块里加了 `stack_cups` 分支；杯子原点改到杯口中心（CONNECT 抓持锁定点在重心上方）；第 ⑥ 组 11 个旋钮由仿真技能读取。**只在替身里验证过，完整仿真链路和真机都还没跑过**。
- **V3.63（已交付）**：修复 V3.62 实测放置时 J7 越限急停——联合规划整条关节链路（`FastArm` 解析雅可比，从真实关节出发，J7 优先 ≥ 15°）、执行前逐点检查轨迹（不合格改关节空间）、先转腕再平移、急停即停 + `_v337_clear_latch` 解锁重试一次；新增固定主相机 D435i 杯子感知 `NERO_V363_Cup_Perception.py`（相机进程 `NERO_V331` 在 stack_cups 场景改跑杯子感知）。替身带 URDF 运动学 + 固定相机渲染。**完整仿真链路待用户复测，真机未验证**。
- **V3.64（已交付）**：新仿真场景 `stack_cups_so101`（叠杯子 · SO-101 夹爪，7 mm 转接环，绕法向偏转 45°），是 `stack_cups` 的变体：`active_scene()` 仍为 `stack_cups`（后端 / 相机进程 / 感知 / Agent 字节级不变），夹爪由 `NERO_V343_Scenes.gripper_variant()` 决定；新模块 `NERO_V364_SO101_Gripper.py` + `assets/so101/`（官方网格 Apache-2.0）；杯子技能加夹爪档案 `GripperProfile`（原夹爪 = V3.63 行为）。替身试验见 `config/cup_stack_study_v364_so101.json`。**安装尺寸是估计值（座面 37.5 mm、环 7 mm、−45°），完整仿真链路待用户复测，真机未验证；实物需加指垫**。
- **V3.65（已交付）**：控制台新 TAB「NERO实机任务」（`NERO_V365_Real_Cup_Task.py`）：叠杯子 · SO-101 的仿真技能 / 参数 / 夹爪档案 / LLM 工具契约原样用于实机（`RealIO` 只换眼睛、手臂、手）；SO-101 动指舵机 STS3215 驱动 `NERO_V365_STS3215_Gripper.py`（180° = 夹紧，位置控制 + 扭矩上限夹紧，无力闭环）；`NERO_V313` 新增关节路径执行（MoveIt `/execute_trajectory`，路径围栏检查）。运行档位 ① 规划预览 ② 悬停预演 ③ 实机执行。**只在替身和模拟舵机上验证过，真机未验证**。
- **V3.66（已交付）**：实机任务的杯子识别改用 Camera调试页的 YOLOE 物体识别流水线（`NERO_V366_Real_Cup_Yolo.py`：同一检测器对象 / 模型 / 置信度 / 取帧 / `fuse_depth` / `locate_objects`），在 YOLOE 实例轮廓上做锥面杯轴 + **轮廓顶边量杯高**（D435i 杯口丢深度，V3.65 实测深度杯高 99–108 mm）+ 单杯 / 已叠好判断；YOLOE 不可用直接终止，不退回颜色法；主相机监控框画轮廓 + 标签。**只在替身（假 YOLOE 轮廓）上验证过，真机未验证**。
- **V3.67（已交付）**：实机抓杯「先对准 → 原地转腕（两指连线沿杯子半径）→ 竖直降到预抓取点 → 两段下探（杯口上方 10 mm 复查）」（共用技能里由夹爪档案 `align_rotate_m` / `descent_stop_above_rim_m` 打开，仿真档案为 0 / None 不变）；实机固定指离杯壁 8 mm；实测安装参数 + 碰点标定指尖修正（`real_mount`）；倾斜可信度 + 夹爪遮挡（`occluded`）+ 失败快照；规划余量 4–8° 写明可执行；STS3215 空夹标定（`touch_deg`）。**只在替身上验证过，真机未验证**。
- **V3.68（已交付）**：实机抓杯“抓了再判断”（`lenient_pick`：下探后一律夹紧抬起，抬起后夹爪 + 相机两条一致才算成功；修复 V3.67 用陈旧倾斜值放弃夹取的 bug）；规划记住上次角度 + 全角度 30° / 10 s 预算；识别各步计时、自有 YOLOE 实例、只在失败时存快照；主相机画模型指尖 F/M 校偏转角；偏转角扫描；任务记录 `task/`（每个工具调用前后截图 + steps.jsonl + summary.txt）+ `[V3.68 STEP n]` 日志 + `[REAL TASK SUMMARY]`。**只在替身上验证过，真机未验证**。
- **V3.69（已交付）**：真机第一次完整套好（V3.68）后的加固：验证前让开视线（`clear_view_before_verify` + `RealIO.clear_view`）、以相机判断夹住（`camera_decides_grip`）、规划三候选取最优 + 统一 15 s 预算（`_plan_best_of`）、YOLOE 强制 GPU（`yolo_device`）、“在夹爪里”需在夹爪旁、运行速度档 1X–10X（`apply_speed`，关节 ≤ 72 °/s、杯边直线 ≤ 60 mm/s）、任务录像（`TaskVideo` → `task/…/task_video.mp4`）。**只在替身上验证过，真机未验证**。
- **V3.70（已交付）**：自动采集闪退修复（Camera 页「退出示教模式」的安全区切换 + 重绘放回 Tk 主线程，原来在后台线程里 → libX11 段错误）；控制台崩溃记录 `logs/crash.log`（faulthandler + 线程 / Tk 回调异常）；实机页日志镜像进 `logs/console.log`；实机参数「示教负载」（`--payload`，SDK 有 `set_payload` 等接口才发送，NERO 驱动 d90e234 没有 → WARN）。**真机未验证；示教松手回位是否由负载引起待用户确认**。
- **V3.71（已交付）**：`RealIO` 运动真到位才结束（`wait_still` + 到位超时 `ARM_NOT_AT_GOAL`）、按实测速度降速（`joint_cap_deg_s`，硬件 `speed_percent` 限速）、失败收尾（`recover_after_failure`：停稳 + 竖直升到 0.22 m）、围栏绕行（先升高）；共用技能（实机档案打开、仿真档案关闭）：识别漏检重试、规划余量 ≥ 8° 即停、放置前测夹着的杯子并修正偏移（`NERO_V366.held_geometry`）、叠好判断按目标位置单簇 + 比单杯高 4–40 mm（`stack_by_cluster`，可填实测套叠增量）；监视器实时同步任务识别（`on_perception`）；`start_nero.sh` 清 `CUDA_VISIBLE_DEVICES`。**只在替身上验证过，真机未验证**。
- **V3.72（已交付）**：第 5 个仿真场景 `sort_items`（香蕉 / 苹果 / 鼠标 / 粗马克笔 → 左红框 / 右蓝框，SO-101 夹爪，场景本身带 `"gripper": "so101"`）；新模块 `NERO_V372_Sort_Skills.py`（`SortSkills` 继承 `CupSkills` 的运动 / 安全代码：observe_scene / pick_object / place_in_box / check_bins / return_to_safe_pose，LLM 按提示词从标签判断类别）；物体原点 = 顶面中心 + 隐形配重（后端 CONNECT 锁定点是球铰）；后端只在 RUN TASK A2 钩子段里加 sort_items 分支；只支持仿真真值位姿。**只在替身里验证过，完整仿真链路待用户复测**。
- **V3.73（已交付）**：sort_items 首跑失败修复——后端 `object_pose(name)` 查 `sim_obj_{name}`，所以 `SortBackendIO` 必须传去掉 `obj_` 的名字（`tf_name`）；测试替身 `tests/v372_backend_twin.SortCore` 严格按后端规则查 TF；分类得分按 Agent 处理过的物体。**只在替身里验证过**。
- **V3.74（已交付）**：实机杯子识别“几何只测量、不下结论”（`NERO_V366` 默认不按杯高分类，`classify_by_height=True` 才用 V3.66 分档）+ LLM 看图复核（新模块 `NERO_V374_Vision_Review.py`：带编号轮廓的主相机画面 → 所选模型，回答单杯 / 已叠好 / 不是杯子 / 在夹爪里；只在关键识别时刻；按布局缓存）+ “在夹爪里”需夹爪下到杯子高度 + 桌面偏差提示。**用户原则：不要加画蛇添足的判断准则；几何只量位置和尺寸，“是什么”交给看图的 LLM**。**看图复核未连真实 API；真机未验证**。
- **V3.75（已交付）**：sort_items 框缩小外移（内 23 × 17 cm、壁高 5 cm、中心 y = ±0.28，离物体 ≥ 7 cm）+ 放入前按物体占地检查放不放得下（`sort_item_footprint`）；新模块 `NERO_V375_Collision_Check.py`：候选抓放姿态先做 MoveIt `/check_state_validity`（全部碰撞对）+ SO-101 粗略盒子检查，MoveIt 拒绝时日志 `[V3.75 MOVEIT]` 写碰撞对；**MoveIt 机器人模型仍是原装 AgileX 夹爪**（`effector_type:=agx_gripper`），只有它的夹爪连杆碰、SO-101 与 link0–7 都不碰时，`SortBackendIO` 执行技能自己逐点检查过的直线路径（`NERO_V375_SO101_OWN_PATH=0` 关闭）；替身加同一套碰撞检查，`tests/v375_moveit_twin.py` 模拟 MoveIt。**SO-101 新转接环：偏转默认 0°（原 −45°）**，实机旧设置（无 `mount_rev`）打开时迁移一次（偏转 +45°、指尖修正清零）。**只在替身和 MoveIt 模拟里验证过；仿真链路待复测，真机未验证**。
- **V3.76（已交付）**：V3.75 仿真复测后的修复：夹着物体搬运时 MuJoCo 发散（关节 5 / 7 RUNAWAY）→ 分类场景 SO-101 指垫改软（`soft_pads`，solref 0.006；叠杯子不变）+ 持物运动慢 3 倍（`HELD_SLOW`）；后端冻结的 `V2-44 R2 BASKET RIM` 会把旧鸡蛋篮附近的薄盒子削到 14 mm → 框壁在 MuJoCo 里拆成半长 < 45 mm 的短段（`sort_bin_geoms`，MoveIt 仍用整墙，`legacy_rim_hits` 复刻规则供测试）；安全停后按夹爪 + 物体实际位置对齐（`_v376_sync_held`，`ITEM_DROPPED_IN_BOX` / `ITEM_DROPPED`），打分按最后位置；开始前低于 0.30 m 先竖直升高再回家（`v376_clear_start`）；**SO-101 偏转默认 −90°**（用户：上下开合、动指在上；“俯视顺时针 90°”与“动指在上”换算后相反，渲染 A/B 对比图后用户选 A = −90°；+90° 时 J7 ±90° 下叠杯子不可达），实机设置 `mount_rev` V3.76 迁移；`start_nero_sim.sh` 限时停止（`v376_stop` INT→TERM→KILL）+ 控制台倒计时。**发散只做了缓解、未拿到 diag CSV 确认；只在替身和 MoveIt 模拟里验证过，真机未验证**。
- **V3.77（已交付）**：新模块 `NERO_V377_Stale_Procs.py`（`classify` / `stale_procs` / `stop_procs`，控制台「启动仿真」前弹窗列出并关闭残余进程，`start_nero_sim.sh` V3.07 检查也改用它）；sort_items：`SortBackendIO.move_line` 自己的直线路径手腕边走边转（`_turning_segment`，与规划 / MoveIt 一致），MoveIt 因关节路径检查拒绝时也可用（MoveIt 确认机械臂连杆不碰）；夹物动作每个关节余量 ≥ `HELD_MARGIN_DEG` = 10°（`margin_rejects`）；安全停结果带 `trip_reason` / `closest_joint_limit`（`BackendIO.v377_trip_info` 读 `NERO_DIAG_DIR/diag_trip_*`，叠杯子同样）。**只在替身和 MoveIt 模拟里验证过；仿真链路待复测，真机未验证**。
- **V3.78（已交付）**：V4 准备工作第四组“感知精度”第 0–1 步（用户只有 D435i）：独立工具 `NERO_V378_D435i_Bench.py`（`profile` 锁定曝光 / 增益 / 白平衡 / 60 Hz → `NERO_CALIB_DIR/d435i_profile.json`；`noise` 5 种深度处理对比；`accuracy` ChArUco 板为坐标系 + Camera 页同一套 YOLOE + `YP.locate` 测鸡蛋中心误差；`capture` 训练图 → `~/Downloads/objectmodels/datasets/`）。Camera 页 / 后端未改（下一版让 Camera 页启动时套用这份参数）。**没有在真实 D435i 上运行过**。
- **V3.79（已交付）**：Camera 页「相机信息」→「保存相机信息」右边「相机高级测试」窗口（`NERO_V379_Camera_Lab.py`，用 Camera 页的相机线程 `run_on_device` / `collect_depth`）：① 相机参数（保存并锁定 → Camera 页每次连接自动套用，深度预设仍按 Camera 页）② 深度噪声 ③ 定位精度 ④ 采集 + YOLOE 自动标注 + 框级复核（`BoxEditor`，改框后 `recompute_outline`：YOLOE 轮廓裁到框内 → GrabCut → 框）；数据集 `<root>/classes.json` + `<类别>/images|labels/{train,val}` + `meta/` + `depth/`，每 5 张 1 张 val。V325 哈希因此更新（tests 61–79）。**没有在真实 D435i / YOLOE / Tk 上运行过**。下一版 V3.80：训练 / YOLOE 精调 + 量化评估（固定验证集 mAP、召回、3D 误差对比）+ 生成可在 Camera 页选用的模型。
- **V3.80（已交付）**：相机高级测试 4 项改进（仍在 `NERO_V379_Camera_Lab.py`，标记 `V3.80 CAMERA LAB UPGRADE`）：① `autotune`（工作区 ROI、曝光 = 闪烁周期整数倍、亮部 p99.5 < 245、最低增益到平均 110–150；反差大时以白色物体不过曝为先）+ 命名参数组 `cameracalib/d435i_profiles/` + 连接时自动套用 + `lighting_check`（亮度变化 > 20 % 提示重调；V325 只多传 `src=self`）② 表格用 `CAM.treeview_style` + `noise_verdict`（D435 理论 z²·0.08/(f·B)、平整度、最佳处理与代价、换算到 750 mm）③ 任意物体（`locate_fn`：一般物体 `locate_objects` + 高度误差 / 蛋形 `locate`）④ 类别清单（无默认类别、勾选的全部标注、当前类别 = 子文件夹、每类建议 150 张）。**没有在真实硬件上运行过**。计划见 8.5 / 8.6。
- **V3.81（已交付）**：相机参数文件另存 / 打开（`save_profile_file` / `load_profile_file`）；新模块 `NERO_V381_Yolo_Train.py` = 相机高级测试「⑤ 训练 / 评估」：`scan` / `class_table` / `plan_dataset`（默认只用已复核）/ `export_dataset`（`<root>/_runs/<run>/dataset`，硬链接 + 重映射标签 + data.yaml + manifest）→ 子进程 `job`（`YOLOEPESegTrainer`；快速 = `linear_probe_freeze` 只训 *cv3 分支最后一层，完整 = 不冻结；`progress.jsonl` 事件、`STOP` 文件停止、90 s 后强杀）→ `evaluate` / `compare`（自写匹配：同一份 val，原模型 set_classes(类别名) vs 新模型自带类别，识别率 / 精确率 / 误检每张 / AP50 / AP50-95 / 轮廓 IoU / ms，结论 better / same / worse + 验证集太小）→ `save_model` 到 `finetuned/<名>/`（模型 + `model_card.json`，**V3.82 才接入 Camera 页 / 实机**；精调模型绝不能再 `set_classes`）。V325 / 后端未改。测试用 `tests/v381_fake_yolo.py`（真实子进程 + 假 YOLOE）。**没有在真实 ultralytics / GPU 上训练过**。
- **V3.85（已交付）**：主相机手眼标定加固（`detect_aruco` 红外深度平整簇采纳门限放宽至 25%，抗长曝光白纸晕光；`calibrate()` 增加运动学探针步纯平移尺度反算 + 1D 最优尺度网格搜索自校准，消除 PnP 边长/光照晕光带来的尺度放大，自动恢复 1:1 公制尺度，留一残差恢复至合格线内；标定结果记录 `scale_factor`）。**没有在真实硬件上运行过**。
- **V3.84（已交付）**：主相机多帧目标跟踪与抓前重检（新模块 `NERO_V384_Object_Tracker.py`：固定 ID 关联、EMA 平滑、>15 mm 位移即时重置、抓前重检 ≤3 mm 通过 / 3–15 mm 微调 / >15 mm 中止）；`egg carton` + `egg` 精调模型联合定位 6 孔坐标（`slot_1..slot_6`）与空满状态（`BUILTIN_SYNONYMS` 含 `egg holder, egg tray, carton, tray`）；桌面平面基准锁定（`table_plane_lock.json`）与 >3 mm 漂移监控；视觉定位页新增「▶ 10帧对比评测」按钮量化输出单帧 vs 多帧滤波跟踪的抖动下降率、ID 跳变与 6 孔一致率。**没有在真实硬件上运行过**。
- **V3.83（已交付）**：GPU 自修复（`start_nero.sh` 启动前子进程预检，休眠唤醒后 `torch.cuda` 故障自动重载 `nvidia_uvm`，控制台「修复 GPU」按钮，训练子进程预检与报警）；组合模型（`v_ymodel` 用 `;` 分隔多模型；修复 `finetune_covers` 宽松匹配 bug，严格小写/单复数一致；`Camera调试` 页视觉定位模型单选下拉框改多选 Menubutton，原模型锁定选中，精调模型默认全选；`YoloEDetector.detect` 自动按物体分配提示词，精调模型固定类别不调用 `set_classes`，原模型文字提示补齐未覆盖物体，IoU ≥ 0.5 框去重，标记模型来源；⑤ 第 5 步「应用到 Camera调试 页」改为追加精调模型，「恢复原模型」清空精调模型；④ 采集标注增加“组合模型”选项）；深度滤波接入（Camera调试页可选“滤波 + 5 帧中值 / 10 帧中值”）与蛋表面到几何中心换算。**没有在真实硬件上运行过**。
- **V3.82（已交付）**：精调模型接入（**只改 V347**：`list_models` 列出 `finetuned/<名>/<文件>`、`finetune_card` / `finetune_covers` / `finetune_base_path`、`is_pf_model` 对精调模型为真 → 固定类别不 `set_classes`、`YoloEDetector._route_untrained` 把精调模型不认识的物体交给原模型并去重叠框；V325 / V366 字节未变）+ ⑤ 第 5 步「应用到 Camera 页 / 恢复原模型」；标注辅助（`DEFAULT_SYNONYMS` / 每类提示词 `class_prompts`、`AUTO_CONF` 0.10 找框 + `ACCEPT_CONF` 0.30 确认，低分 = `candidate`（不进标签 / 训练 / 计数，双击 / 回车确认，复核时丢弃）、来源：文字 / 视觉样例 `vp_ref` / 精调模型、`merge_relabel` 重新标注、实验窗口自己的检测器 `_ldet`）；曝光（`roi_stats` 镜面亮斑 `spots` / `p995_ex` / `sat_large_pct`、`mean_lo` 可调、`autotune` 伽马、B378 `apply_profile` 支持 `gamma`）；训练 1280（批 4 / 2），评估按 `YP.IMGSZ`。**没有在真实硬件上运行过**。
- **用户的 V4 准备清单（22 项，8 组；SmolVLA 接入前的准备）**：当前先做第四组（感知精度：YOLO 微调、D435i 深度处理与蛋中心换算、两路相机分工与跟踪）；顺序：第 0 步（照明 / 相机参数 / 精度测试）→ 深度 → 两路相机 → YOLO 微调（必须在相机参数固定后采图）。仿真 sort_items 不再细调抓取规则（V3.77 后结论：主要卡在仿真里 SO-101 的物理稳定性与 MoveIt 夹爪模型）。
- **已和用户确认的后续路线（V3.79 起，原 V3.78 → V3.80 顺延，可能被 V4 准备清单替代）**：仿真页用“任务登记表”按场景固定提示词 / 快捷按钮 / 工具调试栏（A2 钩子事后调整，不动后端冻结部分）；**实机页做成真正通用**：通用识别（任务提取物体名 → YOLOE + 深度 → 物体 / 容器 / 颜色 / 尺寸 / 关系；**用户要求开启“把相机画面发给支持看图的 LLM”**辅助识别）+ 通用动作库（observe / pick / place_into / place_on / place_at / verify，仿真与实机共用，仿真 sort_items 改用它）+ 专用技能库（叠杯子等带技能卡，由 LLM 选择）+ 档位 ①②③ 在运动层统一实现（② 统一截断到悬停高度）。V3.78：通用识别 + 实机新外壳（只开 ①）+ 仿真登记表；V3.79：通用动作库 + 实机 ②；V3.80：实机 ③ + 检查 + LLM 选专用技能。叠杯子必须保持不退化（V3.65–V3.71 测试原样通过）。
- **接下来的核心路线（V3.81 起，再顺延；先请用户在实机上按 ①→②→③ 复测叠杯子）**：遵循**“一套大脑、两套身体（仿真与实机除眼睛和手脚外 100% 通用）”**原则，将算法拆分为**“铁打的底层骨架 + 可拨动的控制旋钮（Control Knobs / Strategy Profile）”**，通过**带噪仿真自动寻优试验（DOE / 贝叶斯优化）**自动搜索各场景鲁棒最优参数包，并按 `纯视觉干跑 → 5 cm 悬停预演 → 实机柔顺抓放` 稳步完成真机迁移。

- **V4.0–V4.3**：双路径平台（Agent + 传统技能 / LeRobot + SmolVLA），控制台新页「VLA / LeRobot (V4)」；V3 的 Agent + 传统技能已能实机叠杯子、夹鸡蛋。
- **V4.4（2026-11-08）**：用户本机磁盘不够，**LeRobot + SmolVLA 的一切（venv、uv 的 Python 3.12、HF 缓存、smolvla_base、示教数据、导出的 LeRobotDataset、lerobot-train 训练输出、日志）都放在卷标 `EMBODIED_AI` 的移动硬盘 `<盘>/nero_lerobot/`**（`NERO_V44_Storage.py`）。控制台进程（/usr/bin/python3 3.10）**不导入** lerobot / 硬盘上的 torch；SmolVLA 推理在 `NERO_V44_SmolVLA_Worker.py` 子进程（硬盘 venv 的 Python，`-I`，去掉 ROS PYTHONPATH）。硬盘不在时大文件操作一律拒绝，不许写到本机磁盘。LeRobot ≥ 0.5 需要 Python ≥ 3.12（默认用 uv 把 3.12 装到硬盘；失败退回系统 3.10 → LeRobot 0.4.4）。

- **V4.5（2026-11-08）**：实机鸡蛋任务（`RealEggSkills`）修正：夹蛋时测量蛋心在夹爪系的位置并在放蛋时复用（旧常数 `EGG_HELD_CENTER_Y_M=8.5 mm` 是错的，实际 ~20 mm），鸡蛋**下端**对准槽心，先试 ±90° 立蛋，转腕前腕部相机俯视复测槽位；蛋托槽位由深度凹坑拟合（`refine_slot_grid`，可选 `config/egg_carton.json` 实测槽距）。**安全区 z 检查的工具点是 SO-101 最低指尖**（不是胶垫中心）：规划 ≥ 桌面 + 5 mm，执行 ≥ 3 mm；桌面取相机 / 安全区较高者，差 > 15 mm 拒绝。V4.4 闪退加固：SmolVLA 加载不在 Tk 主线程，`os.environ` 只在主线程写。

- **V4.5.1（2026-11-08）**：用户的 V4.5 控制台启动即段错误（Tk 内部，VLA 页第 0 区创建控件时）。VLA 页改为第一次打开才创建，`./start_nero.sh --no-vla` 可完全跳过；该页去掉全部 emoji（Ubuntu 22.04 libXft 2.3.4 + 彩色 emoji 是最可疑原因，未证实）。**GUI 文字不要再用 emoji。**

- **V4.6（2026-11-08）**：SmolVLA 页——未用 NERO 数据微调的模型（smolvla_base 6 维 / 内置替身）**禁止在实机执行**；没有视觉 / 目标检查时结果是 `unverified`，不许报成功；所有按钮要有状态灯和开始 / 结束日志；急停按钮必须始终可见。鸡蛋任务——两个相机对鸡蛋位置不一致时复看确认，否则停止；夹偏（指尖距离 < 蛋宽 − 8 mm）重夹一次；下插严格到位（2 mm / 1° / 0.5°）否则不松开；槽位在夹蛋前用空爪腕部相机测（圆形暗坑 + 相邻槽检查）。用户 V4.5.1 那次的数据：腕部比主相机偏 18 mm，主相机手眼标定需要在工作区重新做。

- **V4.6.1（2026-11-08）**：V4.6 鸡蛋三道保险全部依据了未验证的假设，导致三次失败（夹住又松开）。规则：**夹偏按实测基准 `held_gap_mm`=26.5 mm（SO-101 正常夹住鸡蛋的读数，不是蛋宽）判断，默认只记录**；腕部相机对鸡蛋的读数只记录（白蛋放在白色标定纸上无法识别）；夹蛋前看槽默认关闭；腕部识别排除夹爪区域和过曝画面。页面名：「Agentic实机任务」（原 NERO实机任务）、「Smol VLA实机任务」（原 VLA / LeRobot (V4)），后者复用前者的相机监控绘图（`CameraMonitorMirror`）。**新增版本号时必须同步扩展测试里的版本白名单**（V4.4–V4.6 漏了，很多 V3 测试一开头就停了）。**不要从单个读数推断硬件状态；新判断规则要先用实测数据验证。**

- **V4.6.2（2026-11-08）**：两个实机任务页都有同一排「进入示教模式 / 退出示教模式 / 高级」（`NERO_V462_Teach_Gravity.TeachBar`，与「实机NERO调试」页同一调用，退出保持当前姿态）。「高级」= 示教重力补偿：档位或自定义质量 + 质心，存 `NERO_CALIB_DIR/teach_gravity.json`，与参数里的「示教负载」同一设置；自定义质量只发给参数名明确是质量的驱动接口，否则发档位并在日志说明。用户现象：SO-101 + 小支架 + USB 相机，示教时下压后回弹 = 补偿偏大。**NERO 驱动是否有负载接口仍未知**——让用户点「检测驱动接口」再决定。Smol VLA 页日志在最下方全宽 + Copy Log；Agentic 页 Copy Log 必须先于拉伸的日志框打包。

- **V4.6.3（2026-11-08）**：V4.6.2 鸡蛋任务中控制台 C 层 abort（Tk 主线程）。规则：**工作线程不许读写任何 Tk 变量 / 控件**（`real_cfg()` 在工作线程只返回主线程快照）；`tk.Tk()` 前 `XInitThreads`；`start_nero.sh` 把 stderr 写进 `logs/stderr.log`。用户再报闪退时**要 crash.log + stderr.log 两个文件**。跨线程 Tk 探针方法见 CHANGELOG V4.6.3。

- **V4.6.4（2026-11-08）**：用户发现鸡蛋放蛋托偏得很远。代码确认：插蛋前**没有任何相机复核**，槽位只来自主相机（V4.6 起删掉了腕部修正）。用户决定先**实测验证视觉精度**：Camera调试 →「视觉定位」页底部「视觉精度验证」（`NERO_V464_Vision_Check.py`）——合爪，爪尖停在目标顶端上方 10 mm；① 只主相机 / ② 只腕部 / ③ 主相机 + 腕部辅助；用户肉眼判断后填 dx / dy。**改放蛋策略之前，先看用户用它测出来的数据**（`NERO_CALIB_DIR/vision_check/*.csv`）。用户原话："能不能插进去我能凭经验判断，我是人类。"

- **V4.6.5（2026-11-08）**：面板修复。①**不要在一个操作里缓存另一页的硬件对象状态**（夹爪连接要在点击时读）。②**Camera调试 页高度被左侧相机监视（777 px）占满，任何给「视觉定位」页加高的改动都会把底部 Camera 日志压没**：改界面后要量 `winfo_height`，不能只看控件是否可见。

- **V4.6.6（2026-11-08）**：用户实测"偏一个蛋短轴半径以上"。原因：用户的蛋托是 **2×3、孔心距 46（3 孔方向）× 47 mm（2 孔方向）**，旧的零先验推断从没认对（猜成 1×3 / 3×3 / 3×4，外框比真实宽约 30 mm）。现在 `config/egg_carton.json` 固定 `carton_grid` + `slot_pitch_mm`，用"碗形"模板拟合；每次识别存诊断图 `NERO_CALIB_DIR/carton_diag/`。**不要再让程序猜蛋托行列；新数据先看诊断图。** 闪退：V4.6.5 在 Tk 主循环段错误（无 Python 帧）；现在 `logs/native_crash.log` 记 C 调用栈（gcc 编译的 LD_PRELOAD 小库），Tk 输入法默认关（怀疑 XIM，未证实）。**用户再报闪退时要 crash.log + stderr.log + native_crash.log。**

- **V4.6.8（2026-11-08）**：用户发现：每次悬停前重新识别、悬停 50 mm 时就对准了。所以「视觉精度验证」默认悬停前重新识别。用户实测：鸡蛋已经放进槽里，程序却判失败。现在按"槽心凸起"判定（在全部深度像素里量，不只是蛋托轮廓），并和放蛋前对比；看 2–3 次。新需求：**连续抓 6 个鸡蛋放进空槽**（`fill_carton_episode`，任务写「全部入托」）、**Try harder**（每一步换策略重试）、监控标签精简、Camera调试 页整页滚动。版本号跳过 V4.6.7（用户直接要 V4.6.8）。

- **V4.6.9（2026-11-09）**：Smol VLA 页：用户说"混乱、拥挤"，夹爪示教按钮没用，回放机械臂不动。原因：①录制 / 回放时后端是「仿真替身」，回放只在仿真里跑；②夹爪示教按钮只改录制的数值，不驱动 SO-101。现在：顶栏（后端 / 策略 / 控制权 / 急停）+ 5 个子页 ① 准备 ② 示教采集 ③ 训练 ④ 执行 ⑤ 评估 / 高级；实机后端下夹爪按钮和**空格键**驱动真夹爪；实机回放 `replay_episode_real`（按夹爪切换分段，每段一条带时间的关节路径）。叠杯：用户说"叠之前确认和调整后偏得更多"——搬运时目标杯被挡，重新关联到别的轮廓；现在**目标杯位置在搬运前固定**，腕部同心修正单次 ≤ 10 mm、总共 ≤ 12 mm。LLM Try harder：失败结果去掉 stop_and_report 并附具体换策略建议，LLM 提前收工时最多追问 3 次。D435i 深度稀疏（用户 1280×720 + High Accuracy）：日志打印蛋托 / 杯子轮廓深度覆盖率；模板≥约 10% 覆盖仍可拟合；退回外框中心时也存诊断图。建议用户改 848×480 + Default。

- **V4.6.10（2026-11-09）**：用户实测：鸡蛋放进去了，验证却判失败；随后任务停止，用户认为"不够 try harder"。原因：①蛋托重新拟合后转了 37°（深度覆盖只有 1–13%），槽号整体换位，验证按槽号去看了别处。②"抬高再看"的直线运动失败，三次看的是同一画面。③任务说法 `Put the eggs into the empty slots, one by one.` 没触发连续模式。④**鸡蛋 / 分拣任务一直走固定流程，从不经过 LLM**，总结里却写 "(LLM)"。用户决定：鸡蛋任务保持固定流程（A）；相机无法确认、但夹爪已空且原位置没有鸡蛋时，记为"大概率已放入（未确认）"，继续放下一个，总结显示黄色 UNCONFIRMED。现在验证以**松开点**（实测关节）为准，并沿用放蛋前的槽位；抬高失败改用关节空间运动；验证失败后用腕部相机看松开点；本次任务放进去的蛋，在后续识别里保持其槽位被占。主相机启动默认 **848×480 + Default**（彩色流和内参不变，手眼标定照用，做一次快速复核即可）。

- **V4.6.11（2026-11-09）**：Smol VLA 示教采集。①界面卡顿：每帧 2 张 640×480 原图都存在内存里（约 37 MB/s），停止时还在 Tk 线程里压缩保存；界面线程每 0.2 s 读一次夹爪串口、episode 列表文件。现在图像经后台线程写入本地磁盘临时文件（`~/.cache/nero_record_spool`，**分辨率不降、无损**——用户要求"不要着急降低采集数据的质量"），保存在后台线程里进行；夹爪状态每秒最多读 5 次；Tk 只看缓存值。②开始录制自动进入示教模式（控制器确认后才开始录），停止时自动退出（保持姿态）。③放弃的 episode **直接丢弃**（用户决定）；保存日志写出移动硬盘上的文件路径。④**空格键 bug**：ttk 按钮被点过后会保留键盘焦点（`ttk::clickToFocus`），Tk 自带的 TButton `<space>` 绑定会按下这个按钮——在「开始示教录制」之后按空格等于停止录制，在「夹紧」之后按空格会同时发出两条夹爪命令。现在本页所有控件的 bindtags 最前面加 `NeroVLASpace`，处理后返回 "break"。⑤示教时 J7 / J4 抬头：pyAgxArm 的 **NERO 驱动根本没有负载接口**（`set_payload` 只在 Piper 驱动里），所以「高级」里的补偿质量从来没有发到 NERO；固件的拖动模式用的是固定的内部模型。用户不要配重，要求彻底解决 → 方案是用 `move_mit`（kp=0，kd 小量阻尼，t_ff = 由 `get_motor_states().torque` 实测辨识出的重力力矩）做软件零力拖动，**等用户确认后再做**。

- **V4.6.12（2026-11-09）**：用户确认：诊断图里的槽位红圈落在**槽和槽之间的隔梁上**，所以鸡蛋要么滚进旁边的槽，要么掉到外面。用用户上传的真实画面（`tests/data/v4612_real_carton.npz`，只存蛋托附近的深度，不存彩色图）离线复现：6 个槽里有 4 个在蛋托轮廓上或轮廓外。原因：V4.6.9 为了稀疏深度，把碗形打分的槽心有效点下限降到 4%；结果蛋托外缘外面的位置（中间几乎没有点，一侧是高的蛋托壁）被当成了"碗"，整个模板滑到了边上。现在槽心必须在蛋托轮廓内至少 0.3 个孔距（轮廓由全部 mask 像素投到桌面平面得到，与深度有无无关），搜索范围 ±60 mm。真实画面上 6 个槽都在槽里，离真正立在槽里的鸡蛋 7 mm。另一个发现：这种纸浆蛋托的空槽深度读数在不同槽之间相差约 28 mm，仅凭"槽心比槽口高 8 mm"会把空槽判成有蛋；现在还要求槽心中位高度达到槽口顶部（`rise_says_egg`），有没有蛋主要靠 YOLO 识别鸡蛋。桌面高度检查按用户选 A：开 Try harder 时 15–25 mm 只警告。新的 NERO 原装夹爪快到了，**之后不再用 SO-101**：到货后要重做夹爪驱动、几何标定、技能参数和 Smol VLA 示教的夹爪接口（等用户给型号或 pyAgxArm 调用方式）。示教抬头问题因 NERO 驱动无负载接口而暂缓（用户决定）。

- **V4.6.13（2026-11-09）**：用户换了 ArUco 纸后，**要先重做腕部「内参标定」，再做腕部手眼标定**（用户自己发现；跳过时自动采集一半姿态看不到标记，结果每次不同）。两个鸡蛋都成功放进槽里。新问题：插蛋时腕部相机和支架在夹爪下面，碰到桌面。用户给了实际打印的转接环模型 `assets/adapter/SO101_NERO_adapter_v5_PRINT.stl`（SO-101↔NERO 转接环 + 腕部相机托架 + ArUco 支架，以前帮用户设计的）。`NERO_V4613_Tool_Collision.py` 把它分成转接环 / ArUco 支架 / 相机托架 3 个方块，再按腕部手眼标定的相机光心加一个「相机头」方块；轴线 = SO-101 工具轴，底面在夹爪座面，绕轴角度按手眼标定自动对齐（`config/tool_collision.json` 可固定）。放蛋规划（`_check_path_fence`）要求这些方块离桌面 ≥ 8 mm，并记录每种插法被否决的原因（`[V4.6.13 PLACE]`）。按用户那次的槽位离线复算：真机用的 +85° 插法会让相机托架低于桌面约 29 mm；−85°（反着插）相机朝上，最低是转接环，离桌面 23 mm。真机上 − 号以前被否决的原因还不知道，看新日志。叠杯子技能（V362）还没接这个检查。

- **V4.7（2026-11-10）**：Smol VLA 页。①「① 准备」页最上方「一键准备」：按顺序检查 10 项（硬盘 → 目录 → LeRobot 环境 → 模型文件 → 数据集 → NERO → 主相机 → 腕部相机 → 夹爪 → 加载 SmolVLA），能安全自动处理的自动处理（挂载硬盘、建目录、连两台相机、连夹爪、加载模型）；**NERO 不会被自动使能**（使能必须在「实机NERO调试」页手动做）。全部就绪 →「① 准备」标签上的灯变绿，有任何一项要处理 → 黄灯，结果行写第一项问题；非实机后端时实机 4 项记为"跳过"。硬盘被拔出时绿灯会变黄。②「② 示教采集」页分左右两栏：左边录制，右边「Episode 浏览 · 播放 · 回放 · 删除」——选数据集（移动硬盘上 datasets/nero/ 下所有数据集）、列表（新的在前：时长、帧数、有效、时间、大小、任务）、双击或「▶ 播放录像」打开播放窗口（主相机 + 腕部相机并排、播放 / 逐帧 / 拖动 / 速度、YOLOE 标签用 Agentic 页的设置，在后台线程识别并按帧缓存）、「回放 Episode」（实机后端 NERO 照着走）、「删除 Episode」（先确认，关掉它正在播放的窗口）。录像从压缩的 npz 里逐帧读取（`NERO_V47_VLA_Tools.NpzVideoReader`），1 分钟约 2 GB 的录像不会整段读进内存。

- **V4.7.1（2026-11-10）**：用户问"为什么每次重新打开软件，腕部相机都要重新标定，甚至重做内参"。原因是 V3.88 的 `sanitize_intrinsics_for_model`（V386）：只要 |k1| > 0.20，或 8 参数有理模型里有高阶项 > 0.15，就把内参当成"旧 130° 广角镜头"丢掉，换成理论值 fx = 0.55 w。可内参标定默认用的就是 8 参数有理模型，高阶项本来就常常这么大。用户刚标好的 4MP 内参（fx = 1452.7 px = 0.76 w）每次启动都被丢掉（日志：`检测到旧 130° 广角镜头内参 (fx/w=0.77, k1=0.05)`），焦距差 27%，保存的腕部手眼标定就对不上了。现在只按焦距（130° 镜头 fx/w ≈ 0.35–0.41）或文件里记录的相机名判断，文件记录为 4MP 相机的一律保留。`NERO_V325_Camera.py` 冻结未改。

- **V4.7.2（2026-11-10）**：用户："你为什么上一个版本没有直接解决这些问题呢？" + "我需要你做全面的检查，不要一次改一处，要全部改掉，然后做全面检查。" 对腕部标定整条流程做了审查，修了 P1–P10（见 README 表格），新模块 `NERO_V472_Wrist_Calib.py` 在类上替换 V325 方法（V325 冻结）。教训：①`test_v3_57_gui` / `test_v3_58_gui` 多个版本一直失败却被当作"已知失败"放过，正是这条流程——**已知失败的测试要查清原因，不能一直放着**；②`CameraTabUI` 没有 `self.frame`，Tk 部件是 `self.cv`（第一次写弹窗时用错，测试才发现）；③P9 对 23.8 mm ArUco 影响小（约 4% 姿态），对标定板大，向用户说明时不要夸大。

- **V4.7.3（2026-11-10）**：Smol VLA 页三处：①Episode 表行高（要用 `CAM.treeview_style`，新表别忘）；②录像回放开 YOLOE 时黑屏 → 只画"仍是当前帧"的结果，YOLOE 慢于 50 ms 时每帧都被丢；旧测试只查第 0 帧和播放结束，没查播放中有没有画——**播放器测试要数播放中画了多少帧**；③开始示教录制前问是否到 ready_to_work（用户位姿 −0.2, 21.6, −0.1, 61.2, 0.1, 0.2, 44.8°，`config/real_poses.json` 随版本发布）。

- **V4.7.4（2026-11-10）**：用户示教时把 J7 带到 96.2°（零力拖动不受 URDF 限位约束），回放到一半报 `J7 96.2 deg outside limit`。用户选 A（录制中报警）+ B（保存标记、问删除 / 保留、导出跳过）+ C1（回放前检查、不动）。没有 leader arm；机械限位不方便；软件不能在零力拖动中"顶住"关节（只能退出示教当虚拟墙，用户还没要）。建议用户问 AgileX：零力拖动下能否设关节软限位。另外：回放 YOLOE 改为按任务描述取物体名；「修改任务描述」（先备份，录像文件副本后台改）；「重命名数据集」。

- **V4.8（2026-11-10，第 1 部分）**：用户换 NERO 原装 AgxGripper（500 g，0–100 mm（有 70 mm 版本），额定 40 N / 最大 50 N，CAN，夹爪 ID 10 = 0x51A / 0x52A；ID 7 旧夹爪不能用）。决定：**夹爪只用 pyAgxArm**（ROS2 驱动固定 effector_type:=none），用户问"为什么混用"后改的。SDK 力度 0.5–3.0 不是指尖牛顿数。官方 URDF：指尖在法兰外 144 mm（link7 x≈175 mm），规划器 TCP 155.3 mm 本来就是官方夹爪的；两指沿 link7 z 开合（SO-101 转了 90°）。技能里还保留着 OFFICIAL_PROFILE / twin gripper="official"（V3.64 前的路径），第 2 部分用它。腕部相机支架 STEP（用户 V7.1）：安装板装在夹爪前面上方，ArUco 侧板 40×40 mm，相机托架倾斜 30°（光轴朝前下）。第 2 部分：工具模型 + 杯子 / 鸡蛋几何；第 3 部分：VLA 数据 + 仿真。

- **V4.8.1（2026-11-11）**：用户要直接在这个版本上测 Agentic 实机任务。叠杯子：用 CK.OFFICIAL_PROFILE（仿真里本来就是为官方夹爪开发的）+ 实机保护。鸡蛋：原装夹爪指垫 56 mm 宽，SO-101 那种"夹中间再竖起来"会把手指插进蛋托 → 改为夹蛋的一头（egg_in_G x = ∓24 mm），露出的一头朝远离腕部相机的一侧（相机在夹爪坐标 x_G = +54 mm → 蛋在 −x，俯仰 +90°）。第一次带上用户手眼测试时发现蛋和相机同侧会让支架碰蛋托，所以按相机侧选。分拣任务还没适配（原装夹爪下只能只规划）。用户 11-10 日志：新房间光照 +76 % 导致 YOLOE 认不出鸡蛋；桌面 z −9.3 mm；夹爪是 70 mm 行程版本、未归零。

- **V4.8.2（2026-11-11）**：用户：原装夹爪开合"非常之快"，要默认 30–40 %、可调。SDK / ROS / CAN 0x159 都没有速度 → 程序按 25 Hz 发中间目标（100 % ≈ 150 mm/s 是估计值，明天实测再定）。链路检查：鸡蛋任务原来不看张开结果（会带着合拢的手指下探）→ 原装夹爪没张开就停；光照检查结果原来只写日志 → 任务开始时提醒；VLA 夹爪值原来按 45 mm 归一化。

- **V4.8.3（2026-11-11）**：用户要"听懂弦外之音的桌面整理"：在仿真 sort_items（香蕉 / 苹果 / 鼠标 / 马克笔）基础上改，适配原装夹爪、更多物品和容器、LLM 前加意图层（理解 → 计划 → 预览 → 确认 → 提问）、结束时检查整个桌面并汇报、偏好记忆。做成场景变体 tidy_desk（base sort_items）+ `set_sort_layout` 原地换表（sort_items 原样保留，测试和后端分支不用动）。**原装夹爪可达范围很小**（TCP 155 mm）：俯抓只到 x −0.34…−0.46 m、|y| ≤ 0.18，手指沿 x 合拢时 J6/J7 到限位 → 物品按列摆（列间 ~100 mm 给张开的手指），8 件放不下改成 7 件（去掉橙子）。孪生里「我妈妈一会儿要来」5/5 放好。实机 ④ 没在硬件上跑过；容器位置靠 `tidy_layout.json`（相机不识别容器）。

- **V4.8.4（2026-11-11）**：用户重新训练了精调模型（原来的 ~/Downloads/objectmodels 11-09 晚到 11-10 之间不见了，原因不明，程序没删；11-10 那次 EGG_NOT_FOUND 主因其实是精调模型没加载，当时误判为光照）。鸡蛋：夹一头（24 mm）不稳、搬运时鸡蛋撞蛋托（orient 是关节运动，只查机械臂不查鸡蛋）、围栏规划 / 执行不一致 → 都修了。用户打印了 Softfin（XLeRobot Fin-Ray + PETG 转接座，设计文件 NERO_SoftFin_Adapter，另一个 claude.ai 聊天里做的，这里看不到，用户上传 zip）：作为第三个夹爪选项，硬件同 AgxGripper。Softfin 让工具长 56 mm：叠杯子基本够不着，鸡蛋可以，桌面整理远排不行。

- **V4.8.5（2026-11-12）**：用户：还是夹在鸡蛋尾部、滑脱；「为什么这么轻易说没有 IK 解」；「没有用 cuRobo 吗」。原因：V4.8.4 的最小端距用了保守桌面（安全区 z_table 比相机桌面高 10 mm）→ 蛋托被抬高 → 23 mm；实机 IK 只 5 个种子（cuRobo 只在仿真）。修：蛋托按相机桌面；IK 多种子。cuRobo 接实机（B 方案）没做，等实测。教训：改了算法要用用户真实日志的数值复核效果（这次 V4.8.4 在用户场景只从 24 → 23）。

- **V4.8.5 之后（2026-11-13，代码未改）**：用户：「开始示教录制」后空格键不能夹紧 / 松开。日志分析：空格命令都发出了，示教模式下原装夹爪不执行（开口一直 69.7 mm），手指可手动开合，但界面读数不变；还发现夹爪误报 held、录制记命令值不记实测值。用户要求先别改，方案和待采数据写在第一部分 H6 第 0 项。

- **V4.8.6–V4.8.11（2026-11-12 – 11-15，用户在别的开发会话里做的；这里按其 CHANGELOG 补录，细节看 CHANGELOG）**：
  - V4.8.6：开机默认原装夹爪并自动连接；「一键启动」同时启动两台相机；Camera调试默认全选精调模型、不选时显示「原模型」；修 Xft/X11 段错误（Fontconfig 禁用彩色 emoji 字体 + `TkFixedFont` 设中文字体）。
  - V4.8.7：`NERO_V487_CuRobo_IK.py`，实机默认 cuRobo IK + 45 种子 FastArm 回退；GPU planner 移出残留进程黑名单；SmolVLA / 训练前自动关 cuRobo 让出显存。
  - V4.8.8：实机任务链路审查修复（夹爪包络盒按当前夹爪、Softfin 偏心阈值、悬停预演分段搬运、整理 / 分拣保守桌面、腕部微调前围栏检查、叠杯规划期支架防撞桌、IK 前 `T_l7` 几何预筛）。
  - V4.8.9：Agentic 实机任务 ⑤ General pick & place（`NERO_V489_General_Pick_Place.py`，6 个 chunk 工具 + LLM 编排）；夹爪一键电动合拢归零。
  - V4.8.10：仿真场景 `general_pick_place`（2 蛋 + 4 格蛋托 + 2 杯，原装夹爪），`SimGeneralIO` / `TwinGeneralIO`，后端只在 A2 块加分发。
  - V4.8.11：去掉 gripper_specs / 提示里的经验数值，旋转包围盒感知。用户 11-15 实测：蛋入杯 2/2 成功；叠杯失败（见 V4.9）。
- **V4.9（2026-11-16）**：用户：「按你的分析建议修改，在容器里装 MuJoCo 随机做 pick and place 测试，成功率 ≥ 50 %」。11-15 叠杯失败的原因（backend.log 证实）：①仿真用「开口 ≥ 4 mm」判夹住，前两次空夹被当成夹住、抬升后报滑脱，LLM 去加大力；②夹持点离杯壁 ~10 mm，一侧手指先推着杯子走；③第三次手指插进杯壁 → MuJoCo 发散。改法（原则见 H8）：新 `NERO_V49_Geometry.py`（测量几何 + `preview_grasp` + 间隙 + 关系）；工具只收数值参数、删掉所有模式枚举和例子；仿真夹住按接触；放置按被夹物体的测量几何检查间隙、可先竖直抬高、搬运优先保持姿态的直线；验证用几何关系（被挡住的物体按上次测量）；蛋托长壁拆段避开后端削壁规则；`NERO_V49_Random_Scenes.py` 随机场景。孪生评测结果：随机场景 101–150 号 46/50（92 %，这批在调试替身时看过）；从没用过的 201–230 号 27/30（90 %）；80 次全程没有仿真安全停，平均每次 16 次工具调用、约 11 s（孪生）。按任务分：球 / 方块 / 罐 / 鸡蛋放进盒子、碗、杯子或放到盘子上 68/68；杯子放进盒子 4/9、叠杯 1/3（这批里）——都是夹爪够不到 / 杯子 95 mm 宽放进 100 mm 左右的盒子太紧；另外用户原场景的蛋入杯、叠杯（tests/test_v4_9_twin.py T1）都成功。**真实 LLM 没跑过（容器没有 API key），成功率是测试替身推理的；实机感知仍是检测框（无高度图）；后端 GUI 仿真和真机都没在 V4.9 上跑过。** 教训：①「夹住」必须用接触 / 力这类直接测量，不要用开口这种间接量；②给 LLM 的失败原因要是测到的物理过程，不是结论；③仿真里被夹物体是球铰挂着的，搬运时转动会甩起来。

- **V4.9.1（2026-11-16）**：用户用 gpt-6.1-sol（high）零提示一次叠杯成功（V4.9 下 gpt-5.6-luna 失败：一直试横夹整个杯身），但 33 次工具调用，且一次「规划通过、执行被拒」（搬运前竖直抬高这段 J7 只剩 3.5°）。修：`_dense_line` 让规划按执行方式逐点检查每段直线（≥ 5°）；抓取 / 放置规划失败时附可达性表（绕物体每 30°、换转角 / 抬升 / 深度），只给事实。教训：规划和执行的检查必须是同一套标准和密度（V4.8.11 的抓取、V4.9 的抬高都栽在这里）。

- **V4.9.2（2026-11-16）**：上真机前在仿真里做的准备（用户选的顺序：先仿真噪声 + 真实 LLM 评测 + 压缩，再做真机感知）。孪生 `noise=True`：模拟固定深度相机（噪声、丢点、影子、位置偏差、只看得到朝向相机的侧面）；影子区域只报告不拒绝（全当障碍物时几乎所有抓取都被拒——这是第一次实现的错误）；占地方向改最小面积外接矩形（PCA 对方块 / 圆物体不确定，会量成对角线）；`tests/v49_llm_eval.py` 真实 LLM 批量评测（用户本机跑）；工具输出压缩（重复感知 7.4k → 1.2k 字符）。孪生 201–230 号（测试替身推理）：仿真真值几何 24/30（80 %，V4.9.1 为 27/30，多出的 2 个是夹罐子只有一侧接触）；模拟真机感知 15/30（50 %），失败原因：放置规划不出来 7（大多 IK——抓取方向 / 高度随测量误差变了，替身不会用可达性表）、只有一侧手指接触 6、搬运会碰 2。发现：孪生 / 后端仿真夹爪接触前推力只有约 0.6 N，推不动物体，夹持点偏几毫米就只有一侧接触——真机夹爪（位置控制 + 最大 40 N）会把物体推正，这一项仿真比真机悲观。

- **V4.9.3（2026-11-16）**：用户 GUI 跑 V4.9.2 一个任务也没完成（搬运鸡蛋时 runaway_j5，后端紧急恢复放掉鸡蛋；本软件又退回关节运动；下个任务开始时直线后退被拒、ZERO ALL 后手臂不动；鸡蛋滚个不停）。用户：「先做 A、B、C、D」。A 任务开始自恢复 `recover_for_task`；B 安全停止即停 `SAFETY_STOP`（不再退回关节运动）；C 奇异检查（雅可比 σ_min ≥ 0.08；更正：J6≈0 不是奇异，C 防不住这次事故）；D 鸡蛋 condim 6（0.3 m/s 初速：condim 4 时 4 s 后还在滚，condim 6 时 0.5 s 内停）。失败根因可能是仿真 2.3 s 时间空档 + 夹持时 J5 抖振，后端重同步（E）等用户同意（H6 第 19 条）。孪生 201–230（替身推理）：仿真真值 24/30、模拟真机感知 15/30，与 V4.9.2 逐个种子相同。

- **V4.10（2026-11-16）**：用户要求「在桌上摆更多生活物品做更广泛的随机 pick and place」，并把 LLM 设置挪到控制台、加场景选择对话框、后端复位物品、API key 存钥匙串；分两次交付（Sim DOE 在 V4.11）。家居物品：碗、马克杯、托盘、收纳盒、瓶子取自 GSO，苹果取自 YCB，遥控器用基本几何体建。更正：原装夹爪最大开口是 70 mm，不是之前说的约 100 mm，所以苹果、瓶子缩小了。新场景 `household_pick_place`（sort_items 变体，同 general_pick_place）、场景对话框（G0 / H1–H5 / 随机种子，俯视预览）、复位按钮（挂在 `SC.planning_rotated_boxes`）、控制台 LLM 设置（环境变量传给仿真，key 只进提供方自己的变量；`keyring` 存取）、仿真窗口桥接（从 `NERO_V359_Strategy` 挂、按控件树找控件；第一次在后端 A2 块里改，被整文件哈希测试查出，已恢复）、任务文件通道。替身推理：随机 1–20 号完全成功 8、部分成功 4；固定 H1–H5 部分成功 3。

- **V4.10.1（2026-11-17）**：用户 GUI 实测 V4.10：苹果进马克杯、遥控器放杯上成功；「遥控器插进马克杯」LLM 判断做不到（工具不能转被夹物体，仿真球铰也转不动）。用户：「改这两个点」。放置工具加 `pitch_change_deg`（夹爪绕两指连线转，物体跟着转；夹爪说明加 `held_object_turns_with_gripper`；球铰时如实拒绝）；孪生刚性夹持（weld）；孪生实测遥控器竖插马克杯成功，验证识别为 inside（杯口被挡时改用轮廓判断）。顺带发现并修了被夹物体椭圆模型漏掉长方形角的问题（改为椭圆 + 测到的轮廓）；修了 V4.10 桥接 `delay_ms` bug（日志 `not attached`）。

- **V4.13.3（2026-12-02）**：用户现场演示鸡蛋任务卡死、按停止停不下来。停止钩子 `CK.STOP_HOOK` / `stop_point()`（FastArm.ik、ik_chain 里检查，RealIO 建立时挂上），`_stop_guard` 包住固定流程的每个工具，`CK.post_abortable` 让 LLM 请求可中断，叠杯子 `_run_tool` 不吞停止；鸡蛋槽位搜索和叠杯子 `ik_chain` 改成 FastIK 先、cuRobo 限时补充，记住上次成功的插法。
  - **教训**：
    - 「停止」要测每一条执行路径（固定流程 + Try harder、规划中、等 LLM），只测 LLM 循环不够；
    - 每个失败候选都去问一次远程求解器，失败越多越慢，失败的情况恰恰是演示现场最常见的。
- **V4.13.2（2026-12-02）**：用户 12-02 的三次实机运行（叠杯子 11:16 / 11:27，H1 11:39）+「按你前后两次提出的方案内容修改」+ 实机页 LLM 菜单 + Clear Log。详见 CHANGELOG。要点：
  - 叠杯子：YOLOE 类别名过滤（`is_cup_name`）；编号跟踪 60 mm 门限 + 全局最近配对 + 被挡源杯用 40 mm 内的遮挡检测 + 「不是杯子」记忆；> 2 杯 `TOO_MANY_CUPS`；`_plan_best_of` 三段各自的时间、`PLAN_TIME_BUDGET`（没判定）和搜完的 `GRASP_UNREACHABLE` 分开、IK 求解器统计；同一失败第 3 次直接返回 + 距基座距离。
  - H1：`RealIO.gripper_state` 的「掉了」门限 1.5 → 0.6 mm（2 mm 杯壁），`held_min_gap_mm` 1.0；抬起后读数说没夹着时重读、手指间还有东西就先放回再张开；高度图去掉围栏外 / 基座 15 cm 内 / 机械臂掩膜外一圈（3–7 cm，按倾斜）/ 机械臂旁 30 cm 以上的未掩膜高点；轮廓 > 1.3 倍检测框时切开；提示词去编号；LLM 物体列表只列 12 cm 内；宽度 / 壁厚事实；`preview_grasp` 单独额度；标定提醒（中位数，只提醒）；每次识别的俯视图。
  - 界面：实机页用 `NERO_V410_Console_Sim.LLMSettingsPanel`（新参数 `title / dry_run / init / steps_max / ui`），每个 Copy Log 旁加 Clear Log。
  - **教训**：
    - 先查失败到底出自哪条代码：「物体没升高」的检查在实机上根本不生效（RealIO 没有 object_position），真正触发的是夹爪「还夹着」的门限。
    - 共用一个截止时间的多段搜索，前段会把后段饿死，而且报出来的原因是假的。
    - 跟踪不设门限，被挡住的物体会把编号让给别的东西。
    - Tk 面板的后台线程结果在没有 mainloop 时不能用 `root.after`，要走页面自己的队列（GUI 测试抓到的）。
- **V4.13.1（2026-11-24）**：用户要求对 V4.13 全面检查。新做的真实 LLM 循环测试（真实 `NeroLLMAgent`，只换掉 HTTP），加上替身的 D435i 缺陷模拟（边缘飞点、深度空洞），发现了这些问题：
  - **飞点会把物体量大 50% 以上**（最严重）；
  - 软物体被误报掉落；
  - LLM 收不到「深度不完整」；
  - plan 模式下最终验证会动（仿真）；
  - 实机页默认 30 步对原装手指不够。
  均已修，见 CHANGELOG。
  **教训**：
  - 窗口式飞点滤波会删掉杯子内壁（开口丢失），要用斜率 + 邻域支撑判据；
  - 掩膜外扩会把飞点算进物体，应只用掩膜内部，再把物体自己的边沿并回；
  - 替身的故障注入要在正确时机（冻结反馈要在 `clamp()` 期间）。
- **V4.13（2026-11-20）**：用户：「V2暂时还不稳定。先用V1版本的Harness，做sim2real……做相应的适配和完整的替身测试」；V1 带 V2 的两项检查，实机先做鸡蛋 + 杯子和家居物品，替身用规则推理。做了：
  - `profile` 开关（默认 V1；`GENERAL_TOOLS_V1` / `GENERAL_SYSTEM_INSTRUCTIONS_V1`；V1 接近竖直）；
  - 实机高度图 `NERO_V413_Real_HeightMap.py`：掩膜归属、去机械臂、桌面平面拟合、阴影上界、未识别障碍；描述用 G49 同一套函数，`RealIO._general_heightmap`；
  - 稳定编号 `match_ids`；
  - `AgxGripper.clamp` 要求合拢 ≥ 1 mm 才算夹住；
  - 叠加层 KeyError 修复；
  - 替身 `tests/v413_real_standin.py` + `tests/v413_standin_eval.py`。
  - 替身结果见 CHANGELOG（鸡蛋 → 杯子 2/2；随机 7/2/1；有标定误差也接近）。
  - **教训**：
    - 实机原装手指 26.5 mm 厚，仿真布局和孪生的薄手指会掩盖碰撞；替身必须按实机手指对齐（指尖 −10.3 mm、开口 − 13.8 mm）；
    - 0.3° 的手眼误差就会让桌面斜 3 mm，掩膜边缘的桌面点会被算进物体，必须按拟合平面算高度；
    - 替身里把运动时间压缩到 1/4 会让 mocap 冲击把接触打乱，用规划时间；
    - 真实 YOLOE 文本模式下 `cls` 恒为 0（`locate_objects` 会拒掉 cls ≠ 0 的检测）。
  - **没验证的**：真实 YOLOE 识别率、真实深度（深色 / 反光 / 透明）、真实摩擦、手眼精度、夹爪 CAN 反馈。
- **V4.12 = H1 V2（2026-11-20）**：用户把通用 harness 命名为 H1（V4.11.3 及以前 = V1），要求 V2 做：通用运动片段、任意接近方向的抓取和预演、稳定性事实、抬起试探、不抓的推动、V1 工具改在片段上实现、新场景（竖立酒瓶、推到指定位置），横向夹持和纯位置拨动；力控不需要。做了：`plan_motion_chunk` / `execute_motion_chunk`（`may_touch` 内的物体报预测接触，其他碰撞拒绝）；抓取预抓取点沿 z_G 后退 `approach_distance_mm`（旧名 `pregrasp_height_mm` 仍接受）+ 接近段扫掠（`G49.sweep_collisions`）；`execute_place_chunk.retreat_back_mm`；`G49.stability` → `stability_estimate`；抬起试探 `object_in_gripper_during_lift`；放置底部间隙 ≥ 3 mm；仿真单侧接触时居中（`_center_on_one_pad`，仅 is_sim）；家居 H6（`placed` 手工布局，`upright_on`）/ H7（斜边垫子凸网格）。孪生手写序列 H6 / H7 都成功（tests/test_v4_12.py K4 / K5）。**没做完**：抓取 / 放置还没改写成运动片段的组合（只共用检查）。教训：①仿真夹爪在两垫都碰到前只有 ~0.1 N，竖立重物 1 mm 偏心就夹不住——这是后端仿真的特性，真机按位置合拢；②近处水平手指没有 IK 解（x ≤ −0.46 m 才有），侧抓场景要放远端；③推上 4 mm 直边的垫子推不上去，要斜边。MuJoCo 4：没有 cp310 wheel，不升级。
- **V4.11.3（2026-11-18）**：第一次 DOE（11-17，18 次，用户的报告）：可判定成功率 7/12，端到端 7/18；发散 5/18，只发生在「放进容器」的任务（H1、H3），H2 托盘没有；截图全失败（控制台的 Python 没有 mujoco）。用户要求只做第一组 4 项：截图用仿真的 Python（`HS.python_env`）；安全停止时刻记录（`GP._record_safety_moment` → `HS.request_safety_record` / `safety_hook`，接触 + 穿透 + 力 + 截图）；没开始重试一次（45 s）；报告加端到端成功率和 token。**待办**：用安全停止记录查清发散原因（蹭壁 / 时间空档 / 其他），再定改法（放置时留横向间隙、放置下降时调软 weld，或选项 E）。
- **V4.11.2（2026-11-18）**：用户：「每个任务有最终判定失败或者成功时刻的截图吗？我需要后面追溯。」真值检查时物理进程额外写出 qpos，并存一次自己的模型（`HS.snapshot_state`，`mj_saveLastXML` 存在场景文件旁边）；控制台在单独进程里渲染斜视、俯视（和 D435i）三张图（`NERO_V411_Snapshot.py`）；`runs.html` 逐次运行的追溯页（截图、目标真值、工具调用参数 / 原因 / 结果摘录、LLM 文字）；DOE 页点运行灯打开这次运行。原则：**不在物理进程里渲染**（时间空档会让仿真失控，见 V4.10.3）。
- **V4.11.1（2026-11-18）**：用户截图：DOE 任务表的行重叠（大字体屏幕），不知道怎么选模型。表格的行高 / 列宽改为按字体算（`ttk.Style` "DOE.Treeview"，用 `font metrics` / `font measure`，不建 Font 对象）；模型从下拉列表选（提供方 → 模型 → 档位 → 加入，列表来自控制台 LLM 面板）；显示每个提供方的 key 状态，缺 key 时不能开始。教训：Tk 控件里的像素尺寸要按字体算，用户的屏幕字体比容器里大一倍多。
- **V4.11（2026-11-18）**：用户：「做 Sim DOE 页」+「清掉残留的建议性文字」。删掉 `recommended_next_actions` 和所有建议性句子（掉落 / 安全停止的 note、系统提示两句）；新 `NERO_V411_Sim_DOE.py`（控制台「仿真 DOE」页，按场景启动仿真、每次运行先复位、物理进程真值检查、Wilson 区间报告）；家居场景模块加真值检查；harness 记录 `TASK_STATS`；桥接支持每任务 LLM / stop / ready / stats。后端未改。真实 GUI 未实测（用真实控制台窗口 + 假启动脚本测过整条流程）。
- **V4.10.3（2026-11-17）**：用户：「先做前三项（不动后端）」。weld 时间常数 0.008 → 0.012 s（孪生里指关节冲击约 −10%，效果有限）；家居收纳盒 / 托盘墙段 ≤ 80 mm（V2-44 R2 篮沿规则不再削它们）；一次工具调用安全停止超过 5 次 → 下个任务开始自动复位物品（`_auto_reset_objects`，`SimGeneralIO.reset_objects`）。时间空档引起的失控（选项 E，要改 B 段）未做。
- **V4.10.2（2026-11-17）**：用户：「球铰改成刚性，你改啊」。general / household 场景的夹持约束改成 weld；后端加第 12 个 A2 块（`activate_connect_hold` 之后，换成 `SC.wrap_activate_hold`），B 段不动；按用户同意更新测试里钉死的后端哈希和 A2 块数。MuJoCo 实测：link7 转 90°，物体跟着转，位置误差 < 0.5 mm。真实 GUI 未实测。

## 1. 用户的沟通规则（必须遵守，原话优先）

1. **用中文、简洁地回答。** 结论先说，再给依据；不要长篇复述。
2. **“先分析，不要改” / “先别改” / “给我分析一下” → 只分析，绝不改代码。**
   用户的原话反馈：“我没让你改，你应该先分析一下，这次的 token 浪费了。”
   用户只是报告现象、没有明确说“改”时，也默认**先分析、给方案、等确认**。
3. **原话规则：“未来针对 USB-Camera 的策略改动，如果有影响到其他模式的话，要提前和我确认。”**
   （USB 相机 = 用户的 innomaker 1080P USB2.0 UVC 腕部相机，已封装在独立模块 `NERO_V349_Real_Wrist_Camera.py` 中，绝不污染仿真 `NERO_V326_Wrist_Camera.py`。）
4. **每次代码更新：所有文件放在一个平铺的文件夹里交付**（不引用外部/嵌套的其他版本文件），保证用户运行的就是他以为的那个版本，同时提供一个同名 `.zip`。**不要直接往用户的文件夹里放文件**，给下载链接（GitHub 分支 zip / 附件），由用户自己替换。
5. 用户是机械博士、做硬件/传感器出身，懂原理但不想被代码细节淹没；解释时讲“为什么”和“怎么验证”。
6. 方案有取舍时说清楚代价和风险；不确定的事情说不确定，并给出用户能做的验证步骤（命令、点哪里、看什么）。
7. 不要夸大测试结果：只在模拟 / 假数据上验证过的东西，要明确说“还没在真实硬件上验证”。

## 2. 开发纪律（必须严格执行）

### 2.1 改之前
- 先读相关代码再下结论，不凭记忆猜。改动前确认：谁调用它、哪些测试覆盖它、会不会影响其他模式（仿真 / 实机 / 腕部相机 / 固定主相机）。
- 最小改动原则：只改需求涉及的部分；**新功能优先放新模块或新函数**，不去重写稳定代码。
- 用户给的物理量（尺寸、型号、距离）直接用；不确定的硬件参数先查资料或请用户跑命令确认。

### 2.2 改的时候
- 每个改动块加**版本标记注释**，例如 `# V3.58 KINEMATIC-ANCHORED WIDE-ANGLE INTRINSICS ...`，`tests/check_release.sh` 会 grep 这些标记。
- 默认行为保持向后兼容；新行为做成可选项（下拉框 / 开关 / 策略配置项 / 环境变量）。
- 绝不修改第 4 节列出的“不变量”。
- 后台线程不直接碰 Tk：结果用 `self._ui(fn)` 放回 Tk 线程执行；Tk 变量只通过 `StringVar/BooleanVar.get/set` 读写（测试替身依赖这一点）。
- 在 `CameraTabUI.__init__` 中必须最先初始化 `self._btn_state = {}` 等基础状态字典，再调用各子面板构建函数（避免 `_build_intrinsics` 早于 `_build_calib` 调用 `_update_intr_ui` 时引发属性缺失闪退）。
- 所有给用户看的日志带版本标签：`[OK]/[INFO]/[WARN]/[FAIL] [V3.xx 模块] 中文说明`，失败信息要写“原因 + 下一步怎么做”。
- 不要创建 `tkinter.font.Font` 对象（V3.16.2 发现在 Ubuntu 22.04 / Tk 8.6 / Xft 上会导致段错误）；量文字用 `widget.tk.call("font", "metrics"/"measure", ...)`。
- `import cv2` 一律走 `NERO_V325_Camera._import_cv2()`（V3.46 Qt 变量保护，见 4.4）。
- 控制台启动的任何子进程都要用 `clean_child_env()` 的环境（见 4.4）。

### 2.3 测试
- **每个版本写一个新测试文件** `tests/test_v3_XX.py`（有界面改动再加 `tests/test_v3_XX_gui.py`），文件开头的 docstring 逐条列出测试项，每项通过时打印状态，最后打印 `ALL V3.XX TESTS PASSED`。
- 新测试加进 `tests/check_release.sh`：非 GUI 测试加到大 for 循环；GUI 测试加到末尾 `| tail -1` 列表；并加一行 grep 新版本的标记。
- 版本号变了，要把老测试里的版本白名单扩展（如 `"V3.57"` 扩展为 `"V3.57", "V3.58"`）。
- 行为有意改变时，**更新老测试并在 CHANGELOG 里说明**，不要删测试来让它通过。
- 测试**绝不能读写用户的真实目录**（`~/Downloads/cameracalib`、`~/Downloads/objectmodels`）：GUI 测试开头要改 `CAM.CALIB_PATH / CAM.LOCATE_PATH / CAM.CALIB_DIR` 到临时目录。
- `check_release.sh` 必须 `rc=0` 才能交付。

### 2.4 交付流程（V3 时期写法；V4 的完整步骤见第一部分 H5，第 5 步的校验和命令仍然照用）
1. 在一个**新的平铺文件夹** `NERO_V3_XX` 里工作，从上一个版本复制过来。
2. 更新：`VERSION` 文件、`NERO_V313_Real_Robot.py` / `NERO_V312_Console.py` / `NERO_V347_Yolo_Perception.py` / `NERO_V349_Real_Wrist_Camera.py` 里的 `VERSION = "..."`；`README.md` 与 `CHANGELOG.md` 顶部加本版说明。
3. `chmod +x *.sh tests/*.sh`。
4. 删除 `__pycache__/` 和 `logs/`。
5. 重新生成校验和（V3.60 起扫描 3 层，包含 `config/strategies/*.json`；V3.68 起排除 `task/`）：`sha256sum $(find . -maxdepth 3 -type f ! -name "SHA256SUMS.txt" ! -path "./.git/*" ! -path "*/__pycache__/*" ! -path "./logs/*" ! -path "./task/*" | sed 's|^\./||' | sort) > SHA256SUMS.txt`。
6. 跑 `bash tests/check_release.sh`，必须 `rc=0`（跑完若产生 `__pycache__`，再次清理并刷新 `SHA256SUMS.txt`）。
7. 从工作目录打包 `NERO_V3_XX.zip`，保留 `.sh` 可执行权限。

## 3. 用户的硬件和环境（V3 时期记录；V4 现状见第一部分 H2，冲突时以 H2 为准）

- **电脑**：Ubuntu 22.04，笔记本 RTX 4060 Laptop 8 GB。控制台用 `/usr/bin/python3`（3.10.12），包在 `~/.local/lib/python3.10/site-packages`：torch 2.14.1+cu130（CUDA 可用）、numpy 1.26.4、cv2 4.11.0（pip 版 opencv-python）、ultralytics 8.4.174、clip、pyrealsense2。
- **机械臂**：NERO 7DOF，**固件已升级至 V1.2.1（`NeroFW.V121`）**，USB-CAN（`can0`），AgileX `agx_arm_ros` / `pyAgxArm`；ROS2 Humble + MoveIt + cuRobo（GPU planner 独立进程）。
  - V1.2.1 固件退出示教模式时，必须在 `enable()` 前后调用 `set_follower_mode()` 并发送当前关节角保持指令（V3.54 已修复）。
- **固定主相机（Eye-to-Hand）**：Intel RealSense D435i，序列号 `261222075224`，距桌面约 0.71–0.80 m，光轴与桌面法线约 38°–43°。
  - 默认深度流自 V3.53 起设为 **`1280×720 · High Accuracy`**（手眼标定与视觉定位一致）。
  - 主相机法兰 ArUco 标记：`DICT_4X4_50 id 0`，打印实测 `38.5 × 37.5 mm`（主相机手眼标定默认边长 `40 mm` 或按实测填 `38 mm`）。
- **实机腕部相机（Eye-in-Hand）**：InnoMaker `U20CAM-1080P`（USB2.0 UVC，`1920×1080 @ 30fps` MJPG，32×32 mm 板，标准 `M12×0.5` 螺纹镜头座）。
  - 原装镜头为 `1.8 mm`（对角 130° / 水平 103° 超广角），在 `1920×1080` 下真实物理焦距 `fx ≈ 680–740 px`；因 130° 边缘桶形畸变大且画面下方易拍进黑色夹爪指尖，用户后续可换拧 `3.6 mm`（水平 ~82°）或 `2.8 mm` M12 无畸变镜头。
  - 腕部标定物：桌面平铺 A4 打印 `7×5 ChArUco 标定板`（方格 `32 mm`，内部 ArUco 码外沿实测约 `23.8–24.0 mm`，`DICT_4X4_50`）。注意需抽出透明塑料文件袋、四边用胶带拉平贴紧桌面以消除反光和纸面鼓包。
- **YOLO 模型**：`~/Downloads/objectmodels/` 里有 `yoloe-26s-seg.pt`、`yoloe-26s-seg-pf.pt`、`mobileclip2_b.ts`。
- **鸡蛋与桌面**：白色鸡蛋，实测长约 `55 mm`、宽约 `42 mm`。

## 4. 不变量（绝不能改；测试会强制检查）

1. **`NERO_V308_Camera_Perception.py` 一字不改**，sha256 前缀 = `020cc6680f181872`（所有版本测试均校验）。
2. **后端 `run_sim` 的逐步物理循环“B 段”**（从 `with mujoco.viewer.launch_passive(model, data) as viewer:` 到 `run_sim` 结束）与 V3.42 字节级一致，sha256 = `2b1f124e838087f65a4e93e65ed1ceba169ea3c725bbea99ff87998ad8cd7252`（`test_v3_44` C1）。
3. **后端去掉 12 个 `# V3.43 A2 BEGIN/END` 块后与 V3.42 字节级一致**（V4.10.2 经用户同意加了第 12 个：`activate_connect_hold` 之后，general / household 场景用 weld 刚性夹持；整文件哈希和 A2 块数已在各测试里更新）（`test_v3_44` C2）；默认鸡蛋场景生成的 XML sha256 = `31c52c06965826a06612c970d1b522a05396d9da9b5c9d0919c8824c832a3ef2`（C3）。如果新阶段需要让仿真读取外部策略包（`StrategyProfile`），必须通过环境变量/配置文件钩子在 A2 块或独立桥接模块中非侵入式注入，或者同步维护 C2 块标记，绝不破坏 `test_v3_44` 校验。
4. **Qt 环境保护（V3.46）**：控制台进程里 `import cv2` 只能走 `NERO_V325_Camera._import_cv2()`；所有子进程用 `clean_child_env()`。
5. **实机腕部相机独立性**：实机腕部相机逻辑全部位于 `NERO_V349_Real_Wrist_Camera.py` 与 `NERO_V325_Camera.py`，绝不改动仿真腕部相机 `NERO_V326_Wrist_Camera.py`。
6. **发布包运行时只读（V3.60）**：程序运行时绝不写发布文件夹里的任何文件（`config/strategies/` 只读）；例外只有运行时输出目录 `logs/` 和（V3.68 起，用户要求放在项目文件夹内的）`task/`，两者都在 `.gitignore` 里、不进校验和，测试用 `NERO_V368_TASK_DIR` 指到临时目录；当前技能写 `logs/v360_active_strategy.json`，用户技能写 `~/Downloads/cameracalib/strategies/`（`NERO_V360_USER_STRATEGY_DIR`）。`test_v3_60` F6 / `test_v3_60_gui` H6 会校验。
7. **默认技能 EB = 原逻辑（V3.60）**：`BASELINE_KNOBS` 代入后必须与后端 / V3.58 原代码零偏差（`test_v3_60` F2 从后端源码 AST 抽取原函数比对）；改默认值等于改行为，要先和用户确认。
8. **叠杯子（V3.62）/ 分类（V3.72）**：后端对叠杯子 / sort_items 只允许在 RUN TASK 的已有 A2 钩子段里分别调用 `NERO_V362_Cup_Skills.gui_run_task()` / `NERO_V372_Sort_Skills.gui_run_task()`（`test_v3_62` P1：去掉这段后与 V3.60 后端字节级一致；sort_items 分支必须留在这段内）；sort_items 物体原点 = 顶面中心（`SC.sort_item_centre` 换算中心）；杯子技能逻辑只写在 `NERO_V362_Cup_Skills.py`，`BackendIO` 与 `TwinIO` 共用同一套 `CupSkills`。场景杯子的原点是杯口中心（`SC.CUP_ORIGIN="rim"`），判断套叠用 `cup_task_state(..., origin="rim")`。
9. **叠杯子运动安全（V3.63）**：持杯运动只朝规划时检查过余量的关节解执行；任何直线插补轨迹先经 `check_joint_path`（≥ 4°、≤ 5°/点）才执行；技能遇急停必须停下并经后端 `_v337_clear_latch` 解锁，不能在锁住时继续发运动。固定相机杯子感知只在 `NERO_V331_Fixed_Camera.py` 的 stack_cups 分支里，鸡蛋场景路径不变（`test_v3_31`）。
10. **夹爪变体（V3.64 / V3.67–V3.69）**：`GripperProfile` 的实机选项（V3.67 `align_rotate_m`、`descent_stop_above_rim_m`、`wide_search_below_deg`；V3.68 `lenient_pick`、`plan_time_budget_s`、`remember_angles`；V3.69 `clear_view_before_verify`、`camera_decides_grip`；V3.71 `recheck_held_before_place`、`stack_by_cluster`、`perception_retries`、`recover_after_motion_failure`、`nested_dz_real_mm`）在 `OFFICIAL_PROFILE` / `so101_profile()` 中必须保持关闭（`test_v3_67` Y1）；新夹爪只能作为场景变体（`SCENES[...]['base']` + `'gripper'`）接入，`active_scene()` 返回基础场景；变体夹爪的 MJCF 必须保留后端用到的名字（`gripper_joint1` 开口 = 2000·q1、`gripper_joint2` = −q1、`gripper_link1/2`、`finger1/2_rubber_pad`、`gripper`/`gripper_force` 执行器、`gripper_coupling`）。原夹爪档案 `OFFICIAL_PROFILE` 的参数不能改（等于 V3.63 行为）。V3.76 起 SO-101 安装偏转默认 −90°（用户选定：工具水平、J7 = 0 时动指在上；V3.75 为 0°，V3.64–V3.74 为 −45°）。分类场景的框壁在 MuJoCo 里必须保持短段（半长 < 45 mm），否则后端冻结的 `V2-44 R2 BASKET RIM` 会把它削到 14 mm（`test_v3_76` I2）。
11. **实机叠杯子（V3.65 / V3.66）**：实机杯子识别只能走 Camera调试页的 YOLOE 流水线（`NERO_V366`，复用 `det_yolo` / `_grab_frames` / `YP.fuse_depth` / `YP.locate_objects`），不另写识别方法、不退回颜色法；实机只能复用仿真的 `CupSkills` / 旋钮 / 夹爪档案（不在实机模块里另写一套技能逻辑）；实机运动只走 `RealPipeline.move_joint_path`（或 `move_and_settle`），必须经过关节限位 + 目标围栏 + 路径围栏检查；运行档位 ② ③ 必须先弹窗确认；`NERO_V365` 运行时只写 `NERO_CALIB_DIR/real_cup_task.json`。
12. **`NERO_V325_Camera.py` 冻结（V4.x）**：一字不改，sha256 前缀 `82f2416d`；需要改 Camera调试页的行为时，在新模块里替换类方法（例：`NERO_V472_Wrist_Calib.py`）。
13. **实机安全（V4.x）**：软件不自动使能 NERO；未用 NERO 数据微调的 VLA 模型禁止实机执行；没有验证的结果不许报成功（`unverified` / `UNCONFIRMED`）。

## 5. 代码地图（V3 部分，截至 V3.60；V3.61 之后的模块见第一部分 H4）

| 文件 | 作用 |
| :--- | :--- |
| `start_nero.sh` | 入口：打开控制台（`--sim` 直接跑仿真，`--real` 打开实机页）；检查本文件夹里所有模块存在 |
| `start_nero_sim.sh` | 仿真链路启动（MuJoCo 后端 + cuRobo + ROS2/MoveIt + Agent），校验 `NERO_SCENE` |
| `NERO_V312_Console.py` | Tk 控制台：仿真 Tab、实机 NERO 调试 Tab、Camera 调试 Tab；底部 9 步全流程状态灯栏（`WorkflowLampBar`）与示教模式快捷按钮 |
| `NERO_V313_Real_Robot.py` | 实机六步启动（CAN → 使能 → 驱动 → ROS2 → MoveIt）、V1.2.1 固件兼容（`_resolve_nero_fw`）、`set_follower_mode` 示教退回修复、`move_and_settle` |
| `NERO_V314_Joint_Control.py` | 关节面板、示教模式、待断电位置 `go_park`（Park Pose D，自动退示教 + 临时移除后墙碰撞 + 忽略 XY 围栏） |
| `NERO_V315_Consistency_Safety.py` | URDF/FK/IK（`CS.fk`、`CS.ik_tool`）、一致性和 3D 安全围栏路径检查 |
| `NERO_V316_Safety_Editor.py` | 安全区（fence 多边形 + `z_table`）可视化编辑器 |
| `NERO_V325_Camera.py` | **Camera 调试 Tab**：主从相机双 `560×315` 16:9 实时监视画布、主相机手眼标定（V3.55 雅可比快速采样 + PnP/深度统一 + LOO 剔除）、4 姿态碰点 TCP 标定、腕部内参标定子页、腕部 Eye-in-Hand 标定子页、视觉定位与悬停预演子页 |
| `NERO_V347_Yolo_Perception.py` | **实机主相机感知模块**（V3.82：精调模型 = 固定类别 + 不认识的物体交给原模型）：YOLOE-26 视觉/文字提示 + 无提示 PF 多类别检测、ROI 快速局部桌面拟合、`SilhouetteFit`、3D 椭球轮廓定位 |
| `NERO_V349_Real_Wrist_Camera.py` | **实机腕部相机模块（V3.49–V3.58）**：UVC 相机枚举与曝光/白平衡/对焦锁定、ChArUco/棋盘格检测与运动学锚定内参标定（`calibrate_intrinsics`）、24 角点 ChArUco 6-DoF 检测（`detect_charuco_pose`）、自适应四象限大倾角内参采样规划（`plan_intr_auto_targets`）、带杆臂约束与 2D 尺度自标定的 Eye-in-Hand 求解器（`calibrate_eye_in_hand`）、粗到精闭环（`wrist_refine_target`）、零先验蛋托识别（`locate_egg_holder`） |
| `NERO_V359_Strategy.py` | **技能参数中心（V3.59–V3.60）**：`KNOB_SPECS` 45 项（每项 `wired` = `sim_env` 6 / `real` 8 / `none` 31）、`StrategyProfile`（skill_id + `short_name` + 两字母 `code` + `skill_card` + `knobs`）、内置技能 EB/DP/HD/QH、与后端等价的公式（`score_grasp_candidate`、`compute_gripper_prior`、手腕评分、`order_empty_slots`、`rank_detected_targets`）、`strategy_sim_env`（只注入与基准不同的 6 个环境变量）、多点悬停预演规划 / 执行、`SkillStrategyTabUI`（控制台 real 模式 / 仿真窗口 sim 模式）、`add_sim_strategy_tab` |
| `NERO_V362_Cup_Skills.py` | **叠杯子 Agent 技能（V3.62）**：`CupSkills`（observe_scene / plan_cup_stack / pick_cup / place_cup_into / verify_stack / return_to_safe_pose）、`plan_cup_stack`（捏杯沿方位 + 同一翻转 + 严格 IK，余量 < 4° 拒绝）、`pinch_frame/pinch_tcp`（沿杯壁倾斜 8.2°、夹紧中心 TCP y +2 mm）、`BackendIO`（后端 skill_core + 共享变量）、`TwinIO`（官方指垫 + 后端夹爪逻辑的 MuJoCo 替身，不含机械臂）、`run_cup_task`（Agent 循环 + `[V3.62 SKILL SCORE]`）、`gui_run_task`（后端 A2 块入口）、`twin_study`（`--study`） |
| `NERO_V363_Cup_Perception.py` | **固定主相机杯子感知（V3.63）**：`perceive_cups`（红色色调分割 → 深度反投影 → 机械臂自滤 → xy 聚类 → 锥面拟合杯轴 / 高度 / 倾斜，单杯 / 已套叠 / 未知）；由 `NERO_V331_Fixed_Camera.py` 在 stack_cups 场景调用 |
| `NERO_V364_SO101_Gripper.py` | **SO-101 夹爪（V3.64）**：安装（`MOUNT`，环境变量可改）、动指开口映射（`jaw_angle_deg` / `opening_mm_for_tip_gap`）、`T_tcp_grasp`（官方 TCP → SO-101 抓取系）、`gripper_parts` / `insert_into_model_xml`（场景与替身共用同一份 MJCF）；网格在 `assets/so101/` |
| `NERO_V365_Real_Cup_Task.py` | **NERO实机任务（V3.65）**：`RealIO`（CupSkills 的实机 IO：FastArm TCP、连续 IK 直线段 / 关节线性插值 → 关节路径执行、D435i 杯子感知（桌面 z 平移 + 围栏工作区）、STS3215 夹爪换算）、`run_plan_preview` / `run_hover` / `run_execute`、`PipelineArm`、`camera_from_tab`、`RealCupTaskTabUI` |
| `NERO_V366_Real_Cup_Yolo.py` | **实机杯子识别（V3.66）**：`yolo_cfg_from_tab`（Camera 页 YOLOE 设置，文字提示 / -pf 选择同 `_resolve_object_query`）、`perceive_cups_yolo`（detect → fuse_depth → locate_objects → 每个实例轮廓：锥面杯轴、轮廓顶边杯高 `silhouette_height`、`classify` 单杯 / 已叠好、lifted / outside / edge、重复框合并）、`summary` |
| `NERO_V372_Sort_Skills.py` | **分类场景 Agent 技能（V3.72）**：`SortSkills`（继承 `CupSkills` 的运动 / 安全 / 夹爪档案）、`SortTwinIO` / `SortBackendIO`、`SORT_TOOLS` / `SORT_SYSTEM_INSTRUCTIONS`、`run_sort_task`（Agent 循环 + `[V3.72 SKILL SCORE]` + `[V3.72 SORT RESULT]`）、`gui_run_task`（后端 A2 钩子入口）、`twin_episode`（`--twin`） |
| `NERO_V381_Yolo_Train.py` | **YOLOE 精调与评估（V3.81 / V3.82）**：V3.82 加 `TrainPage` 第 5 步（应用 / 恢复模型）、1280 训练；`scan` / `class_table` / `plan_dataset` / `export_dataset`、`linear_probe_freeze`、`evaluate` / `compare`、`run_job`（子进程：训练 → 原 / 新模型评估 → `eval.json`）、`TrainJob`（启动 / 进度 / 停止 / `pid_alive`）、`find_unfinished`、`save_model` / `list_saved` / `discard_run`、`TrainPage`（相机高级测试 ⑤） |
| `NERO_V379_Camera_Lab.py` | **相机高级测试（V3.79 / V3.80）**：V3.80 加 `autotune` / `roi_stats` / `judge_brightness` / `save_named` / `activate_named` / `lighting_check` / `noise_verdict` / `locate_fn` / `accuracy_verdict` / `Dataset.class_counts`；`apply_saved_profile`、`Dataset`（类别子文件夹 + YOLO 分割标签 + meta）、`dets_to_anns`、`BoxEditor`、`recompute_outline` / `grabcut_poly` / `clip_poly`、`measure_noise`、`accuracy_trials`、`CameraLab` 窗口（4 页）、`open_lab` |
| `NERO_V378_D435i_Bench.py` | **D435i 单机工具（V3.78）**：`load/save/apply_profile`（`NERO_CALIB_DIR/d435i_profile.json`）、`FilterChain`（空间 / 时间 / 补洞）、`median_stack`、`noise_report`、`board_pose` / `inner_corners` / `T_bench_cam_from_pose`（ChArUco 板 = 坐标系，z 朝上）、`accuracy_row` / `summarize` / `write_results`、交互模式 `profile` / `noise` / `accuracy` / `capture` |
| `NERO_V377_Stale_Procs.py` | **残余进程检查（V3.77）**：`classify`（按 argv 认 ROS / MoveIt / RViz / 实机驱动 / 任何文件夹的 `NERO_*.py`，不认控制台和编辑器）、`stale_procs`、`stop_procs`（INT→TERM→KILL，进程组）、`--list` / `--stop`（启动脚本用） |
| `NERO_V375_Collision_Check.py` | **碰撞预检（V3.75）**：`world_boxes`（桌面 + 分类框）、`so101_parts`（SO-101 + link5–7 粗略盒子，按候选关节 FK）、`obb_overlap`、`moveit_contacts`（`/check_state_validity` 全部碰撞对）、`classify_pairs`（blocking / 只有 MoveIt 夹爪模型）、`assess`、`official_gripper_parts`（原装夹爪估计外形，只给测试模拟 MoveIt 用）、`rect_corners` / `rect_dist`（占地矩形） |
| `NERO_V374_Vision_Review.py` | **LLM 看图复核（V3.74）**：`annotate`（轮廓 + #编号 JPEG）、`post_vision`（OpenAI Responses input_image / chat image_url）、`VisionReviewer`（关键时刻、布局缓存、失败只 WARN 一次）、`apply_review`（按回答设类别、列出与几何的分歧） |
| `NERO_V368_Real_Task_Record.py` | **实机任务记录（V3.68）**：`TaskRecorder`（每个工具调用前后截图、steps.jsonl、summary.txt，目录 `task/` 或 `NERO_V368_TASK_DIR`）、`step_line` / `task_summary`（日志）、`fingertip_points`（模型指尖叠加）、`roll_sweep`（偏转角扫描） |
| `NERO_V365_STS3215_Gripper.py` | **SO-101 实机夹爪（V3.65）**：Feetech STS 协议（取自用户工具）、`SO101RealGripper`（open_deg / open_gap / clamp / status）、角度↔指尖缝↔仿真虚拟开口换算、夹紧扭矩换算、`SimServo` 模拟舵机 |
| `NERO_V361_Cup_Stack.py` | **叠杯子离线试验（V3.61）**：`release_trial` / `release_sweep`（只有杯子的 MuJoCo 松手试验）、`choose_release_params`、严格 6-DoF `pose_ik`（`CS.ik_tool` 会丢姿态，别用它算姿态）、`rim_pinch_pose`、`grasp_reachability`、`plan_cup_stack`（5 个航点）、`run_study`；结果存 `config/cup_stack_study_v361.json`（静态文件，运行时不写） |
| `config/strategies/` | 内置技能 JSON（只读，与 `builtin_strategy_presets()` 完全一致）：`egg_grasp_v345_baseline`（EB，`default.json` 是它的副本）、`dense_cluster_anti_poke`（DP）、`hover_dry_run_safe`（HD）、`quick_hover_verify`（QH） |
| `NERO_V308_Camera_Perception.py` | V3.08–V3.11 几何鸡蛋感知（仿真和“几何法”在用）——**字节级冻结** |
| `NERO_V326_Wrist_Camera.py` / `NERO_V331_Fixed_Camera.py` | 仿真里的腕部相机 / 固定相机模式 |
| `NERO_V343_Scenes.py` | 仿真场景数据（`fill_egg_holder` / `store_in_safe` / V3.61 `stack_cups`：`CUP`、`CUP_XY`、`cup_body_xml`、`make_stack_cups_xml`、`cup_task_state`）；`SCENES_REV="V3.61"`，`VERSION` 保持 V3.44 |
| `NERO_V2_7_1_Unified_Backend.py` | MuJoCo 仿真后端（含抓取/抬升/转腕/分层入槽/回撤状态机、规划调用、`run_sim`）；V3.60 只在一个已有 A2 块里加了仿真技能页的一行调用 |
| `NERO_V2_7_1_Agent.py` | GPT / VLM Agent（技能契约调用与异常恢复决策）；V3.60 任务结束打印 `[V3.60 SKILL SCORE]` 并写 `logs/v360_skill_scores.jsonl` |
| `NERO_V71_Hybrid_GPU_Planner_Core.py` | cuRobo + MoveIt2 混合运动规划核心 |
| `tests/` | `test_v3_02` 至 `test_v3_60` 全套离线/GUI 单测 + `check_release.sh` |

## 6. 实机双相机标定与感知关键设计（V3.47.2 – V3.58 演进总结）

### 6.1 主相机手眼标定提速与精度优化（V3.55）
- **雅可比快速逆解规划**：`plan_auto_targets` 用阻尼最小二乘雅可比伪逆替代慢速数值 IK，自动采集规划耗时从 ~3.5 s 降至 `< 0.5 s`，同时强制校验轨迹路径不越安全围栏。
- **混合深度/PnP 尺度统一**：D435i 在不同倾角下可能部分姿态用 IR 深度、部分姿态退回 RGB PnP（当打印码填 40 mm 而实测 38.5 mm 时会产生 ~30 mm 阶跃）。`calibrate()` 自动将全批次统一为同一观测源并用中位数深度比值对齐尺度，结合留一法（LOO）自动剔除坏点。

### 6.2 腕部相机内参 + Eye-in-Hand 联合标定（V3.56 – V3.58）
1. **130° 广角桌面标定的三大物理痛点与 V3.58 根治方案**：
   - **痛点 A（近似正视平面奇异性导致 `fx` 飙升至 `2147~5164 px`）**：标定板平放桌面且倾角较小时，张氏平面标定中焦距 $f$ 与距离 $t_z$ 共线（$f/t_z \approx \text{const}$）。**V3.58 方案**：在 `calibrate_intrinsics` 中引入**机械臂正运动学（`T_base_flange`）3D 位移锚定**，在广角物理焦距区间 `[0.31*w, 0.78*w]`（`600~1500 px`）内联合最小化 2D 重投影 RMS 与 3D 手眼位移残差，直接锁死真实广角焦距（`~705 px`，桌面距离 `~250 mm`）。
   - **痛点 B（画面下沿黑色夹爪阴影与塑封膜反光拉偏角点）**：**V3.58 方案**：开启 `CORNER_REFINE_SUBPIX` + `tryRefineMarkers`，并通过**干净子集去畸变 + 平面 RANSAC 单应性检验（`_clean_outlier_corners`）**自动剥离每张图里偏离 `> 1.15 px` 的 1–3 个孤立反光/夹爪遮挡坏角点（保留其余干净角点），而对 `>= 4` 个坏角点的运动模糊帧则整张剔除。
   - **痛点 C（起点偏左导致采样集中在左侧 + 纸面微翘）**：**V3.58 方案**：`plan_intr_auto_targets` 读取起点标定板实际位置 `s0_board["center_frac"]` 作为最远点采样种子，将四向及对角倾视基线提升至 `18°–28°`；`calibrate_eye_in_hand` 将 2D 深度比例因子 `alpha_z` 拓宽至 `[0.12, 1.85]`（以 `axy=1.0` 起算），并在自动采集达标后**一键同步保存 `wrist_intrinsics.json` 与 `wrist_handeye_calib.json`**。

## 7. 版本简史表（V3.43 – V3.85；V4 起只写在第 0 节）

| 版本 | 核心改动内容 |
| :--- | :--- |
| V3.43 – V3.46 | 场景启动前选择（`NERO_SCENE`）；主相机手眼标定四步状态灯；OpenCV Qt 插件导致 RViz 崩溃修复（`clean_child_env`、`_import_cv2`） |
| V3.47 / V3.47.1 | YOLOE-26 视觉/文字提示定位 + 椭球轮廓与局部桌面平面 3D 拟合（解决 D435i 白鸡蛋深度压扁问题）；标定与定位配置持久化及动态校验 |
| V3.47.2 | Treeview 表格自适应行高与列宽、画面标签防重叠避让、ROI 局部平面拟合 4× 提速（~0.25 s）、YOLO GPU/CPU 设备日志 |
| V3.48 | 4 姿态碰点法 TCP 标定（`calibrate_tcp`）、目标正上方悬停预演（`hover_above_target`）、PF 开放词汇多物体定位、清除标定按钮 |
| V3.49 | 新增独立实机腕部相机模块 `NERO_V349_Real_Wrist_Camera.py`：UVC 参数锁定、内参标定、Eye-in-Hand 手眼标定、零先验 6 孔蛋托识别 `locate_egg_holder`、自动采集路径安全区检查 |
| V3.50 | 主从相机双 `560×315` 实时画布、腕部静止/清晰度/过曝质量门禁、TCP 准星与 `r=21mm` 包络圆投影、粗到精定位 `wrist_refine_target` |
| V3.51 | 腕部独立 ArUco 设置（默认 24 mm）、可见性感知自动 Eye-in-Hand 采集、控制台底部 9 步全流程状态灯栏（①~⑨） |
| V3.52 | 8 参数 `CALIB_RATIONAL_MODEL` PnP 完整畸变透传、抗 IPPE 翻转的点对偶 Eye-in-Hand 求解器、非阻塞后台采集、示教按钮右对齐 |
| V3.53 | D435i 默认深度流升级为 `1280×720 High Accuracy`、V1.11 示教退出修复、待断电位置（Park Pose D）自动退示教与 XY 围栏豁免 |
| V3.54 | 适配 NERO **V1.2.1 固件（`NeroFW.V121`）**：退出示教前后强制 `set_follower_mode()` + 关节保持，修复退示教掉使能问题 |
| V3.55 | 主相机手眼标定 6× 提速（雅可比快速逆解 + 6 帧早停 + 混合 PnP/深度自动对齐 + LOO 坏点剔除） |
| V3.56 | 腕部 Eye-in-Hand 标定优化：纯平移初值探测 + 穹顶采样规划 + 全分辨率 ROI 亚像素 ArUco + 160 mm 杆臂约束与单轴尺度自标定 |
| V3.57 | 桌面 ChArUco 标定板全自动内参采集（`▶ 自动采集`）+ 24 角点 ChArUco 腕部手眼标定 + 8 参数防过拟合门禁 + 2D 各向异性尺度自标定 |
| **V3.58** | **机械臂运动学（FK）锚定广角内参求解器**（根治平面小倾角下 `fx=2147~5164 px` 退化）+ **RANSAC 单应性孤立坏角点剥离**（消除夹爪阴影/反光拉偏）+ **多帧亚像素稳像平均** + **内参/手眼一键双保存** |
| V3.59 | `NERO_V359_Strategy.py` 45 项技能旋钮 + 技能名片 + 「技能参数旋钮」页 + 无夹爪多点悬停预演；主相机标定标签改用结果自带 `good` |
| **V3.60** | 默认技能 EB 严格还原 V3.58（悬停 100 mm、表格顺序 + 可信优先，V3.59 默认值改为 QH）；技能编号 EB/DP/HD/QH；发布包运行时只读；仿真注入 6 个后端环境变量（只注入差异）；仿真窗口技能页；仿真任务打分 Y；腕部 USB 悬停值不跟随技能 |
| **V3.61** | 第三个仿真场景 `stack_cups` 叠杯子；离线松手 / 可达性试验 → 技能 CS + 第 ⑥ 组 9 个旋钮（离线试验✓，未接入运行代码）；技能页分区折叠 + 一键全部折叠/展开；技能名称后带缩写；后端 / Agent / Camera 页未改 |
| **V3.62** | 叠杯子 Agent 技能（填 API key + 输入任务即可在仿真里叠杯子）；后端 RUN TASK A2 块加 `stack_cups` 分支；杯子原点改杯口中心 + 卷边硬接触 + 与质量无关的杯子接触；第 ⑥ 组 11 旋钮 `[仿真技能✓]`；修正 V3.61 抓放翻转不一致；替身试验 16/16 |
| **V3.63** | 修复叠杯子放置 J7 越限急停（联合规划 + 逐点轨迹检查 + 先转腕再平移 + 急停即停解锁重试 + 不做小修正）；固定主相机 D435i 杯子感知（相机进程分支）；替身带 URDF 运动学与相机渲染；试验 20/20（相机 4/4） |
| **V3.64** | 新场景 `stack_cups_so101`（SO-101 夹爪 + 7 mm 转接环 + 偏转 45°，后端不变）；夹爪档案（抓取坐标系、固定指在外、沿杯壁下探、抬起 / 搬运后摆正等待、低位松手 + 松手后外移）；通用：全角度回退、搬运优先规划关节解、关节停稳等待；SO-101 替身试验 |
| **V3.85** | 主相机手眼标定加固（红外深度平整簇优先采纳 + PnP 运动学探针与 1D 最优尺度自校准，抗长曝光白纸晕光尺度偏差） |
| **V3.84** | 主相机多帧跟踪（固定 ID + EMA + 位移重置 + 抓前重检）+ `egg carton` 精调模型联合算 6 孔坐标与空满状态 + 桌面平面锁定与漂移监控 + 10 帧 A/B 对比评测 |
| **V3.83** | GPU 自修复（start_nero 预检 + nvidia_uvm 免密/交互重载 + 控制台 pkexec 修复按钮）；组合模型（严格单复数匹配、Menubutton 多选组合、按物体分配提示词、IoU 0.5 去重叠框、标注用组合模型）；深度中值滤波与蛋表面到几何中心换算 |
| **V3.82** | 精调模型应用到 Camera 页 / 实机（V347 固定类别 + 不认识的物体交给原模型）；标注辅助（同义提示词、低分候选一键确认、视觉样例、精调模型重新标注）；镜面亮斑 / 亮度下限 / 伽马；训练 1280 |
| **V3.81** | 相机参数文件另存 / 打开；「⑤ 训练 / 评估」：数据检查 → 一键 YOLOE 精调（快速 / 完整）→ 原 vs 新模型同一验证集评估与结论 → 保存模型 |
| **V3.80** | 相机高级测试：一键调参 + 命名参数组 + 连接后光照检查；噪声结论；任意物体定位精度；类别清单采集 |
| **V3.79** | Camera 页「相机高级测试」窗口：相机参数锁定并自动套用、深度噪声、定位精度、任意物体采集 + 自动标注 + 框级复核 |
| **V3.78** | D435i 单机工具：固定相机参数、深度滤波对比、鸡蛋定位精度（ChArUco 板坐标系）、训练图采集 |
| **V3.77** | 启动仿真前列出并关闭残余进程（控制台 + 启动脚本共用 `NERO_V377_Stale_Procs.py`）；分类：自己的直线路径与规划一致（手腕边走边转）、夹物关节余量 ≥ 10°、安全停原因写进结果 |
| **V3.76** | 搬运防发散（软指垫 + 持物慢 3 倍）+ 框壁短段避开后端削壁 + 安全停后状态对齐 / 按最后位置打分 + 开始前退开；SO-101 偏转 −90°（动指在上）；停止仿真限时 + 倒计时 |
| **V3.75** | sort_items 框缩小外移 + 放入前占地检查；MoveIt 碰撞预检 + 碰撞对日志 + 只有 MoveIt 原装夹爪模型碰撞时走自己检查过的直线路径；替身碰撞检查；SO-101 新转接环偏转 0°（实机旧设置迁移） |
| **V3.74** | 实机杯子识别：几何只测量 + LLM 看图复核（`NERO_V374_Vision_Review.py`）+ 夹爪须下到杯子高度才算夹起 + 桌面偏差提示 |
| **V3.73** | sort_items TF 帧名修复（`sim_obj_banana`）+ 测试替身严格按后端 TF 规则 + 分类得分按 Agent 处理的物体 |
| **V3.72** | 第 5 个仿真场景 sort_items（物品分类放入红 / 蓝框，SO-101，LLM 按提示词分类）；`NERO_V372_Sort_Skills.py`；后端 RUN TASK 钩子加 sort_items 分支 |
| **V3.71** | 运动真到位 + 实测降速 + 失败收尾 / 围栏绕行；漏检重试；规划 ≥ 8° 即停；放置前复查夹着的杯子；叠好按单簇 + 实测高度；监视器实时 |
| **V3.70** | 自动采集闪退修复（Tk 主线程）、`logs/crash.log`、实机日志进 console.log、示教负载选项 |
| **V3.69** | 真机首次套好后的加固：验证前让开视线、以相机判断夹住、规划三候选取最优 + 15 s 预算、YOLOE 强制 GPU、“在夹爪里”需靠近夹爪、速度档 1X–10X、任务录像 |
| **V3.68** | 实机抓杯“抓了再判断”+ 修陈旧倾斜 bug；规划记忆角度 + 限时全角度；识别计时 / 只在失败存快照；指尖叠加校偏转角；偏转角扫描；`task/` 每步前后截图记录 + 每步日志 + 结束总结 |
| **V3.67** | 实机抓杯先对准 → 原地转腕（两指沿杯子半径）→ 两段下探；实机离杯壁 8 mm；实测安装 / 碰点指尖修正；倾斜可信度、夹爪遮挡、失败快照；4–8° 规划可执行；空夹标定 |
| **V3.66** | 实机杯子识别 = Camera 调试页 YOLOE 流水线（同一检测器 / 模型 / 取帧 / 3D 定位）+ 锥面杯轴 + 轮廓顶边量杯高 + 单杯 / 已叠好；YOLOE 不可用即终止；监控框画 YOLOE 轮廓 |
| **V3.65** | 控制台「NERO实机任务」TAB：叠杯子 · SO-101 仿真技能和参数原样上实机（RealIO）；STS3215 夹爪驱动（位置 + 扭矩上限夹紧）；V313 关节路径执行（`/execute_trajectory` + 路径围栏）；运行档位 ①②③；替身当实机身体全流程测试 |

## 8. 早期开发计划（历史记录：其中多数已交付或被 V4 路线替代，现在的待办以第一部分 H6 为准）

### 8.0 核心设计哲学（已与用户对齐确认）
1. **一套大脑，两套身体（仿真与实机 100% 逻辑通用）**：
   - 除底层的“眼睛（MuJoCo 渲染相机 vs 实机 D435i + 腕部相机）”和“手脚（MuJoCo 物理步进 vs 实机 MoveIt + 夹爪）”外，中间层的**目标选优、姿态规划、分阶段下探轨迹、异常恢复状态机**在仿真与实机之间 **100% 共用同一份代码**。
2. **铁打的骨架 + 可拨动的控制旋钮（Control Knobs / Strategy Profile）**：
   - **固定骨架（写死在底层）**：空间坐标变换、正逆运动学（FK/IK）、3D 安全围栏与桌面高度 `z_table` 防撞底线、基本动作工序（全局扫描 → 悬停 → 腕部精修 → 慢速下探 → 柔顺闭合 → 抬升 → 转腕 → 入槽）。
   - **控制旋钮（抽离为结构化 JSON 策略包）**：将所有与场景/物体相关的排序权重、姿态偏好权重、悬停高度、夹爪张合裕量、分段速度比抽离为 12 个标准旋钮，保存在 `config/strategies/*.json` 中，仿真和实机直接共读同一份策略文件。
3. **拒绝低效人工调参：用「带噪仿真最优化试验」自动寻找最优旋钮组合**：
   - 用户不希望靠人工拍脑袋去试参数，而是通过**在仿真中注入真实传感器噪声与尺寸扰动（Domain Randomization，防止仿真过拟合）**，利用 **拉丁超立方正交试验（LHS/DOE）+ 贝叶斯优化 / 进化策略** 在仿真里自动跑 30–50 轮试验，自动算出针对特定场景的**鲁棒最优参数包（Robust Optimal Profile）**，一键存盘供实机直接调用。
4. **与具身智能（Embodied AI）的融合**：
   - 这套控制旋钮既支持通过仿真试验自动寻优，也作为 VLM / Agent 大脑操控物理世界的参数化接口（Parameterized Skill API）——面对新物体或新场景时，Agent 可根据物体语义（易碎/坚硬、密集/稀疏）自动匹配策略包，并在抓空/滑落时通过自反思（Self-Reflection）微调旋钮参数。

### 8.1 阶段 1（V3.59 + V3.60，已实现）：

> **V3.60 实现说明（给接手者）**：
> - 默认技能 EB 与原代码零偏差（`test_v3_60` F2）；V3.59 写在本节下方的 `cam_hover_verify_height_mm=60.0` 已改为 **100.0**，新增 `target_order_mode=table_trusted_first`（默认）。
> - 仿真真正生效的只有 6 项（`SIM_ENV_KNOBS`）；其余旋钮的仿真逻辑仍写死在后端（受 `test_v3_44` 保护），要接入只能在 A2 块 / 独立桥接模块里非侵入地做，或经用户同意重做 `test_v3_44` 基准。
> - 技能目录目前**没有**注入 `observe_scene`（V3.59 文档写的“已注入”不准确），仅「复制 LLM 技能目录」按钮使用。
> - 打分 Y 是用户给的临时公式：s 用小数、t 分钟、z = LLM 往返次数（`[LLM RESPONSE #n]` 的个数）。

（以下为 V3.59 原文）100% 还原原版基准的「技能参数旋钮」+「技能名片 (Skill Card)」+ 无夹爪多点悬停预演 (Dry-Run)

- **核心原则（Baseline 零退化铁律）**：所有拆解出的控制旋钮默认值（保存在 `config/strategies/egg_grasp_v345_baseline.json`，GUI 启动默认加载）代入后，**必须 100% 严格还原 V2.7 ~ V3.48 已经调好的抓鸡蛋逻辑（零数值偏差）**。
- **核心模块（`NERO_V359_Strategy.py` + `NERO_V312_Console.py` + `NERO_V325_Camera.py` + `NERO_V2_7_1_Unified_Backend.py`）**：
  1. **5 大组共 35 项精确还原旋钮（`KNOB_SPECS` & `BASELINE_KNOBS`）**：
     - **组 ① 候选抓取方向与防碰打分 (`grasp_scoring`)**：`horiz_proj_min_strength=0.25`、`wall_near_margin_mm=30.0`、`w_basket_clearance=1.0`、`w_yaw_rank_penalty=4.0`、`w_center_offset_penalty=0.60`、`neighbor_safe_clearance_mm=3.0`、`w_neighbor_intrusion=0.80`、`neighbor_penalty_cap=-10.0`、`target_order_mode="confidence_then_nearest"`。
     - **组 ② 夹爪预张开裕量与两段慢速下探 (`gripper_approach`)**：`egg_open_margin_mm=16.0`（合格带 `-4.0 ~ +6.0 mm`）、`sphere_open_margin_mm=20.0`、`box_open_margin_mm=15.0`、`poke_retry_bonus_mm=8.0`、`safety_retry_bonus_mm=15.0`、`pregrasp_hover_height_mm=120.0`、`grasp_z_offset_mm=28.0`、`grasp_z_settle_comp_mm=2.5`、`final_approach_dist_mm=20.0`、`final_approach_slow_factor=3.5`。
     - **组 ③ 逆运动学姿态筛选与手腕翻转权重 (`ik_posture`)**：`limit_margin_required_deg=8.0`、`limit_margin_relaxed_deg=4.0`、`limit_margin_bucket_deg=4.0`、`wrist_weight_j1_j3=8.0`、`wrist_weight_j4=4.0`、`wrist_weight_j5=3.0`、`wrist_weight_j6_j7=1.0`、`wrist_proximal_sum_limit_deg=22.0`。
     - **组 ④ 蛋托对齐入槽与邻蛋防扰动门限 (`placement_recovery`)**：`slot_fill_order="numeric_1_to_8"`、`slot_entry_above_release_mm=55.0`、`slot_capture_depth_mm=8.0`、`slot_xy_tol_mm=7.0`、`slot_axis_tol_deg=10.0`、`release_stage1_open_mm=10.0`、`bystander_warn_mm=3.0`、`bystander_abort_mm=8.0`、`object_stale_pos_mm=8.0`。
     - **组 ⑤ 实机悬停复核与无夹爪多点预演 (`hover_dry_run`)**：`cam_hover_verify_height_mm=60.0`、`cam_hover_soft_limit_deg=3.0`、`cam_hover_max_speed_pct=10.0`、`dry_run_transit_z_lift_mm=40.0`、`dry_run_dwell_s=1.2`、`dry_run_wrist_refine=True`、`dry_run_return_home=True`。
  2. **结构化自然语言「技能名片（`skill_card`）」**：
     - 每个 `.json` 策略文件内含 `skill_card`（`name`、`when_to_use`、`when_not_to_use`、`behavior_summary`、`scene_tags`、`sim_benchmark`），支持一键对比 `BASELINE_KNOBS` 自动生成中文行为差异描述，并通过 `export_llm_skill_catalog()` 注入 `observe_scene["strategy_skills"]` 供 LLM 选策调用。
  3. **无夹爪多点悬停预演（Hover Dry-Run）**：
     - 支持在「技能参数旋钮」Tab 与「Camera调试 → ④ 视觉定位」直接执行 `源物体 A 悬停` $
ightarrow$ `跨点安全抬升 (+40 mm)` $
ightarrow$ `下一目标 / 蛋托孔位 / 手动坐标 B 悬停` $
ightarrow$ `回起点姿态`，方便在夹爪未就绪时完整验证视觉定位与跨点搬运动线。

### 8.2 阶段 2（V3.70 起，原 V3.60；因叠杯子场景顺延）：带噪仿真自动最优化试验台（Sim-in-the-Loop Auto-Optimizer）

- **核心目标**：在仿真中引入真实物理噪声（防止仿真过拟合），用科学试验设计（DOE/LHS）与贝叶斯/进化寻优算法自动跑批试验，为不同场景自动找出最优控制旋钮组合。
- **新增与修改模块**：
  1. **新建 `NERO_Sim_Optimizer.py`（带噪仿真寻优引擎）**：
     - **域随机化噪声注入器（Domain Randomization）**：在每次试验的感知输出与物理交互中注入可配置的真实毛刺——目标 3D 位置高斯噪声 $\mathcal{N}(0, 2.0\text{ mm})$、偏航角噪声 $\mathcal{N}(0, 1.5^\circ)$、鸡蛋长短轴尺寸随机浮动 $\pm 1.5\text{ mm}$、蛋托初始位置/角度微扰。
     - **综合目标评价函数 $J(\theta)$**：
       $$J(\theta) = w_{\text{succ}} \cdot \text{成功率(\%)} + w_{\text{safe}} \cdot \text{最小邻蛋安全净空(mm)} - w_{\text{time}} \cdot \text{单颗平均耗时(s)} - w_{\text{joint}} \cdot \text{关节总移动代价(rad)}$$
       内置两档寻优偏好：「稳健优先（Safety-First）」与「效率优先（Speed-First）」。
     - **两阶段自动寻优算法**：
       - **Phase A（拉丁超立方正交抽样 LHS，12–16 轮）**：均匀覆盖 12 维旋钮空间，自动计算各旋钮对成功率与耗时的敏感度排序；
       - **Phase B（高斯过程贝叶斯优化 / 自适应进化 CMA，20–35 轮）**：围绕 Phase A Top-3 种子自动向高分区域收敛，每个候选参数在多组随机噪声种子下评估均值与最差表现。
  2. **控制台寻优工作台 UI**：
     - 选择目标场景（如：`标准稀疏抓蛋`、`密集贴靠抓蛋`、`边缘极限位置抓蛋`），设置试验轮数，点击 **「▶ 启动自动寻优」**；
     - 实时显示每轮试验得分、当前最优旋钮组合，并在完成后自动保存为 `config/strategies/<scene>_optimal.json`。
- **阶段 2 验收标准**：
  - 给定带 `±2 mm` 视觉噪声的测试场景，寻优器在 30–40 轮内收敛，产出的 `<scene>_optimal.json` 在带噪测试集上的成功率与安全净空显著优于初始默认参数；`tests/test_v3_60.py` 全部通过。

### 8.3 阶段 3（V3.71，原 V3.61；叠杯子实机部分已在 V3.65–V3.69 先做）：实机「主从视觉 + 5 cm 悬停预演（Hover Dry-Run）」安全闭环

- **核心目标**：建立虚实统一技能桥接器（`RealSkillBridge`），加载阶段 2 算出的最优策略包，在不触碰真实鸡蛋的前提下，完成“主相机粗定位 → 5 cm 悬停 → 腕部相机精修对齐 → 蛋托孔位 5 cm 悬停复核”的全自动预演闭环。
- **新增与修改模块**：
  1. **新建 `NERO_Real_Skill_Bridge.py`（实机统一技能执行桥）**：
     - 对上提供与仿真完全一致的技能接口（`scan_scene`、`plan_grasp`、`approach_and_refine`、`execute_pick`、`orient_and_approach_slot`、`place_in_slot`、`verify_state`）；
     - 对下串联 `NERO_V347`（D435i 主相机全局定位）、`NERO_V349`（腕部相机 `wrist_refine_target` 精修与 `locate_egg_holder` 6 孔蛋托识别）、`NERO_V315/V316`（3D 安全围栏 + `z_table` 硬限位检查）与 `NERO_V313`（`move_and_settle` + `_wait_still` 停稳确认）。
  2. **实机三级安全运行开关（Console 实机任务面板）**：
     - **档位 1（纯视觉规划预览）**：主从相机识别鸡蛋和蛋托 6 孔，按当前 `StrategyProfile` 计算抓取优先级、最佳抓持偏航角和目标槽位，在画面上画出完整规划结果，机械臂完全不动；
     - **档位 2（5 cm 悬停预演 Hover Dry-Run，默认安全档）**：机械臂自动运动到目标鸡蛋正上方 `hover_height_mm`（如 `50–60 mm`）处停稳 → 腕部相机拍照执行 `wrist_refine_target` 微调水平位置使 TCP 准星精确对准鸡蛋中心 → 随后平移到蛋托目标槽位正上方 `50–60 mm` 悬停对准 → 回安全位。**全程不进入最后 5 cm 下探区、不合夹爪**；
     - **档位 3（实机正式抓放）**：需通过档位 2 复核确认后方可解锁。
- **阶段 3 验收标准**：
  - 实机桌面随意摆放鸡蛋（或假蛋/乒乓球）与 6 孔蛋托，运行「档位 2（5 cm 悬停预演）」，机械臂平顺完成粗定位接近与腕部精修，腕部实时画面中 TCP 准星与真实鸡蛋中心、蛋槽中心偏差 `≤ 2.0 mm`，全程零越界、零碰撞；`tests/test_v3_61.py` 全部通过。

### 8.4 阶段 4（V3.72，原 V3.62）：实机柔顺抓放全流程 + Agent 智能策略调度

- **核心目标**：打通最后 5 cm 慢速垂直下探、真实夹爪柔顺闭合、双重抓持状态校验与失败自动补抓，实现真机连续抓鸡蛋入托，并支持 VLM Agent 根据桌面场景自动调度/微调策略包。
- **新增与修改模块**：
  1. **真实夹爪柔顺控制与双重抓持校验（`verify_state`）**：
     - 下探前按视觉实测鸡蛋短轴宽度 $W_{\text{egg}}$ 张开至 $W_{\text{egg}} + \text{grip\_open\_margin\_mm}$（避免碰翻邻蛋）；
     - 到达抓取高度停稳后，按 $W_{\text{egg}} - \text{grip\_close\_squeeze\_mm}$ 限速柔顺闭合；
     - 垂直抬升至悬停高度后，执行**双重抓持判定**：① 检查夹爪编码器实际停住宽度是否落在 `[min_held_width_mm, W_egg + 2mm]` 区间（若闭合到底 `< 28 mm` 则立即判为空抓）；② 相机复核原桌面位置是否已无鸡蛋。若抓空且未超 `max_retry_per_target`，自动触发回退重抓闭环。
  2. **分层垂直入槽与柔顺释放**：
     - 复用仿真验证成熟的转腕对齐与分层垂直下降逻辑（`V3.02/V3.03`），在蛋槽正上方完成腕部偏航角对齐后，以 `descent_speed_ratio` 慢速垂直入槽、张开夹爪释放并垂直回撤至安全高度。
  3. **VLM Agent 场景自适应策略匹配与自反思记忆**：
     - Agent 在任务开始时根据桌面视觉特征（目标类别、密集程度、距边界距离）自动从 `config/strategies/` 中选择最匹配的仿真寻优策略包（或动态微调旋钮），并在实机执行日志中记录每次抓放的耗时与成败，持续扩充策略经验库。
- **阶段 4 验收标准**：
  - 实机连续抓取多颗鸡蛋（先用假蛋验证 10 次，再用真鸡蛋验证）稳健放入 6 孔蛋托，不磕碰蛋托外壁、不伤蛋壳；改变鸡蛋密集度或更换其他抓取物时，切换/自动匹配对应策略包即可稳定复现；`tests/test_v3_62.py` 全部通过。

### 8.5 V3 逐步完善计划（2026-11-04 与用户确认；V4 准备清单第四组优先）

用户的 V4 准备清单（22 项、8 组，原文要点）与当前状态：

| 组 | 项目 | 状态（V3.82） |
| :--- | :--- | :--- |
| 一 安全和硬件 | 1 急停 / 关节限位 / 工作空间边界 / 速度加速度上限 / 跟踪误差停止；2 SO-101 夹爪（开合、电流上限、位置 + 负载判断抓到）；3 统一机器人模型（新夹爪 TCP 与外形同一份 URDF → cuRobo 碰撞球 / MoveIt / MuJoCo） | 1 部分（围栏、限位、`ARM_NOT_AT_GOAL`、速度档）；2 部分（V3.65 STS3215 位置 + 扭矩上限，无力闭环）；3 未做（MoveIt 仍是原装夹爪，V3.75） |
| 二 感知地基 | 4 照明和相机参数（漫射光、关自动曝光 / 白平衡、防闪烁，之后采图以此为准）；5 腕部 130° 内参（鱼眼 / 高阶畸变）；6 两路手眼标定 + TCP 到检测点实测偏差；7 桌面和蛋托位姿 | 4 V3.78–V3.82 工具已就绪（一键调参 + 参数组 + 参数文件 + 镜面亮斑 / 伽马）；用户车库实测：平均亮度 < 110 且鸡蛋过曝 ≥ 2 % → 结论是光太硬（点光源 + 暗环境），建议加柔光 / 深色哑光垫，待用户实测锁定；5、6 V3.58 已有，需按“实测偏差”验收；7 未做 |
| 三 评测基线 | 8 统一记录（图像、关节、规划、agent 决策）+ 固定条件 20–30 次，按检测 / 规划 / 抓取 / 放置分别统计 | 部分（V3.68 `task/` 记录）；统计未做 |
| 四 感知精度 | 9 微调 YOLO（第 4 步之后采图）；10 D435i 深度滤波 + 多帧平均 + 表面 → 蛋中心；11 两路相机分工 + 多帧跟踪 + 抓取前重检 | 9 采集标注 V3.79–V3.80 ✓、训练评估 V3.81 ✓、应用到实机 + 标注辅助 V3.82 ✓（均待真机验证）；10 测量工具 ✓，接入 Camera 页 V3.83；11 V3.84 |
| 五 规划成功率 | 12 IK 统一 cuRobo、MoveIt 只校验；13 放开绕竖直轴旋转 + 多候选抓取姿态；14 碰撞 padding、抓取段关夹爪-目标碰撞、当前构型作 IK 种子；15 标准化预抓取位（也是 V4 交接位） | 未做（叠杯子 / 分类技能里已有部分：多候选、当前构型起算） |
| 六 动作流畅度 | 16 按轨迹时间参数执行（MuJoCo + 真机）；17 合并分段减少停顿 | 未做 |
| 七 agent 鲁棒性 | 18 每步用感知验证；19 每个技能的失败恢复（重试 / 换姿态 / 放弃）；20 LLM 只能从技能表选、结构化输出、记录每次决策 | 部分（叠杯子 verify / recover、工具契约） |
| 八 V4 准备 | 21 MuJoCo 相机内参和安装位置与真机一致；22 结合 store_in_safe 把大技能拆成原语 | 未做 |

近期版本（每版先交付可在真机 / 实物上验证的东西；顺序可由用户调整）：
- **（已交付 V3.82）精调模型应用到实机（第 9 项收尾）+ 标注辅助 + 曝光改进（2026-11-05 用户要求并入）**：Camera 页模型下拉框列出 `finetuned/` 里保存的模型（读 `model_card.json`）；精调模型按“固定类别”使用（V347 `YoloEDetector` 对它不调用 `set_classes`，按模型自带类别 + 物体名筛选，类似 -pf）；按物体名自动选模型（不在精调模型类别里的物体自动用原模型）；实机任务（V366 `yolo_cfg_from_tab`）随 Camera 页生效；一键切回原模型；会改 V347 / V325，需更新哈希校验与测试。
- **（已交付 V3.81）训练与评估（第 9 项）**：相机高级测试新页「⑤ 训练 / 评估」——从 V3.79 数据集生成 data.yaml（每类子文件夹 → 全局类别号，val 固定不参与训练）；YOLOE-26 精调（ultralytics 8.4 的 YOLOE 训练器，先在用户电脑上用一条命令确认类名 / 参数；子进程 + `clean_child_env`，进度和日志回到界面，训练时提示停掉 Camera 页实时识别）；评估：同一份 val 上原模型 vs 新模型的 mAP50 / mAP50-95（框 + 轮廓）、精确率、召回、每帧 ms，再用 ③ 定位精度比 3D 误差；结果 `metrics.json` + 对比表；模型存 `~/Downloads/objectmodels/finetuned/<名字>/`，Camera 页模型下拉框可选，原模型保留（精调模型只认训练过的类别）。
- **（已交付 V3.83）GPU 自修复 + 组合模型 + 深度滤波与几何中心换算（第 10 项）**：start_nero 启动前预检与 nvidia_uvm 自动重载、控制台「修复 GPU」按钮；修复 finetune_covers 严格匹配，多选 Menubutton 组合模型，YoloEDetector 按物体分配提示词与框去重；Camera调试页可选 5/10 帧中值深度滤波，表面点云至几何质心推算。
- **V3.84 两路相机分工 + 跟踪（第 11 项）**：固定相机三维定位、腕部相机最后对准；多帧跟踪平滑（同一物体 ID、位置滤波）；抓取前在预抓取位重检一次，偏差超限就重新规划。
- **之后（用户在实验室有机械臂时）**：第二组 5–7 的实测验收（TCP 走到检测点量偏差）、第三组评测基线（固定条件 20–30 次分段统计），再进入第一 / 五 / 六 / 七组。

### 8.6 V4 开发目标：接入 SmolVLA（2026-11-04 记录；细节待与用户逐项确认）

- **目标**：在 V3 的“规划 + 技能 + LLM 选技能”的骨架上接入 SmolVLA（LeRobot 的小型视觉-语言-动作模型）：输入两路相机图像 + 关节状态 + 语言指令，输出一段动作（action chunk）。
- **分工设想**：V3 管线负责安全、全局定位和到达**标准预抓取位 / 交接位**（第 15 项）；SmolVLA 从交接位接手最后的接近、抓取、放置等精细动作；结束后交还 V3 做感知验证（第 18 项）和失败恢复（第 19 项）。安全层（第 1 项：限位、围栏、速度、跟踪误差停止）对 SmolVLA 的输出同样生效，不能绕过。
- **数据**：用第 8 项的统一记录（图像、关节、动作、结果）在固定条件下采集示教 / 成功轨迹，作为 SmolVLA 精调数据；相机参数必须是第 4 项锁定的那组（与 YOLO 采图同一条件）。
- **仿真**：第 21 项让 MuJoCo 相机内参和安装位置与真机一致，仿真里可以先做数据和闭环验证；第 22 项把大技能拆成原语，便于和 SmolVLA 的动作段衔接。
- **前置条件**：第一组（安全、夹爪、统一模型）、第二组（标定实测验收）、第三组（评测基线）、第四组（感知精度）至少达到“可量化、可复现”，否则无法判断 SmolVLA 的效果是否来自模型本身。
- **待用户确认**：SmolVLA 负责的动作范围（只做最后 5 cm，还是整个抓放）；动作空间（关节角 / TCP 位姿增量）；控制频率；示教方式（示教模式拖动 / 遥操作 / 仿真生成）；评测指标（沿用第 8 项的分段成功率）。

## 9. 测试环境的坑（给后续开发者的提醒）

- 在没有 `tkinter` / `DISPLAY` 的云端容器环境里，独立 `test_v3_XX_gui.py` 会打印 `skipped` 并返回 0；因此必须在非 GUI 单测（如 `test_v3_57.py` X5、`test_v3_58.py` Y5）中同时包含基于 `unittest.mock` 的 `run_console('sim')`、`run_console('real')` 和 `CameraTabUI` 交互回归测试，确保任何 UI 属性初始化顺序问题在无显示器环境下也能被 100% 捕获。
- 真机 GUI 显示效果（行高、列宽、双画布缩放）最终以用户在 Ubuntu 22.04 实机上运行 `bash tests/check_release.sh` 及实测截图为准。
- 不要在测试中联网下载模型；`ultralytics` 在单测中统一使用 `tests/v347_fake.py` 里的假模块（`F.install()` / `F.uninstall()`）。
- 本地测试辅助脚本在 `tools/dev/`（`run_tests.sh` 逐文件跑测试、`fix_whitelists.py` 扩展版本白名单），运行时不使用。
- 云端容器里 Tk 测试需要 `xvfb-run`，以及一个带 tk 的 Python 3.10（系统 python3 可能没有 `_tkinter`）。
