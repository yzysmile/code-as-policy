"""任务执行器（pickplace.run / clear、rb_server 的 do 指令）的离线测试：Mock 机械臂（逆解、碰撞模型与运动过程为真实计算），
合成世界里有多件物体与容器，分割与跟踪的结果按物体的当前位置与机械臂的当前位姿渲染。

合成世界的规则：夹取与碰撞由独立判定决定（test_judge.Judge，不用被测程序的模型）：夹爪静止时闭合，两指从两侧夹住物体、与侧面的竖直
重叠足够时物体被拿起（从桌面上消失，随夹爪刚性运动），否则两指合到目标；松开时物体转正后竖直落到支撑面（容器内底、格的内底、桌面等），
按 bounce 的设置在 take 返回后改到桌面上的另一处（放入后弹出）。Mock 机械臂实际执行的全部运动（含夹持物体时）按真实外形检查碰撞，
各场景结束时断言没有碰撞（World.assert_clean）。容器的估计预先写入缓存（pickplace.box_cache_put），不执行“移到容器上方观察”。

    cd rb && CALIB=/tmp/calib_rb.json PYTHONPATH=../../robot_utils/src uv run --no-project --python 3.11 \
      --with numpy --with pyyaml --with opencv-python-headless --with pin --with scipy --with pytest python -m pytest test_run.py -q

tray7 的格号自 2026-12-01 16:03 起采用用户的编号（旧 → 新：0→1、1→2、2→5、3→3、4→4、5→6、6→7；放置位序号 = 格号 − 1）。
本文件的断言与说明（包括对过去实机记录的转述）一律按新编号书写。
"""

from __future__ import annotations

import time
from collections import OrderedDict

import cv2
import numpy as np
import pytest

import dest as dst
import dest_model
import dest_pose
import grasp_geom as gg
import hull as hl
import opening
import pickplace as pp
from test_approach import ARM, svc  # noqa: F401  （fixture：与实机相同的 home 位姿）
from test_hull import basis, box, foot_point, render
from test_judge import Box, Holed, Judge, OpenBox, Solid, box_from_points, cylinder

pytestmark = pytest.mark.scenario                         # 端到端场景：快速层（run_tests.sh fast）不运行

H_OBJ = 0.04                                               # 合成物体的高度 m
WALL_SEEN = 0.04                                           # 格里的物体透过开口看得到的深度 m（沿口以下更深的部分被格壁挡住）
BASKET = {"length": 0.28, "width": 0.18, "height": 0.12, "height_upper": 0.135}
SMALL = {"length": 0.20, "width": 0.14, "height": 0.08, "height_upper": 0.095}


_WORLDS: list = []                                         # 本测试中创建的合成世界（结束时打印判定摘要）


@pytest.fixture(autouse=True)
def _judge_summary():
    """每个测试结束时打印合成世界的判定摘要（各次闭合的结果与碰撞事件），失败时便于区分原因；不影响测试结果。"""
    _WORLDS.clear()
    yield
    for w in _WORLDS:
        print("闭合判定：", [(g["name"], bool(g.get("grasped")), round(g["tcp_h"] * 1e3, 1), g.get("why", "")[:80]) for g in w.judge.grasps])
        print("碰撞判定：", w.judge.report())
    _WORLDS.clear()


class World:
    """合成世界：items 为 {名称: {"pts": 体积采样点（左臂基座系）, "text": 文本提示, "foot": 桌面上的中心, "kind": 类别,
    "solid": 真实外形}}。kind："object"（缺省）、"basket"、"tray"、"organizer"（容器，solid 为 test_judge 的 OpenBox / Holed）、
    "slot"（收纳盒中格的沿口薄板，只用于渲染，外形属于 organizer）。物体的 solid 为长方体列表，没有时由点云求出（box_from_points）。"""

    def __init__(self, svc, monkeypatch, items: dict):  # noqa: F811
        self.svc, self.cal, self.items = svc, svc.calib, items
        self.visible = {k: True for k in items}
        self.at_snap: dict = {}                             # snap_id → {名称: (是否可见, 表面点)}：分割按拍摄时的世界状态
        self.blank = np.zeros((960, 1280), np.uint8)
        self.store, self.n, self.tracked, self.held = {}, 0, None, None
        self.last_taken = None                              # 最近一次被夹起的物体（take 返回后按它记账）
        self.held_f: dict = {}                              # 臂 → 被夹持物体在法兰系中的 (体积采样点, 长方体)
        self.bounce: dict = {}                              # 名称 → 放入后弹到桌面上的位置（桌面上的点）；缺省留在容器内
        self.inside: dict = {}                              # 名称 → 它被放进的容器
        self.release_tcp: dict = {}                         # 名称 → 释放时的 TCP
        self.release_pose: dict = {}                        # 名称 → 松开夹爪时的法兰位姿
        self.grasp_pose: dict = {}                          # 名称 → 夹紧时的法兰位姿
        self.rims: dict = {}                                # 格的名称 → 沿口高度 m：格里的物体在沿口以下 WALL_SEEN 以深的部分被格壁挡住
        self.contrast = 1.0                                 # opening.contrast 的替身：合成物体与沿口以上的背景可区分的比例
        self._renders: OrderedDict = OrderedDict()          # 渲染结果的缓存（_render）
        monkeypatch.setattr(opening, "changed", self.changed)
        monkeypatch.setattr(opening, "contrast", lambda *a, **k: self.contrast)
        svc.robot.left_arm.backend.max_joint_speed = 1.0
        for side in ("left", "right"):                   # 与实机的缺省值相同（夹具为 10 s：关节变化超过 1 rad 的搬运段会超时）
            svc.arm(side).settings.motion_timeout = 30.0
        snap0 = svc.cmd_snap

        def cmd_snap(cams=None):
            r = snap0(cams)
            self.at_snap[r["snap_id"]] = {k: (self.visible[k], self.items[k]["pts"].copy()) for k in self.items}
            return r

        svc.cmd_snap = cmd_snap
        svc.segment, svc.segment_each = self.segment, self.segment_each
        svc.track_start = lambda image, points, out_dir, n_frames=150: self.track_start(points, image)
        svc.track_step = lambda sid, image: {"index": self.n, "masks": self.frame(), "seconds": 0.0}
        svc.track_stop = lambda sid: {"frames": self.n}
        svc.load_mask = lambda key: self.store[key]
        # 夹取、松开与碰撞：独立判定（夹爪被物体挡住时 Mock 的开度停在物体宽度处，close_and_check 与 grasp_held 照常读取开度）
        self.judge = Judge(svc, ARM, self.scene, self.graspable, self.on_grasp, self.on_release)
        _WORLDS.append(self)
        take0 = pp.take

        def take(*a, **k):
            out = take0(*a, **k)
            self.after_take(out, a[3])
            return out

        monkeypatch.setattr(pp, "take", take)

    # ---- 渲染 ----
    RENDER_CACHE = 48                                       # 缓存的渲染结果个数（每个 960 × 1280 字节）

    def _render(self, key: tuple, pts, make):
        """make() 的渲染结果（uint8 掩码），按 key（相机, 位姿）与点云对象 pts 缓存：同一次拍摄的掩码被分割、逐点分割、跟踪初始化等
        多次取用，约 70% 的渲染是重复的。条目持有点云对象的引用（其标识不会被复用），并核对抽样指纹（点云被原地修改时不命中）。
        返回新的布尔数组，调用方可以修改。"""
        P = np.asarray(pts)
        fp = (P.shape, P[::max(1, len(P) // 32)].tobytes())
        key = key + (id(pts),)
        ent = self._renders.get(key)
        if ent is not None and ent[0] is pts and ent[1] == fp:
            self._renders.move_to_end(key)
            return ent[2] > 0
        m = make()
        self._renders[key] = (pts, fp, m)
        if len(self._renders) > self.RENDER_CACHE:
            self._renders.popitem(last=False)
        return m > 0

    def head(self, pts):
        return self._render(("head",), pts, lambda: render(hl.View.head(self.cal, ARM, self.blank), pts))

    def wrist(self, pts, pose6, arm=ARM):
        """arm 的腕部相机在 pose6 时的渲染；pts 为 ARM 基座系中的点。"""
        def make():
            p = pts if arm == ARM else self.cal.to_arm(ARM, arm, pts)
            return render(hl.View.wrist(self.cal, arm, pose6, self.blank), p)
        return self._render(("wrist", arm, np.asarray(pose6, float).tobytes()), pts, make)

    def masks(self, sid, cam) -> dict:
        state = self.at_snap.get(sid) or {k: (self.visible[k], self.items[k]["pts"]) for k in self.items}
        if cam == "head":
            return {k: self.head(p) for k, (vis, p) in state.items() if vis}
        arm = cam.split("_")[0]
        pose = self.svc.snaps[sid]["poses"][arm]
        return {k: self.wrist(p, pose, arm) for k, (vis, p) in state.items() if vis}

    def changed(self, svc_, sid0, sid1, cam, solid=False):
        """opening.changed 的替身：两次拍摄之间位置或可见性发生变化的物体，在两次拍摄中的轮廓之并（合成世界没有彩色图像，
        也没有明暗变化：全部变化的像素都属于物体本身）。"""
        s0, s1 = self.at_snap[sid0], self.at_snap[sid1]
        out = np.zeros(self.blank.shape, bool)
        for k in self.items:
            (v0, p0), (v1, p1) = s0[k], s1[k]
            if v0 == v1 and (not v0 or np.array_equal(p0, p1)):
                continue
            for vis, pts, sid in ((v0, p0, sid0), (v1, p1, sid1)):
                if vis and self.inside.get(k) in self.rims:  # 在格里：只看得到沿口以下 WALL_SEEN 以内的部分（其余被格壁挡住）
                    h = (np.asarray(pts, float) - np.asarray(self.cal.table_p[ARM], float)) @ self.cal.table_n[ARM]
                    pts = np.asarray(pts, float)[h >= self.rims[self.inside[k]] - WALL_SEEN]
                    vis = len(pts) > 0
                if vis:
                    arm = cam.split("_")[0]
                    out |= self.head(pts) if cam == "head" else self.wrist(pts, self.svc.snaps[sid]["poses"][arm], arm)
        return out

    @staticmethod
    def inst(mask, prompt):
        return {"prompt": prompt, "score": 0.9, "area_px": int(mask.sum()), "mask": mask}

    def segment(self, sid, cam, text=None, point=None, neg=None):
        """文本提示：短语相同的物体；点提示：掩码包含该点的物体（neg 给出时排除掩码包含任一负点者）。"""
        out = []
        for k, m in self.masks(sid, cam).items():
            if not m.any():
                continue
            if text is not None:
                if self.items[k]["text"] != text:
                    continue
            elif point is not None and not m[int(round(point[1])), int(round(point[0]))]:
                continue
            if point is not None and any(m[int(round(v)), int(round(u))] for u, v in (neg or [])):
                continue
            out.append(self.inst(m, "text" if text else "point"))
        return out

    def segment_each(self, sid, cam, points, text=None):
        ms = self.masks(sid, cam)
        empty = np.zeros(self.blank.shape, bool)
        hit = [self.inst(next((m for m in ms.values() if m[int(v), int(u)]), empty), "point") for u, v in points]
        txt = [self.inst(m, "text") for k, m in ms.items() if text and self.items[k]["text"] == text and m.any()]
        return txt + hit

    # ---- 跟踪：初始化点落在哪件物体上就跟踪哪一件 ----
    def track_start(self, points, image=None):
        # 初始化点是按拍摄 image 时的位姿与世界状态给出的：按那一刻渲染（机械臂此后已经运动，按当前位姿判断会选错物体）
        pose, state = self.svc.arm(ARM).get_pose(), {k: (self.visible[k], self.items[k]["pts"]) for k in self.items}
        for sid, sn in self.svc.snaps.items():
            if any(f.get("raw") == image for f in sn["files"].values()):
                pose, state = sn["poses"][ARM], self.at_snap.get(sid, state)
                break
        pts = np.asarray(points, float).reshape(-1, 2)
        score = {}
        for k, (vis, p_) in state.items():
            if vis:
                m = self.wrist(p_, pose)
                score[k] = sum(int(m[int(np.clip(v, 0, 959)), int(np.clip(u, 0, 1279))]) for u, v in pts)
        self.tracked = max(score, key=score.get)
        # 第 0 帧的掩码属于初始化所用的那张图像：按拍摄它时的位姿渲染（真实的跟踪器对给定图像返回掩码；按当前位姿渲染时，
        # 机械臂在初始化的几十毫秒里已经移动，估计器的第一个视角与其位姿不符）
        return {"sid": "t", "index": 0, "masks": self.frame(pose), "seconds": 0.0}

    def frame(self, pose=None):
        m = self.wrist(self.items[self.tracked]["pts"], self.svc.arm(ARM).get_pose() if pose is None else pose)
        self.n += 1
        if not self.visible[self.tracked] or m.sum() < 200:
            return [None]
        self.store[f"m{self.n}"] = m
        return [f"m{self.n}"]

    # ---- 世界的变化 ----
    def tcp(self):
        return self.cal.tcp_of(ARM, self.svc.arm(ARM).get_pose())

    def solid(self, k: str):
        """k 的真实外形：容器为其 solid；物体为长方体列表组成的 Solid（点云被测试代码替换过时按新点云重新求出）。"""
        it = self.items[k]
        if it.get("kind", "object") != "object":
            return it["solid"]
        if it.get("solid") is None or it.get("_solid_of") is not it["pts"]:
            it["solid"], it["_solid_of"] = [box_from_points(it["pts"], self.cal.table_n[ARM], self.cal.table_p[ARM], k)], it["pts"]
        return Solid(k, it["solid"])

    def scene(self) -> list:
        """碰撞判定的场景实体：容器与桌面上（含已放入容器）的物体；被夹持的物体与格的沿口薄板除外。"""
        return [self.solid(k) for k, it in self.items.items()
                if it.get("kind", "object") != "slot" and (it.get("kind", "object") != "object" or self.visible[k])]

    def graspable(self) -> dict:
        return {k: self.solid(k).boxes for k, it in self.items.items()
                if it.get("kind", "object") == "object" and self.visible[k] and not it.get("fixed")}

    def on_grasp(self, arm, k, Ts, T):
        """独立判定判为夹到：物体从桌面上消失，体积采样点与外形随夹爪运动（法兰系中保存）。"""
        it = self.items[k]
        self.solid(k)
        Tf = np.linalg.inv(T) @ Ts
        self.held_f[arm] = ((np.asarray(it["pts"], float) @ Tf[:3, :3].T + Tf[:3, 3]), [b.moved(Tf) for b in it["solid"]])
        it["pts0"], it["solid0"], it["foot0"] = it["pts"], it["solid"], np.asarray(it["foot"], float)     # 拿起前的位姿（弹出时按它摆放）
        self.held = self.last_taken = k
        self.grasp_pose[k] = gg.T_to_pose(np.linalg.inv(self.judge.base[arm]) @ T)
        self.visible[k] = False

    def on_release(self, arm, k, Tr, T):
        """松开：物体从松开时的位姿转正后竖直落到支撑面（test_judge.settle），重新出现在该处。"""
        it = self.items[k]
        P_f, B_f = self.held_f.pop(arm)
        Tp = Tr @ T
        it["pts"] = P_f @ Tp[:3, :3].T + Tp[:3, 3]
        it["solid"], it["_solid_of"] = [b.moved(Tp) for b in B_f], it["pts"]
        n = self.cal.table_n[ARM]
        c = np.mean([b.c for b in it["solid"]], axis=0)
        it["foot"] = c - self.cal.height_of(ARM, c) * n
        self.release_pose[k] = gg.T_to_pose(np.linalg.inv(self.judge.base[arm]) @ T)
        it["release_tcp"] = T[:3, :3] @ self.cal.tcp[arm] + T[:3, 3]
        self.visible[k] = True
        self.held = None

    def after_take(self, out, dest):
        k, self.last_taken = self.last_taken, None
        if k is None or not out.get("released") or self.held == k:
            return
        it = self.items[k]
        self.release_tcp[k] = it.get("release_tcp", self.tcp())
        cname = dest["name"] if isinstance(dest, dict) and "name" in dest else "basket"
        if k in self.bounce:                                # 放入后弹到桌面上的另一处：拿起前的姿态，平移到该处
            self.judge.flush()                              # 此前的运动按物体在容器内检查
            Td = np.eye(4)
            Td[:3, 3] = np.asarray(self.bounce[k], float) - it["foot0"]
            it["pts"] = it["pts0"] + Td[:3, 3]
            it["solid"], it["_solid_of"] = [b.moved(Td) for b in it["solid0"]], it["pts"]
            it["foot"] = np.asarray(self.bounce[k], float)
            self.inside.pop(k, None)
        else:
            self.inside[k] = cname

    def collisions(self, allow=()) -> list:
        return self.judge.collisions(allow)

    def assert_clean(self, allow=()):
        """场景结束时：全部运动中没有不允许的碰撞。allow：确有意图的接触（(部位, 物体名称) 或物体名称）。"""
        bad = self.judge.collisions(allow)
        print(f"碰撞判定：{self.judge.samples} 个样本，检查耗时 {self.judge.seconds:.1f} s；闭合 {len(self.judge.grasps)} 次，夹到 "
              f"{sum(bool(g.get('grasped')) for g in self.judge.grasps)} 次")
        assert not bad, "合成世界的碰撞判定：" + "；".join(Judge.describe(e) for e in bad)

    def cache_container(self, name: str, dims: dict):
        """把容器的估计写入缓存：run 沿用缓存，不执行“移到容器上方观察”。"""
        e1, _, _ = basis(self.cal)
        est = dict(dims, centre=self.items[name]["foot"], axis=e1)
        pp.box_cache_put(self.svc, ARM, self.head(self.items[name]["pts"]), est)
        return est


def left_arm_only(monkeypatch):
    """选臂预检（pickplace 引用的 grasp_reachable）把右臂判为不可达：用例只检查单臂的行为，不涉及换臂。
    这些用例的物体（左臂基座系 (-0.42, -0.05) 附近）的抓取位距右臂 home 约 0.71 m，超过单次位移上限 0.65 m，2026-12-04 之前右臂
    因此被预检排除。此后单次位移按预抓取位核对（poses.reach_check），右臂倾斜 45° 的候选在不计相邻物体时可规划，右臂判为可达，
    左臂失败后会换右臂再规划一次（实际被托盘挡住）。"""
    gr0 = pp.grasp_reachable
    monkeypatch.setattr(pp, "grasp_reachable",
                        lambda svc_, arm, t, **kw: (False, "测试：只用左臂") if arm == "right" else gr0(svc_, arm, t, **kw))


def make_world(svc, monkeypatch, objs: dict, baskets: dict, tray=None, cavity=None, sizes=None):  # noqa: F811
    """objs：{名称: 左臂基座系的 (x, y)}；baskets：{名称: ((x, y), 尺寸)}；tray：((x, y), 朝向 °)，带模型 tray7 的托盘
    （位姿估计替换为真值，位姿估计本身由 test_dest_pose.py 覆盖）。cavity：没有模型的收纳盒 "organizer" 与其中的一个格 "slot"
    {"at": (x, y), "body": (长, 宽, 高), "off": (沿 e1, 沿 e2), "slot": (长, 宽, 沿口高)}；多个格时改给
    "slots": {名称: {"off": ..., "slot": ...}}。格按沿口高度处的薄板渲染（开口的掩码即
    沿口的投影），由 opening.measure 测量；收纳盒（不参与任务）与格一起放在容器清单中。sizes：{名称: (长, 宽, 高)}，缺省
    7 × 3 × H_OBJ。返回 (world, 物体清单, 容器清单)。"""
    cal = svc.calib
    _, _, n = basis(cal)
    items, objects, containers = {}, [], []
    for k, xy in objs.items():
        foot = foot_point(cal, xy)
        L, W, H = (sizes or {}).get(k, (0.07, 0.03, H_OBJ))
        pts_, ax_ = box(cal, foot, L, W, H, 0.5)
        items[k] = {"pts": pts_, "text": f"obj {k}", "foot": foot, "axis": ax_, "dims": (L, W, H), "kind": "object",
                    "solid": [Box.on_table(foot, ax_, n, L, W, H, k)], "_solid_of": pts_}
        objects.append({"name": k, "text": f"obj {k}", "height_cm": [max(H * 100 - 1, 0.5), H * 100 + 1],
                        "point": [float(x) for x in np.rint(cal.project_head(ARM, [foot + 0.5 * H * n])[0])]})
    e1, e2, _ = basis(cal)
    for k, (xy, dims) in baskets.items():
        foot = foot_point(cal, xy)
        items[k] = {"pts": box(cal, foot, dims["length"], dims["width"], dims["height"], 0.0)[0], "text": f"basket {k}", "foot": foot,
                    "kind": "basket", "solid": OpenBox(k, foot, e1, n, dims["length"], dims["width"], dims["height"])}
        containers.append({"name": k, "text": f"basket {k}", "height_cm": [dims["height"] * 100 - 2, dims["height"] * 100 + 2],
                           "point": [float(x) for x in np.rint(cal.project_head(ARM, [foot + dims["height"] * n])[0])]})
    if tray is not None:
        origin, yaw = foot_point(cal, tray[0]), float(np.radians(tray[1]))
        mdl = dest_model.load("tray7")
        size = [x / 1e3 for x in mdl["size"]]
        xdir = dest_pose.axes(cal, ARM, yaw)[0]
        tray_dest = dst.from_model("tray", mdl, origin, xdir, n)        # 左臂基座系中的真值
        # 真实外形：外形包围盒减去各格（从内底贯通到顶面）；顶面为模型沿口点拟合的斜面（tray7 一侧低一侧高，残差 < 1 mm）
        rim = np.asarray(mdl["rim"], float)
        top = np.linalg.lstsq(np.column_stack([np.ones(len(rim)), rim[:, 0], rim[:, 1]]), rim[:, 2], rcond=None)[0]
        solid = Holed("tray", "tray", origin, xdir, n, cal.table_p[ARM], size[0], size[1], (top[0] / 1e3, top[1], top[2]),
                      [{"shape": s_["shape"], "c": s_["centre"], "axis": s_["axis"], "length": s_["length"], "width": s_["width"],
                        "floor": s_["floor_h"]} for s_ in tray_dest["slots"]])
        items["tray"] = {"pts": box(cal, origin, size[0], size[1], size[2], yaw, step=0.004)[0], "text": "tray", "foot": origin,
                         "kind": "tray", "solid": solid}
        containers.append({"name": "tray", "text": "tray", "model": "tray7", "height_cm": [10, 13],
                           "point": [float(x) for x in np.rint(cal.project_head(ARM, [origin + size[2] * n])[0])]})

        def estimate(svc_, arm, snap_id, head_mask, model, ignore=None):
            o, y = origin, yaw
            if arm != ARM:                                  # 另一条臂基座系中的同一个位姿
                P = cal.to_arm(ARM, arm, [origin, origin + xdir])
                x0, y0, n_ = dest_pose.axes(cal, arm, 0.0)
                v = np.asarray(P[1], float) - np.asarray(P[0], float)
                o, y = np.asarray(P[0], float) - cal.height_of(arm, np.asarray(P[0], float)) * n_, float(np.arctan2(v @ y0, v @ x0))
            return {"origin": o, "yaw": y, "source": "wrist", "iou": 1.0, "edge_px": 1.0, "warning": None}

        def align_head(cal_, arm, image, model, origin_, yaw_):
            # 合成世界的头部外参就是真值：头部对齐与腕部对齐的位姿相同，头部外参补偿（pickplace.HEAD_FIX）不生效。合成的头部图像没有
            # 托盘沿口的边线，不替换时真实的 align_head 对不齐，run 给出“头部外参没有补偿”的警告。真实图像上的对齐见 test_dest_pose
            return {"origin": np.asarray(origin_, float), "yaw": float(yaw_), "edge_px": 1.0, "seed_px": 1.0, "visible": 1.0, "ok": True,
                    "why": None, "shift_mm": 0.0, "dyaw_deg": 0.0}

        monkeypatch.setattr(dest_pose, "estimate", estimate)
        monkeypatch.setattr(dest_pose, "align_head", align_head)
    if cavity is not None:
        foot = foot_point(cal, cavity["at"])
        L, W, H = cavity["body"]
        cavs = []
        items["organizer"] = {"pts": box(cal, foot, L, W, H, 0.0)[0], "text": "organizer", "foot": foot, "fixed": True, "kind": "organizer"}
        containers.append({"name": "organizer", "text": "organizer", "height_cm": [H * 100 - 1, H * 100 + 1],
                           "point": [float(x) for x in np.rint(cal.project_head(ARM, [foot + H * n])[0])]})
        for sname, sc in (cavity.get("slots") or {"slot": cavity}).items():
            sl, sw, rim = sc["slot"]
            sf = foot + sc["off"][0] * e1 + sc["off"][1] * e2
            items[sname] = {"pts": box(cal, sf, sl, sw, 0.002, 0.0)[0] + (rim - 0.002) * n, "text": sname, "foot": sf, "fixed": True,
                            "kind": "slot"}
            containers.append({"name": sname, "text": sname, "part_of": "organizer", "height_cm": [rim * 100 - 1, rim * 100 + 1],
                               "point": [float(x) for x in np.rint(cal.project_head(ARM, [sf + rim * n])[0])]})
            cavs.append({"shape": "rect", "c": sf, "axis": e1, "length": sl, "width": sw, "floor": 0.0})     # 格从沿口贯通到桌面
        # 真实外形：收纳盒外形减去各格（格的开口按渲染所用的矩形）
        items["organizer"]["solid"] = Holed("organizer", "organizer", foot, e1, n, cal.table_p[ARM], L, W, (H, 0.0, 0.0), cavs)
    world = World(svc, monkeypatch, items)
    world.rims = {c_["name"]: 0.01 * (c_["height_cm"][0] + 1) for c_ in containers if c_.get("part_of")}
    if tray is not None:
        world.tray = tray_dest
        # 托盘各格里的物体同样只看得到沿口以下 WALL_SEEN 以内的部分（放入后的核对 slot_check 按放入前后的图像判断物体在哪个格；
        # 不遮挡时落在内底上的物体在斜视图像中会投影到相邻格的开口内）
        world.rims["tray"] = min(float(s_["rim_lo"]) for s_ in tray_dest["slots"])
    for k, (_, dims) in baskets.items():
        world.cache_container(k, dims)
    return world, objects, containers


def true_estimate(world, monkeypatch):
    """闭环接近照常运动，结束时的估计换为合成世界的真值（中心、长边方向、尺寸），抓取姿态按真值重算（竖直，开合方向横跨物体宽度）。
    抓取点为真实中心加规划给出的偏移（approach.run 的 aim_off / aim_axis：偏离中心的抓取点、立起插入时靠上的一端）。
    用于需要确定的物体位置与抓取姿态的放置逻辑场景。合成世界中闭环接近的估计曾偶发偏离 5~7 cm，原因是跟踪替身的第 0 帧掩码按当前位姿
    而不是初始化图像的拍摄位姿渲染（已修正，见 World.track_start；估计器另加 CuboidEstimator._reseed）；闭环接近本身由 test_approach.py、
    篓子场景与两个收纳盒场景（不用本函数）覆盖。"""
    import approach as ap
    run0 = ap.run
    cal = world.cal

    def run(svc_, arm, t, **k):
        r = run0(svc_, arm, t, **k)
        it = world.items.get(world.tracked) if k.get("pregrasp", True) else None
        if it is None or "dims" not in it:
            return r
        L, W, H = it["dims"]
        n = cal.table_n[arm]
        c_dir = np.cross(n, np.asarray(it["axis"], float))
        psi = float(np.arctan2(c_dir[1], c_dir[0]))
        e = dict(r["estimate"], centre=np.asarray(it["foot"], float), axis=np.asarray(it["axis"], float), length=L, width=W,
                 height=H, height_top=H, height_upper=H + 0.005)
        R = cal.approach_R(arm, np.asarray(it["foot"], float) + H * n, psi, 0.0)
        cf = np.asarray(it["foot"], float)
        if r.get("aim_axis") is not None and abs(float(r.get("aim_off") or 0.0)) > 1e-6:
            ax_ = np.asarray(r["aim_axis"], float)
            ax_t = np.asarray(it["axis"], float)
            cf = cf + float(r["aim_off"]) * (ax_t if float(ax_t @ ax_) >= 0 else -ax_t)     # 规划的偏移（沿真实长边，同向）
        return dict(r, estimate=e, centre_final=cf, R=R, psi=psi, tilt=0.0, mode="top")

    monkeypatch.setattr(ap, "run", run)


def along(cal, v):
    e1, _, n = basis(cal)
    return float((v - (v @ n) * n) @ e1)


def horiz(cal, v):
    n = cal.table_n[ARM]
    return float(np.linalg.norm(v - (v @ n) * n))


def test_independent_judges_on_direct_motions(svc, monkeypatch):  # noqa: F811
    """独立判定本身：不登记任何障碍物（被测程序的路径检查不知道 a、b），用 motion.checked_move 下发关节运动与夹爪指令。
    1. 两指沿 a 的长边张开 2 cm 竖直下降：两指落在 a 的顶面上，记为“手指进入 a”的碰撞，深度约为指尖低于顶面的距离与到侧面距离中较小者；
    2. 竖直抬出后转为横跨 a 的宽度、张开 6 cm：指尖只低于顶面 2 mm 时闭合，判为没夹到（两指合到目标，划过上沿的接触不记为碰撞），
       张开后下降到指尖离桌面 5 mm 再闭合：夹到，两指停在 a 的宽度（3 cm），a 从桌面上消失；
    3. 夹着 a 低空移到 b 的位置：记为“被夹持物体进入 b”；在 b 上方松开后 a 落到 b 的顶面上。"""
    import motion
    cal = svc.calib
    n = cal.table_n[ARM]
    a_ = svc.arm(ARM)
    world, _, _ = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.42, 0.06)}, {})
    it = world.items["a"]
    foot, d1 = np.asarray(it["foot"], float), np.asarray(it["axis"], float)
    c_dir = np.cross(n, d1)
    svc.path_obstacles = []

    def go(tcp, c_, w):
        """TCP 到 tcp、竖直下抓、开合方向 ±c_（取关节变化小者）、两指间距 w。"""
        q_now = np.asarray(a_.get_joints(), float)[:7]
        best = None
        for sg in (1.0, -1.0):
            R = cal.approach_R(ARM, tcp, float(np.arctan2(sg * c_[1], sg * c_[0])), 0.0)
            pose = cal.flange_for_R(ARM, tcp, R)
            try:
                q = np.asarray(svc.plan(ARM, pose)["q_to"], float)
            except Exception:  # noqa: BLE001
                continue
            if best is None or np.abs(q - q_now).max() < np.abs(best[1] - q_now).max():
                best = (pose, q)
        motion.checked_move(svc, ARM, best[0], 0.2, wait=True, gripper=w / float(a_.backend.gripper_max_width_m), q_goal=best[1])

    go(foot + 0.15 * n, d1, 0.02)
    go(foot + 0.02 * n, d1, 0.02)                                     # 指尖低于 a 的顶面（4 cm）2 cm
    ev = world.collisions()
    hit = [e for e in ev if e["part"] == "手指" and e["object"] == "a"]
    print("1.", [Judge.describe(e) for e in ev])
    assert hit and 0.010 <= max(e["depth"] for e in hit) <= 0.021 and not [e for e in ev if e["object"] != "a"], ev
    go(foot + 0.15 * n, d1, 0.02)                                     # 竖直抬出（仍记为手指在 a 内，直到离开顶面）
    n0 = len(world.collisions())
    go(foot + 0.15 * n, c_dir, 0.06)
    go(foot + 0.038 * n, c_dir, 0.06)                                 # 指尖低于顶面 2 mm：只夹住上沿
    motion.set_grip(svc, ARM, 0.0, wait=True)
    g = world.judge.grasps[-1]
    assert g["name"] == "a" and not g["grasped"] and "滑脱" in g["why"] and world.visible["a"], g
    assert float(a_.backend._gripper_target) < 1e-6, a_.backend._gripper_target           # 两指合到目标（没有被物体挡住）
    motion.set_grip(svc, ARM, 0.06, wait=True)
    assert len(world.collisions()) == n0, [Judge.describe(e) for e in world.collisions()[n0:]]      # 没夹到时划过上沿：允许的接触
    go(foot + 0.005 * n, c_dir, 0.06)
    motion.set_grip(svc, ARM, 0.0, wait=True)
    g = world.judge.grasps[-1]
    print("2.", {k: g[k] for k in ("name", "grasped", "width", "overlap", "need", "why")})
    assert g["name"] == "a" and g["grasped"] and world.held == "a" and not world.visible["a"], g
    assert abs(svc._width(ARM) - 0.03) < 0.002, svc._width(ARM)       # 两指停在物体宽度处
    assert len(world.collisions()) == n0, [Judge.describe(e) for e in world.collisions()[n0:]]      # 从两侧夹住：没有新的碰撞
    go(foot + 0.15 * n, c_dir, 0.0)
    bf = np.asarray(world.items["b"]["foot"], float)
    go(bf + 0.15 * n, c_dir, 0.0)
    go(bf + 0.03 * n, c_dir, 0.0)                                     # a 的底面（TCP 下方 5 mm）低于 b 的顶面（4 cm）1.5 cm
    ev = world.collisions()[n0:]
    print("3.", [Judge.describe(e) for e in ev])
    assert any(e["part"] == "被夹持物体" and e["object"] == "b" and e["holding"] == "a" for e in ev), ev
    go(bf + 0.10 * n, c_dir, 0.0)
    motion.set_grip(svc, ARM, 0.08, wait=True)                         # 在 b 上方松开：a 落到 b 的顶面上
    assert world.visible["a"] and world.held is None
    h_a = [float((b.c - cal.table_p[ARM]) @ n) - b.half[2] for b in world.items["a"]["solid"]]
    assert abs(min(h_a) - 0.04) < 0.002, h_a


def test_clear_puts_objects_into_the_container_and_checks_afterwards(svc, monkeypatch):  # noqa: F811
    """整理桌面：两件物体放进同一个容器，落点沿容器长边错开。第二件放入后弹到桌面上：放入后的检查把它改记为失败。"""
    cal = svc.calib
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)},
                                            {"basket": ((-0.39, 0.17), BASKET)})
    world.bounce = {"b": foot_point(cal, (-0.30, -0.20))}
    res = pp.clear(svc, objects, containers[0], execute=True)
    assert res["error"] is None, res["error"]
    assert set(res["arms"].values()) == {ARM}
    rel = [r["name"] for r in res["results"] if r.get("released")]
    assert sorted(rel) == ["a", "b"], res.get("failed")
    bc = world.items["basket"]["foot"]
    off = {k: along(cal, world.release_tcp[k] - bc) for k in rel}
    assert all(horiz(cal, world.release_tcp[k] - bc) < 0.5 * BASKET["length"] for k in rel)      # 都在容器开口内释放
    assert abs(abs(off[rel[0]] - off[rel[1]]) - 0.25 * BASKET["length"]) < 0.015, off             # 第二件的落点错开（poses.SLOTS）
    q = np.asarray(svc.arm(ARM).get_joints(), float)[:7]
    assert np.abs(q - np.asarray(svc.arm(ARM).settings.home_joints, float)[:7]).max() < 0.05      # 结束后归位
    print("clear 跳过:", [(x["name"], x["kind"], x["error"][:260]) for x in res.get("attempts_skipped", [])])
    print("clear 摘要:", {"order": res["order"], "released": rel, "offset_mm": {k: round(v * 1e3, 1) for k, v in off.items()},
                         "tcp_h_mm": {k: round(cal.height_of(ARM, world.release_tcp[k]) * 1e3, 1) for k in rel}})
    if "verify" not in res:                                 # 改动之前的代码：没有放入后的检查
        return
    assert res["verify"]["a"]["state"] == "inside" and res["verify"]["b"]["state"] == "outside", res["verify"]
    assert res["completed"] == ["a"]
    assert [(f["name"], f["kind"]) for f in res["failed"]] == [("b", "unverified")]
    by = {r["name"]: r for r in res["results"] if r.get("released")}
    assert by["a"]["verified"] is True and by["b"]["verified"] is False and by["a"]["dest"] == "basket"
    world.assert_clean()


def test_do_routes_each_object_to_its_own_container(svc, monkeypatch):  # noqa: F811
    """do：两项任务的容器不同，各自在自己的容器上方释放；先后关系 before 得到遵守。"""
    cal = svc.calib
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)},
                                            {"left_box": ((-0.39, 0.17), BASKET), "near_box": ((-0.28, -0.28), SMALL)})
    plan = {"instruction": "a 放进 left_box，b 放进 near_box", "objects": objects + containers,
            "tasks": [{"pick": "a", "place_in": "left_box"}, {"pick": "b", "place_in": "near_box"}], "before": [["b", "a"]]}
    q0 = np.asarray(svc.arm(ARM).get_joints(), float)
    dry = svc.cmd_do(plan)
    assert dry["accepted"] and not dry["executed"] and dry["order"] == ["b", "a"], dry
    assert dry["dest"] == {"a": "left_box", "b": "near_box"} and set(dry["containers"]) == {"left_box", "near_box"}
    assert np.allclose(svc.arm(ARM).get_joints(), q0)       # 只规划：不运动
    res = svc.cmd_do(plan, execute=True)
    assert res["accepted"] and res["error"] is None, res.get("error")
    assert res["completed"] == ["b", "a"], (res["completed"], res["failed"])
    for k, c in (("a", "left_box"), ("b", "near_box")):
        assert horiz(cal, world.release_tcp[k] - world.items[c]["foot"]) < 0.03, (k, c)
    assert {r["name"]: r["dest"] for r in res["results"] if r.get("released")} == {"a": "left_box", "b": "near_box"}
    assert all(v["state"] == "inside" for v in res["verify"].values()), res["verify"]
    world.assert_clean()


def test_do_rejects_before_moving(svc, monkeypatch):  # noqa: F811
    """格式、尚未实现的放置方式、头部图像中找不到物体：都在运动之前返回 accepted: false 与所在阶段。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {"basket": ((-0.39, 0.17), BASKET)})
    q0 = np.asarray(svc.arm(ARM).get_joints(), float)
    plan = {"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "basket"}]}
    r = svc.cmd_do(dict(plan, tasks=[{"pick": "a"}]), execute=True)
    assert not r["accepted"] and r["stage"] == "format"
    r = svc.cmd_do(dict(plan, tasks=[{"pick": "a", "place_on": "basket"}]), execute=True)
    assert not r["accepted"] and r["stage"] == "capability" and "place_on" in r["errors"][0]
    ghost = dict(objects[0], name="ghost", text="obj ghost", point=[40, 40])            # 该像素处没有物体
    r = svc.cmd_do({"objects": [ghost] + containers, "tasks": [{"pick": "ghost", "place_in": "basket"}]}, execute=True)
    assert not r["accepted"] and r["stage"] == "resolve" and r["errors"][0].startswith("ghost："), r
    # 被拒绝时自带带类型的终止失败（signals.rejected），调度器按 failed 处理，不再自行合成
    assert [(f["name"], f["failure_type"], f["trigger"], f["terminal"]) for f in r["failed"]] == [("ghost", "resolve_rejected", "rejected", True)]
    assert np.allclose(svc.arm(ARM).get_joints(), q0)
    world.assert_clean()


def test_do_if_clean_executes_in_one_call_and_holds_on_problems(svc, monkeypatch):  # noqa: F811
    """execute="if_clean"：规划后没有须先处理的问题（"holds" 为空）时同一次调用接着执行；有问题时不运动，返回只规划的结果并带 "held"。
    此前只规划与执行各调用一次，准备阶段（登记、选格、影子检查，2026-11-24 实机 5~7 件时 13~16 s）算两遍。
    影子检查在选格分配之前（只规划、if_clean 与已确认执行 execute=True 都是：测得的高度修正 plan 的高度范围，执行时要用；2026-11-24 ~
    12-01 曾在 execute=True 时挪到任务结束之后），任务记录的 shadow_checks 事件记在任务开始处。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {"basket": ((-0.39, 0.17), BASKET)})
    plan = {"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "basket"}]}
    dry = svc.cmd_do(plan)
    assert dry["accepted"] and dry["holds"] == [] and not dry["executed"] and "checks" in dry, dry.get("holds")
    calls, run0 = [], pp.run

    def run(*a, **k):
        calls.append(a[5] if len(a) > 5 else k.get("execute"))
        return run0(*a, **k)

    monkeypatch.setattr(pp, "run", run)
    res = svc.cmd_do(plan, execute="if_clean")
    assert calls == ["if_clean"] and res["accepted"] and res["executed"] and res["completed"] == ["a"] and not res.get("held"), (calls, res.get("failed"))
    ev = [e for e in svc.rec.run["events"] if e["kind"] == "shadow_checks"]
    assert "checks" in res and len(ev) == 1, ev                                 # if_clean：影子检查在判断之前
    world.assert_clean()

    # 有须先处理的问题（b 的 point 与 a 相同：两件物体指向同一个实例）：不运动
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {"basket": ((-0.39, 0.17), BASKET)})
    objs2 = [dict(o, point=objects[0]["point"]) if o["name"] == "b" else o for o in objects]
    plan2 = {"objects": objs2 + containers, "tasks": [{"pick": "a", "place_in": "basket"}, {"pick": "b", "place_in": "basket"}]}
    q0 = np.asarray(svc.arm(ARM).get_joints(), float)
    held = svc.cmd_do(plan2, execute="if_clean")
    print("holds：", held.get("holds"))
    assert held["accepted"] and held["held"] and not held["executed"] and any("同一个实例" in h for h in held["holds"]), held.get("holds")
    assert np.allclose(svc.arm(ARM).get_joints(), q0)
    with pytest.raises(ValueError):
        svc.cmd_do(plan, execute="yes")

    # 已确认执行：影子检查同样在任务开始处（选格分配之前）
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {"basket": ((-0.39, 0.17), BASKET)})
    res = svc.cmd_do({"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "basket"}]}, execute=True)
    ev = [e for e in svc.rec.run["events"] if e["kind"] == "shadow_checks"]
    assert res["completed"] == ["a"] and "checks" in res and res["holds"] == []
    assert len(ev) == 1 and res["timing"]["checks"]["mode"] == "parallel", (ev, res["timing"].get("checks"))
    assert not [e for e in svc.rec.run["objects"]["a"]["events"] if e["kind"] == "shadow_checks"]   # 不在任务结束处
    world.assert_clean()


def test_snap_gives_a_full_resolution_head_view(svc):  # noqa: F811
    """snap full=True 时另给一张不缩小的头部网格图（files.head.view_full，模型在它上面取 point，不必逐块放大）；腕部图像只给缩小的视图。
    缺省（程序内部的拍摄）不写这张图。"""
    assert "view_full" not in svc.cmd_snap()["files"]["head"]
    out = svc.cmd_snap(full=True)
    full = cv2.imread(out["files"]["head"]["view_full"])
    view = cv2.imread(out["files"]["head"]["view"])
    assert full.shape[:2] == (960, 1280) and view.shape[:2] == (480, 640), (full.shape, view.shape)
    assert all("view_full" not in out["files"][c] for c in ("left_wrist", "right_wrist"))


def test_release_precheck_stops_at_the_first_feasible_candidate(svc, monkeypatch):  # noqa: F811
    """选格的释放位可达性预检（release_reachable，平放）只判断有没有可行候选：遇到第一个可行者即返回。此前找到可行解后仍把其余候选
    （8 个方向 × 7 个倾角）逐个求解：2026-11-24 离线 7 件进托盘时选格的逆解 1914 → 401 次，分配结果不变。"""
    import poses as ps

    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {}, tray=((-0.40, 0.15), 0.0))
    d = world.tray
    log, sq0 = [], ps.solve_qualified

    def sq(*a, **k):
        try:
            q = sq0(*a, **k)
        except Exception:
            log.append(False)
            raise
        log.append(True)
        return q

    monkeypatch.setattr(ps, "solve_qualified", sq)
    ok = [i for i in range(len(d["slots"])) if (log.clear() or pp.release_reachable(svc, ARM, d, i, [None], 0.03)) and log.count(True) == 1 and log[-1]]
    print("各格预检的逆解次数（最后一次为可行者）：", len(ok), "/", len(d["slots"]))
    assert ok, "没有一个格可达：场景不成立"
    for i in range(len(d["slots"])):
        log.clear()
        if pp.release_reachable(svc, ARM, d, i, [None], 0.03):
            assert log.count(True) == 1 and log[-1], (i, log)                # 第一个可行候选之后不再求解


def test_objects_outside_the_tasks_are_registered_as_obstacles(svc, monkeypatch):  # noqa: F811
    """plan 中没有出现在任何任务里的物体不搬运，只作为障碍物登记：进入规划与路径检查的相邻物体清单。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "c": (-0.50, -0.18)},
                                            {"basket": ((-0.39, 0.17), BASKET)})
    seen, take0 = [], pp.take

    def take(*a, **k):
        seen.append(sorted(o["name"] for o in (svc.path_obstacles or [])))
        return take0(*a, **k)

    monkeypatch.setattr(pp, "take", take)
    res = svc.cmd_do({"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "basket"}]}, execute=True)
    assert res["accepted"] and res["error"] is None, res.get("error")
    assert res["obstacles"] == ["c"] and res["order"] == ["a"] and res["completed"] == ["a"], (res["completed"], res["failed"])
    assert seen and all(names == ["basket", "c"] for names in seen), seen
    assert world.visible["c"] and "c" not in world.release_tcp                  # 没有被搬动
    world.assert_clean()


def test_rim_grasp_reaches_take_through_run(svc, monkeypatch):  # noqa: F811
    """plan 的 grasp = "rim" 经 run 传到 take：mode 为 "pinch"，grip 中带 grasp = "rim"（_take 据此选沿口抓取点）。2026-12-05 17:42 实机：
    run 构造 grip 时漏掉 grasp，碗按普通捏取在中心下探，两指在碗内空处互相压紧，被判为夹到并搬运。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {"basket": ((-0.39, 0.17), BASKET)})
    seen = []

    def take(svc_, arm, t, dest, drop=0, obstacles=(), speed=None, mode="auto", grip=None, **k):
        seen.append((mode, dict(grip or {})))
        raise pp.PlanError("测试：只检查 take 收到的抓取方式")

    monkeypatch.setattr(pp, "take", take)
    objs = [dict(o, grasp="rim", round=True) if o["name"] == "a" else o for o in objects]
    res = svc.cmd_do({"objects": objs + containers, "tasks": [{"pick": "a", "place_in": "basket"}]}, execute=True)
    assert res["accepted"], res.get("error")
    assert seen and all(m == "pinch" and g.get("grasp") == "rim" for m, g in seen), seen


def test_obstacle_whose_segmentation_fails_later_reuses_its_registration(svc, monkeypatch):  # noqa: F811
    """只作障碍物的物体第一次登记成功、之后分割失败（point 与图像都没有变化）：沿用上一次的掩码，do 照常接受并在 warnings 中写明；
    point 改过时不沿用，do 被拒绝，错误信息写明它只作障碍物登记（2026-12-04 11:28 红色撮箕，恢复 Agent 误读为自己物体的 point 有误）。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "c": (-0.50, -0.18)},
                                            {"basket": ((-0.39, 0.17), BASKET)})
    plan = {"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "basket"}]}
    assert svc.cmd_do(plan, execute=False)["accepted"]
    world.visible["c"] = False                                                   # 之后的拍摄中分割不到 c
    res = svc.cmd_do(plan, execute=False)
    assert res["accepted"] and res["obstacles"] == ["c"], res.get("errors")
    assert any(w.startswith("c：只作障碍物登记") for w in res["warnings"]), res["warnings"]
    moved = {"objects": [dict(o, point=[o["point"][0] + 3, o["point"][1]]) if o["name"] == "c" else o for o in objects] + containers,
             "tasks": plan["tasks"]}
    res2 = svc.cmd_do(moved, execute=False)
    assert not res2["accepted"] and any("只作障碍物登记" in e for e in res2["errors"]), res2


def test_tray_objects_go_to_fitting_slots_and_are_lowered(svc, monkeypatch):  # noqa: F811
    """带模型的托盘：每件物体放进一个放得进的空格（各占一格），在该格中心上方按格的方向对齐，下放到指尖略高于沿口后松开。"""
    import poses as ps_
    cal = svc.calib
    n = cal.table_n[ARM]
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {}, tray=((-0.44, 0.22), 0.0))
    plan = {"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "tray"}, {"pick": "b", "place_in": "tray"}]}
    tracks, line0 = [], pp.move_line

    def move_line(svc_, arm, pose, speed, holding=False, below=0.0, width=None, **kw):     # 记录直线运动实际的 TCP 轨迹（每 5 ms 一点）
        import threading
        import time as tm
        pts, stop = [cal.tcp_of(arm, np.asarray(svc_.arm(arm).get_pose(), float))], threading.Event()

        def sample():
            while not stop.is_set():
                pts.append(cal.tcp_of(arm, np.asarray(svc_.arm(arm).get_pose(), float)))
                tm.sleep(0.005)

        th = threading.Thread(target=sample, daemon=True)
        th.start()
        try:
            return line0(svc_, arm, pose, speed, holding, below, width, **kw)
        finally:
            stop.set()
            th.join()
            pts.append(cal.tcp_of(arm, np.asarray(svc_.arm(arm).get_pose(), float)))
            tracks.append((holding, pts))

    monkeypatch.setattr(pp, "move_line", move_line)
    dry = svc.cmd_do(plan)
    assert dry["accepted"] and dry["containers"]["tray"]["model"] == "tray7" and set(dry["slots"]) == {"a", "b"}, dry
    assert all(v["id"] is not None and v["reachable"] for v in dry["slots"].values()) and dry["slots"]["a"]["id"] != dry["slots"]["b"]["id"]
    assert not dry["warnings"], dry["warnings"]
    res = svc.cmd_do(plan, execute=True)
    assert res["error"] is None and sorted(res["completed"]) == ["a", "b"], (res["failed"], res["error"])
    rel = {r["name"]: r for r in res["results"] if r.get("released")}
    assert rel["a"]["slot_id"] != rel["b"]["slot_id"]                                   # 一格只放一件
    for k, r in rel.items():
        s_ = next(x for x in world.tray["slots"] if x["id"] == r["slot_id"])
        pose = world.release_pose[k]
        tcp, R = cal.tcp_of(ARM, pose), gg.pose_to_T(pose)[:3, :3]
        assert horiz(cal, tcp - s_["centre"]) < 0.015, (k, r["slot_id"], horiz(cal, tcp - s_["centre"]))
        h = cal.height_of(ARM, tcp)
        # 指尖略高于该格的沿口：夹爪倾斜 / 横滚时最低的指尖比 TCP 低 tilt_floor − 余量（释放姿态绕水平横轴横滚时 TCP 相应抬高）
        lift_ = max(ps_.tilt_floor(R, n) - ps_.TILT_FLOOR_MARGIN, 0.0)
        assert r["lowered"] and s_["rim_h"] + 0.005 < h < s_["rim_h"] + 0.04 + lift_, (k, h, s_["rim_h"], lift_)
        c = R[:, 2] - (R[:, 2] @ n) * n
        c /= np.linalg.norm(c)
        assert abs(c @ s_["axis"]) < 0.2 or abs(c @ np.cross(n, s_["axis"])) < 0.2, (k, c)   # 物体长边沿格的长边或短边
    assert all(v["state"] == "inside" for v in res["verify"].values()), res["verify"]
    # 下放与退回：各为一次 move_line（一段连续运动，不拆段），实际 TCP 轨迹偏离“起点 → 终点”直线不超过 3 mm。
    # 2026-11-18 实机：整段关节插补偏离 34 mm，水瓶在格内横移推动了托盘
    assert len(tracks) == 4 and sum(h for h, _ in tracks) == 2 and sum(not h for h, _ in tracks) == 2, [(h, len(p)) for h, p in tracks]
    for holding, pts in tracks:
        p0, p1 = pts[0], pts[-1]
        d = p1 - p0
        dev = max(float(np.linalg.norm(p - (p0 + np.clip(((p - p0) @ d) / float(d @ d), 0, 1) * d))) for p in pts)
        print("直线运动", "下放" if holding else "退回", "长", round(float(np.linalg.norm(d)) * 1e3), "mm，偏离", round(dev * 1e3, 2), "mm")
        # 释放姿态绕水平横轴横滚时最低的指尖比 TCP 低约 2.5 cm，下放终点的 TCP 相应抬高，下放段可短到约 2 cm
        assert float(np.linalg.norm(d)) > 0.015 and dev < 0.003, ("下放" if holding else "退回", round(float(np.linalg.norm(d)) * 1e3), round(dev * 1e3, 2))
    world.assert_clean()


def test_move_line_goes_straight_and_rejects_objects_on_the_path(svc):  # noqa: F811
    """motion.line_path / move_line：TCP 沿直线下降 8 cm，规划路径与实际轨迹都在直线上；已登记物体在路径上时抛出 PathError，没有运动。"""
    import pytest
    from motion import PathError, line_path, move_line
    cal, a, n = svc.calib, svc.arm(ARM), svc.calib.table_n[ARM]
    pose0 = np.asarray(a.get_pose(), float)
    t0, R = cal.tcp_of(ARM, pose0), gg.pose_to_T(pose0)[:3, :3]
    t1 = t0 - 0.08 * n
    pose1 = cal.flange_for_R(ARM, t1, R)
    path = line_path(svc, ARM, pose1, obstacles=[])
    assert path.shape[1] == 7 and len(path) >= 30
    d = t1 - t0
    for q in path:                                          # 规划的关节路径：每个点的 TCP 都在“起点 → 终点”直线上
        t = cal.tcp_of(ARM, a.fk_pose(q))
        assert float(np.linalg.norm(t - (t0 + np.clip(((t - t0) @ d) / float(d @ d), 0, 1) * d))) < 0.001
    foot = t1 - cal.height_of(ARM, t1) * n
    hit = [{"name": "x", "foot": foot, "radius": 0.03, "h_up": cal.height_of(ARM, t1) + 0.05}]   # 下放位正下方的物体：两指经过它
    q_before = np.asarray(a.get_joints(), float).copy()
    with pytest.raises(PathError):
        line_path(svc, ARM, pose1, obstacles=hit)
    svc.path_obstacles = hit
    with pytest.raises(PathError):
        move_line(svc, ARM, pose1, 0.2)
    svc.path_obstacles = []
    assert np.allclose(a.get_joints(), q_before)            # 被拒绝时没有运动
    r = move_line(svc, ARM, pose1, 0.2)
    assert r["points"] == len(path) or abs(r["points"] - len(path)) <= 2
    assert float(np.linalg.norm(cal.tcp_of(ARM, a.get_pose()) - t1)) < 0.002


def test_cavity_of_an_organizer_without_model(svc, monkeypatch):  # noqa: F811
    """没有模型的收纳盒中的一个长槽（plan 中 part_of）：按测得的开口对齐（7 cm 长的物体只能沿槽的长边放入），一次直线下放到指尖略高于
    沿口，松开后一次直线退回；收纳盒整体只在搬运时避让，下放时只避让槽开口以外的部分。"""
    cal = svc.calib
    n = cal.table_n[ARM]
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {},
                                            cavity={"at": (-0.44, 0.20), "body": (0.26, 0.20, 0.10), "off": (0.0, -0.05),
                                                    "slot": (0.20, 0.06, 0.10)})
    plan = {"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "slot"}]}
    tracks, line0 = [], pp.move_line

    def move_line(svc_, arm, pose, speed, holding=False, below=0.0, width=None, **kw):
        p0 = cal.tcp_of(arm, np.asarray(svc_.arm(arm).get_pose(), float))
        r_ = line0(svc_, arm, pose, speed, holding, below, width, **kw)
        tracks.append((holding, p0, cal.tcp_of(arm, np.asarray(svc_.arm(arm).get_pose(), float))))
        return r_

    monkeypatch.setattr(pp, "move_line", move_line)
    dry = svc.cmd_do(plan)
    assert dry["accepted"] and dry["obstacles"] == ["organizer"] and dry["containers"]["slot"]["part_of"] == "organizer", dry
    op = dry["containers"]["slot"]["opening"]                               # home 位姿三路图像测得的开口（不运动）
    print("开口测量", op)
    assert op["ok"] and abs(op["rim_cm"] - 10.0) <= 0.5 and op["pair"] == ["left", "right", "head"], op
    for a_ in ("left", "right"):
        L_, W_ = op[a_]["size_cm"]
        assert abs(L_ - 20.0) <= 1.0 and abs(W_ - 6.0) <= 0.6 and op[a_]["source"] == "wrist", (a_, op[a_])
    res = svc.cmd_do(plan, execute=True)
    assert res["error"] is None and res["completed"] == ["a"], (res["failed"], res["error"])
    r = next(x for x in res["results"] if x.get("released"))
    assert r["lowered"] and r["dest"] == "slot" and r["slot_id"] == 0
    pose = world.release_pose["a"]
    tcp, R = cal.tcp_of(ARM, pose), gg.pose_to_T(pose)[:3, :3]
    sf = world.items["slot"]["foot"]
    assert horiz(cal, tcp - sf) < 0.015, horiz(cal, tcp - sf)
    h = cal.height_of(ARM, tcp)
    assert 0.105 < h < 0.14, h                                              # 指尖略高于槽的沿口（10 cm）
    e1, _, _ = basis(cal)
    c = R[:, 2] - (R[:, 2] @ n) * n
    c /= np.linalg.norm(c)
    assert abs(c @ e1) < 0.2, c                                             # 开合方向垂直于槽的长边：物体长边沿槽放入
    assert [h_ for h_, _, _ in tracks] == [True, False]                     # 一次下放（夹持）、一次退回
    assert all(horiz(cal, p1 - p0) < 0.003 and abs(cal.height_of(ARM, p1) - cal.height_of(ARM, p0)) > 0.03 for _, p0, p1 in tracks)
    assert res["verify"]["a"]["state"] == "inside", res["verify"]
    world.assert_clean()


def test_long_object_is_stood_up_into_a_round_cavity(svc, monkeypatch):  # noqa: F811
    """细长物体（16 × 3.5 × 2 cm）平放放不进 Ø8.5 cm 的圆格：从上方夹住，抬起后绕开合方向转约 90°（夹爪接近水平、物体长边接近竖直），
    在格的正上方一次直线下放到物体下端低于沿口 INSERT_DEPTH 后松开。立起后物体长边偏离竖直不超过由余量决定的角度
    （悬挂长度 × sin(偏离角) ≤ 每侧余量 − TILT_SAFE），物体下端对准格的中心（TCP 相应平移）。"""
    cal = svc.calib
    n = cal.table_n[ARM]
    world, objects, containers = make_world(svc, monkeypatch, {"r": (-0.42, -0.05)}, {},
                                            cavity={"at": (-0.44, 0.20), "body": (0.26, 0.20, 0.10), "off": (0.0, -0.05),
                                                    "slot": (0.085, 0.085, 0.10)}, sizes={"r": (0.16, 0.035, 0.02)})
    res = svc.cmd_do({"objects": objects + containers, "tasks": [{"pick": "r", "place_in": "slot"}]}, execute=True)
    assert res["error"] is None and res["completed"] == ["r"], (res["failed"], res["error"])
    r = next(x for x in res["results"] if x.get("released"))
    assert r["upright"] and r["lowered"] and r["dest"] == "slot"
    pose = world.release_pose["r"]
    tcp, R = cal.tcp_of(ARM, pose), gg.pose_to_T(pose)[:3, :3]
    margin = 0.5 * (0.085 - float(np.hypot(0.035, 0.02)))                   # 立起后占地 3.5 × 2 cm 在 Ø8.5 cm 圆格中的每侧余量
    Rg = gg.pose_to_T(world.grasp_pose["r"])[:3, :3]
    v = R @ Rg.T @ np.asarray(world.items["r"]["axis"], float)               # 物体长边（随夹爪转动）在松开时的方向
    v = v if v @ n < 0 else -v                                               # 朝下的一端
    dev = float(np.degrees(np.arccos(-v @ n)))
    assert dev <= np.degrees(np.arcsin((margin - pp.TILT_SAFE) / r["below"])) + 1.0, dev     # 物体长边接近竖直（估计误差留 1°）
    assert abs(R[:, 2] @ n) < 0.1, R                                          # 开合方向接近水平
    bottom = tcp + r["below"] * v
    assert horiz(cal, bottom - world.items["slot"]["foot"]) < margin, horiz(cal, bottom - world.items["slot"]["foot"])   # 物体下端在余量内对准格的中心
    h = cal.height_of(ARM, tcp)
    assert 0.10 + 0.04 < h < 0.10 + 0.08, h                                  # 物体下端（TCP 下方约 9 cm）低于沿口约 3 cm
    print("立起放入：长边偏离竖直", round(dev, 1), "°，TCP 相对格中心", round(horiz(cal, tcp - world.items["slot"]["foot"]) * 1e3, 1), "mm")
    world.assert_clean()


CUPS = {"at": (-0.44, 0.20), "body": (0.26, 0.20, 0.10),
        "slots": {"cup_a": {"off": (-0.06, -0.04), "slot": (0.085, 0.085, 0.10)}, "cup_b": {"off": (0.06, -0.04), "slot": (0.085, 0.085, 0.10)}}}


def test_cavity_state_tells_whether_the_placed_object_rises_above_the_rim(svc, monkeypatch):  # noqa: F811
    """opening.cavity_state：放入前后两次拍摄的对比。立在格里、高出沿口 6 cm 的物体：判为多了东西，物体表面的最高处在沿口以上
    约 6 cm；顶端低于沿口 2 cm 的物体：物体表面的最高处在沿口以下；没有变化：未占用、没有物体表面。不运动。"""
    cal = svc.calib
    world, _, containers = make_world(svc, monkeypatch, {"r": (-0.42, -0.05)}, {}, cavity=CUPS, sizes={"r": (0.16, 0.035, 0.02)})
    cup = world.items["cup_a"]
    sid0 = svc.cmd_snap()["snap_id"]
    m = opening.measure(svc, sid0, world.head(cup["pts"]), (0.09, 0.11), text="cup_a")
    assert m["ok"] and abs(m["height"] - 0.10) <= 0.006, opening.summary(m)
    same = opening.cavity_state(svc, sid0, svc.cmd_snap()["snap_id"], m["est"], z_max=0.12)
    assert same["occupied"] is False and same["surface"] is None and same["area"] == 0.0, same
    out = {}
    world.inside["r"] = "cup_a"
    for name, tall in (("above", 0.16), ("below", 0.08)):
        world.items["r"]["pts"] = box(cal, cup["foot"], 0.035, 0.02, tall, 0.0)[0]          # 立在格的中心，底面在桌面的高度
        st = opening.cavity_state(svc, sid0, svc.cmd_snap()["snap_id"], m["est"], z_max=0.12)
        out[name] = st["surface"]
        print("格的状态", name, {k: st[k] for k in ("occupied", "surface", "views")}, "面积 cm²", round(st["area"] * 1e4, 1))
        assert st["occupied"] is True and st["surface"] is not None, st
    assert 0.045 <= out["above"]["top"] <= 0.075, out["above"]                 # 实际高出沿口 6 cm（沿口测得 10.0 ± 0.6 cm）
    assert -0.035 <= out["below"]["top"] <= -opening.BELOW_MARGIN and out["below"]["score"] >= opening.TRI_MIN, out["below"]   # 实际低于沿口 2 cm
    world.assert_clean()


def test_opening_falls_back_to_two_views_when_one_wrist_mask_is_wrong(svc, monkeypatch):  # noqa: F811
    """opening.measure 的两视角回退：右腕中格的掩码向外膨胀到面积约 4.5 倍（模拟 2026-11-19 s003 左腕选中整个塔体：与预测区域的重合度
    0.2~0.3，仍被采用），三视角两两平均不足 IOU_MIN；剔除右腕后由头部 + 左腕测得的沿口与开口仍在误差内，右臂的尺寸改取左腕图像。三视角正常时不回退，
    结果与回退无关（mode 为 three_view，fallback 为 None）。不运动。"""
    world, _, _ = make_world(svc, monkeypatch, {}, {}, cavity=CUPS)
    cup = world.items["cup_a"]
    sid = svc.cmd_snap()["snap_id"]
    hm = world.head(cup["pts"])
    good = opening.measure(svc, sid, hm, (0.09, 0.11), text="cup_a")
    print("三视角", opening.summary(good))
    assert good["ok"] and good["mode"] == "three_view" and good["fallback"] is None and good["pair"] == ["left", "right", "head"], opening.summary(good)
    mr = world.masks(sid, "right_wrist")["cup_a"]
    for k_ in range(5, 400, 5):                             # 膨胀到与原掩码的重合度约 0.22（采用下限 PRED_IOU_MIN 0.2 之上，三视角平均 < 0.5）
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_ + 1, 2 * k_ + 1))
        if float((mr & (cv2.dilate(mr.astype(np.uint8), ker) > 0)).sum()) / float((cv2.dilate(mr.astype(np.uint8), ker) > 0).sum()) <= 0.22:
            break
    seg0 = svc.segment

    def segment(sid_, cam, text=None, point=None):
        out = seg0(sid_, cam, text, point)
        return out if cam != "right_wrist" else [dict(it, mask=cv2.dilate(it["mask"].astype(np.uint8), ker) > 0) for it in out]

    monkeypatch.setattr(svc, "segment", segment)
    bad = opening.measure(svc, sid, hm, (0.09, 0.11), text="cup_a")
    sm = opening.summary(bad)
    print("右腕选错", sm)
    assert 0.2 <= sm["views"]["right_wrist"]["pred_iou"] < opening.PRED_TRUST and sm["views"]["right_wrist"]["used"], sm["views"]
    assert bad["ok"] and bad["mode"] == "two_view" and bad["pair"] == ["left", "head"], sm
    assert bad["fallback"]["dropped"] == "right_wrist" and sm["views"]["right_wrist"]["dropped"], sm["fallback"]
    assert abs(bad["height"] - 0.10) <= 0.006 and abs(bad["height"] - good["height"]) <= 0.004, (bad["height"], good["height"])
    for a_ in ("left", "right"):                            # 开口 Ø8.5 cm；右臂改取左腕图像
        e_, g_ = bad["est"][a_], good["est"][a_]
        assert abs(e_["length"] - 0.085) <= 0.006 and abs(e_["width"] - 0.085) <= 0.006, (a_, e_)
        assert horiz(svc.calib, np.asarray(e_["centre"], float) - np.asarray(g_["centre"], float)) < 0.004
    assert bad["est"]["right"]["source"] == "left_wrist" and bad["est"]["left"]["source"] == "wrist"


def test_failed_opening_is_remeasured_on_a_new_snapshot(svc, monkeypatch):  # noqa: F811
    """登记时开口没有测到的格：两臂仍在 home，run 重新拍摄一次、只对该格重测（头部掩码按新图像重新分割）；重测成功时采用，返回值
    remeasure 给出快照、各格结果与耗时，opening.remeasured 给出第一次的原因。两次都失败时退回原有做法并在警告中写明重测也失败。"""
    world, objects, containers = make_world(svc, monkeypatch, {"b": (-0.50, -0.18)}, {}, cavity=CUPS, sizes={"b": (0.05, 0.03, 0.04)})
    plan = {"objects": objects + containers, "tasks": [{"pick": "b", "place_in": "cup_a"}]}
    measure0, calls = opening.measure, []

    def measure(svc_, sid, head_mask, h_range, text=None, **k):
        calls.append((text, sid))
        if text == "cup_a" and (fail_all or sum(1 for t, _ in calls if t == "cup_a") == 1):
            return {"ok": False, "height": None, "score": 0.3, "pair": ["left", "right", "head"], "mode": "three_view", "fallback": None,
                    "views": {}, "est": {}, "warning": "测试：没有测到"}
        return measure0(svc_, sid, head_mask, h_range, text=text, **k)

    monkeypatch.setattr(opening, "measure", measure)
    fail_all = False
    dry = svc.cmd_do(plan)
    rm, op = dry.get("remeasure"), dry["containers"]["cup_a"]["opening"]
    print("重测", rm, op.get("remeasured"))
    assert dry["accepted"] and rm["cavities"] == {"cup_a": True} and rm["snap_id"] != dry["snap_id"] and rm["seconds"] >= 0, rm
    assert op["ok"] and op["remeasured"]["first_warning"] == "测试：没有测到" and op["remeasured"]["snap_id"] == rm["snap_id"], op
    assert [t for t, _ in calls].count("cup_b") == 1                        # 只重测失败的格
    assert not any("cup_a：开口没有测到" in w for w in dry["warnings"]), dry["warnings"]
    calls.clear()
    fail_all = True
    dry2 = svc.cmd_do(plan)
    assert dry2["remeasure"]["cavities"] == {"cup_a": False} and not dry2["containers"]["cup_a"]["opening"]["ok"], dry2["remeasure"]
    assert any("cup_a：开口没有测到" in w and "重新拍摄" in w and "重测仍失败" in w for w in dry2["warnings"]), dry2["warnings"]


def test_failed_remeasure_during_the_task_keeps_the_previous_opening(svc, monkeypatch):  # noqa: F811
    """任务中途重新拍摄（refresh，这里是 a 放进 cup_a 之后）时 cup_b 重测没有测到开口：保留登记时测到的开口，之后放进 cup_b 的 b 照常
    放入；事件 opening_remeasure_failed 记录本次失败的原因与保留的测量。此前重测结果一律替换上一次的测量，cup_b 被记为没有测到开口，
    b 被跳过（“cup_b 的开口没有测到；未抓取”）。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {}, cavity=CUPS,
                                            sizes={"a": (0.05, 0.03, 0.04), "b": (0.05, 0.03, 0.04)})
    true_estimate(world, monkeypatch)
    measure0, calls = opening.measure, []

    def measure(svc_, sid, head_mask, h_range, text=None, **k):
        calls.append((text, sid))
        if text == "cup_b" and sum(1 for t, _ in calls if t == "cup_b") >= 2:     # 登记时测到，任务中途重新拍摄后没有测到
            return {"ok": False, "height": None, "score": 0.3, "pair": ["left", "right", "head"], "mode": "three_view", "fallback": None,
                    "views": {}, "est": {}, "warning": "测试：重测没有测到"}
        return measure0(svc_, sid, head_mask, h_range, text=text, **k)

    monkeypatch.setattr(opening, "measure", measure)
    tasks = [{"pick": "a", "place_in": "cup_a"}, {"pick": "b", "place_in": "cup_b"}]
    res = pp.run(svc, objects + containers, tasks, before=[["a", "b"]], execute=True)
    cb = [s for t, s in calls if t == "cup_b"]
    print("cup_b 的测量（快照）", cb, "失败", res["failed"])
    assert len(cb) >= 2 and cb[0] == res["snap_id"] and cb[1] != cb[0], cb                 # 登记一次，放入 cup_a 之后重新拍摄再测一次
    assert res["error"] is None and res["completed"] == ["a", "b"], (res["completed"], res["failed"], res["error"])
    by = {r["name"]: r for r in res["results"] if r.get("released")}
    assert by["b"]["dest"] == "cup_b" and by["b"]["lowered"], by["b"]
    run_ = svc.rec.run
    ev = [e for e in run_["events"] + [e for o_ in run_["objects"].values() for e in o_["events"]] if e["kind"] == "opening_remeasure_failed"]
    assert len(ev) >= 1 and ev[0]["name"] == "cup_b" and ev[0]["error"] == "测试：重测没有测到" and ev[0]["snap_id"] == cb[1], ev
    assert ev[0]["kept"]["ok"] and ev[0]["kept"]["snap_id"] == cb[0] and abs(ev[0]["kept"]["rim_cm"] - 10.0) <= 0.6, ev[0]["kept"]
    assert "放入格之后" in ev[0]["reason"], ev[0]
    world.assert_clean()


def test_protrusion_judged_from_the_column_above_the_rim(svc, monkeypatch):  # noqa: F811
    """opening.protrude（cavity_state 的结果 + 物体尺寸的先验）。不运动。
      落到沿口以下 6 cm（看不到，WALL_SEEN = 4 cm）的物体：格里看不到变化，沿口以上的柱体也没有变化 → 没有伸出（图像）；
      同一状态下物体与背景可区分的比例不足、疑似透明、竖直尺寸高于沿口：不下结论（unknown）；
      竖直尺寸的下限高于沿口：伸出（先验）；高出沿口 6 cm 的物体：柱体中有两个视角一致的物体本身变化，物体表面在沿口以上 → 伸出（图像）。"""
    cal = svc.calib
    world, _, _ = make_world(svc, monkeypatch, {"r": (-0.42, -0.05)}, {}, cavity=CUPS, sizes={"r": (0.035, 0.035, 0.04)})
    cup = world.items["cup_a"]
    sid0 = svc.cmd_snap()["snap_id"]
    m = opening.measure(svc, sid0, world.head(cup["pts"]), (0.09, 0.11), text="cup_a")
    rim = float(m["height"]) + opening.RIM_MARGIN
    om = world.head(world.items["r"]["pts"])                 # 物体在桌面上时的头部掩码
    world.inside["r"] = "cup_a"
    world.items["r"]["pts"] = box(cal, cup["foot"], 0.035, 0.035, 0.04, 0.0)[0]       # 立在格底，顶端在沿口以下 6 cm
    st = opening.cavity_state(svc, sid0, svc.cmd_snap()["snap_id"], m["est"], z_max=0.12, obj_mask=om)
    col = st["column"]
    print("沿口以下 6 cm", {k: st[k] for k in ("occupied", "surface")}, col)
    assert st["surface"] is None and col["support"] == 0 and col["seen2"] >= opening.COL_SEEN_MIN, st
    pr = opening.protrude(st, rim, 0.04, 0.045)
    assert pr["protrude"] == "no" and pr["basis"] == "image", pr
    assert opening.protrude(st, rim, 0.04, 0.045, see_through=True)["protrude"] == "unknown"
    assert opening.protrude(st, rim, 0.04, rim + 0.02)["protrude"] == "unknown"           # 可能伸出：不判为没有伸出
    pr_ = opening.protrude(st, rim, rim + 0.02, rim + 0.03)
    assert pr_["protrude"] == "yes" and pr_["basis"] == "prior" and abs(pr_["top_min"] - rim - 0.02) < 1e-9, pr_
    world.contrast = 0.2
    st2 = opening.cavity_state(svc, sid0, svc.cmd_snap()["snap_id"], m["est"], z_max=0.12, obj_mask=om)
    assert opening.protrude(st2, rim, 0.04, 0.045)["protrude"] == "unknown"               # 与背景同色：没看到变化不足为据
    world.contrast = 1.0
    world.items["r"]["pts"] = box(cal, cup["foot"], 0.035, 0.035, 0.16, 0.0)[0]        # 高出沿口 6 cm
    st3 = opening.cavity_state(svc, sid0, svc.cmd_snap()["snap_id"], m["est"], z_max=0.12, obj_mask=om)
    print("高出沿口 6 cm", st3["surface"], st3["column"])
    assert st3["column"]["support"] > 0 and st3["column"]["support_cm"][0] == round(opening.COL_LAYERS[0] * 100, 1), st3["column"]
    pr3 = opening.protrude(st3, rim, 0.04, 0.045)                                          # 先验不足以下结论时按图像
    assert pr3["protrude"] == "yes" and pr3["basis"] == "image", pr3
    world.assert_clean()


def _neighbouring_cups(svc, monkeypatch, r_len: float, upright: bool = True):  # noqa: F811
    """相邻两个圆格的场景：r（长 r_len，upright 时立起）→ cup_a，b → cup_b，c → cup_a（已有物体）。返回 (world, 结果, 各次 take 的障碍物)。"""
    world, objects, containers = make_world(svc, monkeypatch, {"r": (-0.42, -0.05), "b": (-0.50, -0.18), "c": (-0.33, -0.16)}, {}, cavity=CUPS,
                                            sizes={"r": (r_len, 0.035, 0.02), "b": (0.05, 0.03, 0.04), "c": (0.05, 0.03, 0.04)})
    true_estimate(world, monkeypatch)
    seen, take0 = [], pp.take

    def take(*a, **k):
        seen.append([dict(o) for o in (svc.path_obstacles or [])])
        return take0(*a, **k)

    monkeypatch.setattr(pp, "take", take)
    tasks = [{"pick": "r", "place_in": "cup_a"}, {"pick": "b", "place_in": "cup_b"}, {"pick": "c", "place_in": "cup_a"}]
    res = pp.run(svc, objects + containers, tasks, before=[["r", "b"], ["b", "c"]], execute=True)
    assert res["error"] is None and res["completed"] == ["r", "b"], (res["completed"], res["failed"], res["error"])
    assert [(f["name"], f["kind"]) for f in res["failed"]] == [("c", "plan")] and "一个格只放一件" in res["failed"][0]["error"], res["failed"]
    by = {r["name"]: r for r in res["results"] if r.get("released")}
    assert bool(by["r"]["upright"]) == upright and by["r"]["dest"] == "cup_a" and by["b"]["dest"] == "cup_b"
    assert len(seen) == 2                                                        # c 没有进入 take：格里已有物体
    for obs in seen:                                                             # 格不单独登记：只有收纳盒、这一件的目标格与其余物体
        assert not [o["name"] for o in obs if o["name"] in ("cup_a", "cup_b")][1:], [o["name"] for o in obs]
    assert not [o for o in seen[0] if "在 cup" in o["name"]]
    assert res["verify"]["r"]["state"] == "inside" and res["verify"]["b"]["state"] == "inside", res["verify"]
    return world, by, seen


def test_object_standing_above_the_rim_is_registered_before_the_next_placement(svc, monkeypatch):  # noqa: F811
    """没有模型的收纳盒中相邻的两个圆格：格不单独登记为障碍物（已包含在收纳盒的占地里）；立起放进第一个格、高出沿口 6 cm 的物体，
    在放下一件之前归位检查，按该格的开口登记为障碍物（高度按松开时的位置计）；放过东西的格不再放第二件。"""
    world, by, seen = _neighbouring_cups(svc, monkeypatch, 0.16)
    ck = by["r"]["cavity_check"]
    print("放入格之后的检查", ck)
    assert ck["cavity"] == "cup_a" and ck["occupied"] and not ck["below_rim"] and 4.5 <= ck["surface"]["top_cm"] <= 7.5, ck
    assert ck["protrude"] == "yes" and ck["protrude_basis"] == "prior" and ck["top_min_cm"] >= 15.5, ck     # 长边 16 cm > 沿口 10 cm
    held = [o for o in seen[1] if o["name"] == "r（在 cup_a 内）"]
    assert len(held) == 1 and "axis" not in held[0] and abs(held[0]["radius"] - 0.0425) < 0.004, seen[1]
    assert horiz(svc.calib, np.asarray(held[0]["foot"], float) - world.items["cup_a"]["foot"]) < 0.01
    assert held[0]["h_up"] >= 0.16 and abs(held[0]["h_up"] - 0.01 - ck["top_release_cm"] / 100) <= 5e-4 + 1e-9, held[0]["h_up"]   # top_release_cm 取到 1 mm
    # 立起物体的竖直尺寸按长边（16 cm）计，不按 2 × 悬挂长度：顶端不超过“沿口（10 cm，测量误差 ±0.6 cm）+ 长边”。2026-11-19 笔夹靠上的
    # 一端立起放进笔筒，按 2 × 悬挂长度登记为 32.3 cm，实际不高出沿口，挡住了相邻圆筒的水瓶
    assert ck["top_release_cm"] <= 10.0 + 0.6 + 16.0 + 0.1, ck["top_release_cm"]
    world.assert_clean()


def test_object_fallen_below_the_rim_does_not_block_the_neighbouring_cavity(svc, monkeypatch):  # noqa: F811
    """立起放进第一个格、落到沿口以下 2 cm 的物体：放入前后的图像中物体表面在沿口以下，不再登记为障碍物（只按松开时的位置计会被
    当作高出沿口的障碍物，挡住相邻格的放入）。"""
    world, by, seen = _neighbouring_cups(svc, monkeypatch, 0.08)
    ck = by["r"]["cavity_check"]
    print("放入格之后的检查", ck)
    assert ck["occupied"] and ck["below_rim"] and ck["top_cm"] is None and ck["surface"]["top_cm"] <= -0.5, ck
    assert ck["protrude"] == "no" and ck["protrude_basis"] == "image" and "物体表面" in ck["protrude_why"], ck
    assert ck["top_release_cm"] > 10.5                                           # 按松开时的位置计：高出沿口
    assert not [o for o in seen[1] if "在 cup" in o["name"]], [o["name"] for o in seen[1]]
    world.assert_clean()


def test_object_hidden_below_the_rim_is_not_registered(svc, monkeypatch):  # noqa: F811
    """平放进第一个格、落到格底的矮物体（5 × 3.5 × 2 cm，顶端在沿口以下 8 cm，透过开口看不到）：看不到物体表面，此前保留按松开时的
    位置计的上界并登记为障碍物（2026-11-19 木块放进后圆筒、笔掉进笔筒，挡住了相邻圆筒的水瓶）。沿口以上的柱体在各视角中都没有
    物体本身的变化、物体的竖直尺寸不超过沿口 → 判为没有伸出（图像），下一件放进相邻格时不再登记它。"""
    world, by, seen = _neighbouring_cups(svc, monkeypatch, 0.05, upright=False)
    ck = by["r"]["cavity_check"]
    print("放入格之后的检查", ck)
    assert ck["surface"] is None and ck["protrude"] == "no" and ck["protrude_basis"] == "image" and ck["below_rim"], ck
    assert ck["column"]["support"] == 0 and ck["top_cm"] is None and ck["top_release_cm"] > 10.0 and not ck["see_through"], ck
    assert not [o for o in seen[1] if "在 cup" in o["name"]], [o["name"] for o in seen[1]]
    world.assert_clean()


def test_object_already_inside_a_cavity_is_registered_at_its_opening(svc, monkeypatch):  # noqa: F811
    """plan 中 inside 给出的物体（以前放进格里的）：不搬运，按所在格测得的开口登记为障碍物，高度为沿口 + 高出沿口的上限；
    该格不必是本次的目标格。所在的格没有测到开口时，改按头部图像的粗定位登记并给出警告。"""
    cal = svc.calib
    e1, _, n = basis(cal)
    world, objects, containers = make_world(svc, monkeypatch, {"b": (-0.50, -0.18)}, {}, cavity=CUPS, sizes={"b": (0.05, 0.03, 0.04)})
    true_estimate(world, monkeypatch)
    cup = world.items["cup_a"]
    world.items["x"] = {"pts": box(cal, cup["foot"], 0.02, 0.02, 0.15, 0.0)[0], "text": "obj x", "foot": cup["foot"], "fixed": True}
    world.visible["x"] = True
    for c_ in containers:                                   # 格的 point 取在开口内偏离中心处：不落在立着的物体上
        if c_["name"] == "cup_a":
            c_["point"] = [float(v) for v in np.rint(cal.project_head(ARM, [cup["foot"] + 0.10 * n - 0.03 * e1])[0])]
    x = {"name": "x", "text": "obj x", "inside": "cup_a", "height_cm": [4, 6],
         "point": [float(v) for v in np.rint(cal.project_head(ARM, [cup["foot"] + 0.14 * n])[0])]}
    plan = {"objects": objects + containers + [x], "tasks": [{"pick": "b", "place_in": "cup_b"}]}
    dry = svc.cmd_do(plan)
    assert dry["accepted"] and dry["inside"] == {"x": {"cavity": "cup_a", "registered": "opening", "top_cm": dry["inside"]["x"]["top_cm"]}}, dry
    assert 15.5 <= dry["inside"]["x"]["top_cm"] <= 17.5 and sorted(dry["obstacles"]) == ["organizer", "x"], (dry["inside"], dry["obstacles"])
    assert dry["containers"]["cup_a"]["holds"] == ["x"] and dry["containers"]["cup_a"]["opening"]["ok"]
    measure0 = opening.measure

    def measure(svc_, sid, head_mask, h_range, text=None, **k):
        if text == "cup_a":
            return {"ok": False, "height": None, "score": 0.0, "pair": [], "views": {}, "est": {}, "warning": "测试：没有测到"}
        return measure0(svc_, sid, head_mask, h_range, text=text, **k)

    monkeypatch.setattr(opening, "measure", measure)
    bad = svc.cmd_do(plan)
    assert bad["accepted"] and bad["inside"]["x"]["registered"] == "head" and sorted(bad["obstacles"]) == ["organizer", "x"], bad
    assert any("改按头部图像的粗定位登记" in w for w in bad["warnings"]), bad["warnings"]
    monkeypatch.setattr(opening, "measure", measure0)
    seen, take0 = [], pp.take

    def take(*a, **k):
        seen.append([dict(o) for o in (svc.path_obstacles or [])])
        return take0(*a, **k)

    monkeypatch.setattr(pp, "take", take)
    res = svc.cmd_do(plan, execute=True)
    assert res["error"] is None and res["completed"] == ["b"], (res["failed"], res["error"])
    held = [o for o in seen[0] if o["name"] == "x（在 cup_a 内）"]
    assert len(held) == 1 and abs(held[0]["radius"] - 0.0425) < 0.004 and 0.165 <= held[0]["h_up"] <= 0.185, seen[0]
    assert horiz(cal, np.asarray(held[0]["foot"], float) - cup["foot"]) < 0.01
    assert not [o for o in seen[0] if o["name"] in ("cup_a", "x")], [o["name"] for o in seen[0]]
    assert world.visible["x"] and "x" not in world.release_tcp
    world.assert_clean()


def test_objects_already_in_a_plain_basket_raise_its_height_and_do_not_limit_placements(svc, monkeypatch):  # noqa: F811
    """plan 中 inside 写普通容器（篓子）的物体：不单独登记、不占格，篓子照常再放入两件；高出沿口的上限并入篓子的高度
    （放置目标的沿口与篓子作为障碍物的高度上界都抬高）。2026-12-05 15:43 L0：篓子里已有三件物体时 plan 无法表达而生成失败。"""
    cal = svc.calib
    _, _, n = basis(cal)
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {"basket": ((-0.39, 0.17), BASKET)})
    pt_in = [float(v) for v in np.rint(cal.project_head(ARM, [world.items["basket"]["foot"] + 0.10 * n])[0])]
    ins = [{"name": "old1", "text": "obj old1", "point": pt_in, "height_cm": [0, 3], "inside": "basket"},
           {"name": "old2", "text": "obj old2", "point": pt_in, "height_cm": [0, 0], "inside": "basket"}]
    plan = {"objects": objects + containers + ins, "tasks": [{"pick": "a", "place_in": "basket"}, {"pick": "b", "place_in": "basket"}]}
    dry = svc.cmd_do(plan)
    assert dry["accepted"], dry
    assert dry["inside"]["old1"]["registered"] == "container" and dry["inside"]["old2"]["registered"] == "none", dry["inside"]
    assert not {"old1", "old2"} & set(dry["obstacles"]), dry["obstacles"]
    seen, take0 = [], pp.take

    def take(*a, **k):
        seen.append((dst.slot_of(a[3], 0)["rim_h"], [dict(o) for o in (svc.path_extra or [])]))
        return take0(*a, **k)

    monkeypatch.setattr(pp, "take", take)
    res = svc.cmd_do(plan, execute=True)
    assert res["error"] is None and sorted(res["completed"]) == ["a", "b"], (res["failed"], res["error"])
    est = next(r["estimate"] for r in res["results"] if r.get("name") == "basket" and "estimate" in r)
    for rim_h, extra in seen:                               # 沿口高度上界 = 观察估计 + 高出沿口的上限 3 cm
        assert abs(rim_h - (est["height_upper"] + 0.03)) < 1e-6, (rim_h, est)
        assert [o["name"] for o in extra] == ["basket"] and abs(extra[0]["h_up"] - rim_h) < 1e-6, extra
    world.assert_clean()


def test_object_unseen_at_the_end_is_checked_on_the_wrist_image_taken_after_release(svc, monkeypatch):  # noqa: F811
    """放进普通容器（篓子）的物体：松开后后台拍摄该臂的腕部图像；结束时头部图像“没有看到”（被后放入的物体压住）时按它判断，
    在容器内看到即记为 inside。2026-12-05 15:41 L0：遥控器竖着落进篓子后被水瓶压住，结束时记为 unseen。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {"basket": ((-0.39, 0.17), BASKET)})
    world.bounce = {"b": foot_point(svc.calib, (-0.30, -0.20))}      # b 放入后弹到桌面上：腕部图像中不在容器内，保持 unseen
    ps0 = pp.placed_states
    monkeypatch.setattr(pp, "placed_states", lambda *a, **k: {k_: ("unseen", "测试：头部图像中没有看到") for k_ in ps0(*a, **k)})
    plan = {"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "basket"}, {"pick": "b", "place_in": "basket"}]}
    res = svc.cmd_do(plan, execute=True)
    assert res["error"] is None and sorted(res["completed"]) == ["a", "b"], (res["failed"], res["error"])
    wv = res["verify_wrist"]
    assert set(wv) == {"a", "b"} and all(v.get("snap") for v in wv.values()), wv
    print("腕部复核:", wv)
    assert res["verify"]["a"]["state"] == "inside" and "腕部图像" in res["verify"]["a"]["why"], (res["verify"], wv)
    assert res["verify"]["b"]["state"] == "unseen" and wv["b"]["inside"] is False, (res["verify"], wv)
    world.assert_clean()


def test_object_level_with_the_rim_is_not_registered_even_without_an_opening(svc, monkeypatch):  # noqa: F811
    """plan 中 inside 的物体写 height_cm [0, 0]（不高出沿口）：无论所在格是否测到开口都不登记为障碍物，只标记该格已占用（holds）。
    此前该格没有测到开口时退回头部粗定位、按沿口的高度范围登记（2026-11-19 任务 181144：笔筒没有测到开口，笔被登记为约 11~19 cm 高，
    挡住了相邻圆筒的水瓶）。上限 > 0 且该格没有测到开口时仍退回头部粗定位并给出警告。不运动。"""
    cal = svc.calib
    e1, _, n = basis(cal)
    world, objects, containers = make_world(svc, monkeypatch, {"b": (-0.50, -0.18)}, {}, cavity=CUPS, sizes={"b": (0.05, 0.03, 0.04)})
    cup = world.items["cup_a"]
    world.items["x"] = {"pts": box(cal, cup["foot"], 0.02, 0.02, 0.08, 0.0)[0], "text": "obj x", "foot": cup["foot"], "fixed": True}
    world.visible["x"] = True                               # 立在 cup_a 里、顶端低于沿口 2 cm
    for c_ in containers:                                   # 格的 point 取在开口内偏离中心处：不落在物体上
        if c_["name"] == "cup_a":
            c_["point"] = [float(v) for v in np.rint(cal.project_head(ARM, [cup["foot"] + 0.10 * n - 0.03 * e1])[0])]
    x = {"name": "x", "text": "obj x", "inside": "cup_a", "height_cm": [0, 0],
         "point": [float(v) for v in np.rint(cal.project_head(ARM, [cup["foot"] + 0.08 * n])[0])]}
    plan = {"objects": objects + containers + [x], "tasks": [{"pick": "b", "place_in": "cup_b"}]}
    measure0 = opening.measure

    def measure(svc_, sid, head_mask, h_range, text=None, **k):
        if text == "cup_a" and fail:
            return {"ok": False, "height": None, "score": 0.0, "pair": [], "views": {}, "est": {}, "warning": "测试：没有测到"}
        return measure0(svc_, sid, head_mask, h_range, text=text, **k)

    monkeypatch.setattr(opening, "measure", measure)
    for fail in (True, False):
        dry = svc.cmd_do(plan)
        print("[0, 0]，cup_a", "没有测到开口" if fail else "测到开口", dry["inside"], dry["obstacles"])
        assert dry["accepted"] and dry["inside"] == {"x": {"cavity": "cup_a", "registered": "none", "top_cm": None}}, dry["inside"]
        assert dry["obstacles"] == ["organizer"] and dry["containers"]["cup_a"]["holds"] == ["x"], (dry["obstacles"], dry["containers"]["cup_a"])
        assert dry["containers"]["cup_a"]["opening"]["ok"] is (not fail)
        assert not any(w.startswith("x：") and "粗定位" in w for w in dry["warnings"]), dry["warnings"]
    x["height_cm"] = [0, 2]                                 # 可能高出沿口 2 cm、该格没有测到开口：退回头部粗定位并警告
    fail = True                                             # 循环结束时 fail 为 False（测到开口），须重新设为没有测到
    bad = svc.cmd_do(plan)
    assert bad["accepted"] and bad["inside"]["x"]["registered"] == "head" and sorted(bad["obstacles"]) == ["organizer", "x"], bad["inside"]
    assert any(w.startswith("x：") and "改按头部图像的粗定位登记" in w for w in bad["warnings"]), bad["warnings"]


def test_tall_object_stays_upright_over_the_round_slot_and_is_registered_for_the_next_plan(svc, monkeypatch):  # noqa: F811
    """高物体（Ø6.5 cm、高 20 cm 的圆柱，从顶部附近夹住，TCP 到底部约 15 cm）放进 tray7 的圆格（Ø87 mm，每侧余量 11 mm）：释放时
    物体抓取时的竖直轴偏离竖直不超过落定模型与沿口截面给出的允许角（瓶身侧面在沿口处不越过格壁：插入深度 × tanθ + 半径 × (1 / cosθ − 1)
    ≤ 余量 − TILT_SAFE，约 4.8°；此前按 asin((余量 − TILT_SAFE) / 悬挂长度) 约 3.4°），物体底部相对格中心的水平偏差在余量以内，落定模型的
    结果为回正落到内底、落定途中不碰手指。
    2026-11-18 实机：释放姿态在 0° / ±15° / ±30° 中按绝对倾角选择，瓶身偏离竖直 33°，瓶底偏离 8.3 cm，没有进孔。
    搬运它的途中预先规划下一件 b：预先规划的障碍物中已有“bottle（已放入 tray）”（此前要等放入之后才登记，沿用的接近路径起步即被拒绝）。"""
    cal = svc.calib
    n = cal.table_n[ARM]
    # 托盘放在圆格上方 30° / 45° 倾角都有可达姿态的位置（离线探查：(-0.44, 0.22) 处只有 45° 的 4 个姿态可达）
    world, objects, containers = make_world(svc, monkeypatch, {"bottle": (-0.42, -0.05), "b": (-0.50, -0.18)}, {}, tray=((-0.40, 0.15), 0.0),
                                            sizes={"bottle": (0.065, 0.065, 0.20), "b": (0.07, 0.03, 0.04)})
    true_estimate(world, monkeypatch)
    # 碰撞判定中水瓶的真实外形按 Ø6.5 cm 的圆柱（渲染仍为方盒）：方盒的对角线 9.2 cm 大于圆格 Ø8.7 cm，按方盒计时放不进圆格
    world.items["bottle"]["solid"] = cylinder(world.items["bottle"]["foot"], n, 0.065, 0.20, "bottle")
    for o in objects:
        if o["name"] == "bottle":
            o.update(grasp="top", round=True)               # 从顶部附近夹住（不取侧向抓取）
    # 选格尺寸取闭环实测与头部粗略占地中较大者（pickplace.fit_size，圆形物体直径取头部占地的短边）。合成世界把水瓶渲染成 6.5 × 6.5 × 20 cm
    # 的方盒，斜视的头部占地为 13.2 × 9.2 cm，任何格都放不进；实拍同尺寸的水瓶（2026-11-18 / 19）头部占地为 7.6 × 6.6 cm：按实拍值替换
    make0 = pp.make_target

    def make_target(*a, **k):
        t_ = make0(*a, **k)
        if k.get("text") == "obj bottle":
            t_["fp"] = dict(t_["fp"], length=0.076, width=0.066)
        return t_

    monkeypatch.setattr(pp, "make_target", make_target)
    pre_obs, plan_next0 = [], pp.plan_next

    def plan_next(svc_, arm, t, obstacles, mode, grip, starts):
        pre_obs.append([o["name"] for o in obstacles])
        return plan_next0(svc_, arm, t, obstacles, mode, grip, starts)

    monkeypatch.setattr(pp, "plan_next", plan_next)
    res = pp.run(svc, objects + containers, [{"pick": "bottle", "place_in": "tray"}, {"pick": "b", "place_in": "tray"}],
                 before=[["bottle", "b"]], execute=True)
    print("跳过：", [(x["name"], x["kind"], x["error"][:300]) for x in res.get("attempts_skipped", [])])
    print("水瓶的备选姿态：", [(e["kind"], {k: e.get(k) for k in ("tilt", "kept", "of", "tilts", "msg")})
                          for k_, o_ in svc.rec.run["objects"].items() if k_.startswith("bottle")
                          for e in o_["events"] if e["kind"].startswith("alt_") or e["kind"] == "release_pose"])
    if res["error"] is not None:
        print("出错的一件的事件：", [(e["kind"], str(e)[:160]) for k_, o_ in svc.rec.run["objects"].items() if k_.startswith(res["error"]["name"])
                                for e in o_["events"]][-12:],
              "最后几帧的阶段：", [[f.get("phase") for f in (svc.rec.frames.get(k_) or [])][-6:] for k_ in svc.rec.run["objects"]
                                 if k_.startswith(res["error"]["name"])])
    assert res["error"] is None and "bottle" in res["completed"], (res["failed"], res["error"])
    r = next(x for x in res["results"] if x.get("name") == "bottle" and x.get("released"))
    assert r["slot_id"] == 6 and r["lowered"], r
    s6 = next(x for x in world.tray["slots"] if x["id"] == 6)
    margin = 0.5 * (0.087 - 0.065)
    Rg, pose = gg.pose_to_T(world.grasp_pose["bottle"])[:3, :3], world.release_pose["bottle"]
    Rr = gg.pose_to_T(pose)[:3, :3]
    h_g = float(r["grasp_height"])
    v = Rr @ Rg.T @ (-n)                                    # 抓取时的竖直轴在松开时的方向
    dev = float(np.degrees(np.arccos(np.clip(-v @ n, -1.0, 1.0))))
    bottom = cal.tcp_of(ARM, pose) + h_g * v
    off = horiz(cal, bottom - s6["centre"])
    print(f"高物体：悬挂 {h_g * 100:.1f} cm，偏离竖直 {dev:.2f}°，底部相对格中心 {off * 1e3:.1f} mm，TCP 相对格中心 "
          f"{horiz(cal, cal.tcp_of(ARM, pose) - s6['centre']) * 1e3:.1f} mm，抓取时接近方向倾角 {np.degrees(np.arccos(-Rg[:, 0] @ n)):.1f}°")
    assert h_g > 0.12
    d_in, th = float(s6["rim_h"]) - float(r["bottom_h"]), np.radians(dev)                 # 插入深度（沿口到松开时的物体最低点）
    assert d_in > 0.05 and d_in * np.tan(th) + 0.0325 * (1.0 / np.cos(th) - 1.0) <= margin - pp.TILT_SAFE + 1e-3, (dev, d_in)
    assert off <= margin, (dev, off)
    assert r["settled"]["state"] == "upright" and not r["settled"]["fingers_hit"], r["settled"]
    assert abs(r["settled"]["top"] - (float(s6["floor_h"]) + 0.20)) < 0.03, r["settled"]
    assert pre_obs and any("bottle（已放入 tray）" in names for names in pre_obs), pre_obs
    print("预先规划的障碍物：", pre_obs)
    world.assert_clean()


def test_approach_rejected_before_moving_is_replanned_from_home(svc, monkeypatch):  # noqa: F811
    """闭环接近的第一段运动被路径检查拒绝（还没有下发运动）时按规划失败处理：approach.run 抛出 PathError，take 记为 kind "plan"，
    run 回 home 后重新规划并完成这一件（同一次尝试内，不记为跳过）。2026-11-18 眼镜盒：沿用的预先规划路径起步即被拒绝，当时抛出
    RuntimeError（“其他错误”），没有回 home，之后也没有再尝试。机械臂开始时停在篓子上方（相当于上一件的释放位）。"""
    import approach as ap
    from motion import PathError

    cal = svc.calib
    n = cal.table_n[ARM]
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {"basket": ((-0.39, 0.17), BASKET)})
    true_estimate(world, monkeypatch)
    a_ = svc.arm(ARM)
    q_home = np.asarray(a_.settings.home_joints, float)[:7]
    R0 = gg.pose_to_T(a_.get_pose())[:3, :3]
    above = cal.flange_for_R(ARM, world.items["basket"]["foot"] + 0.30 * n, R0)
    a_.move_j(np.append(np.asarray(svc.plan(ARM, above)["q_to"], float), float(np.asarray(a_.get_joints(), float)[7])), wait=True)
    first, move0 = [], ap.checked_move

    def checked_move(svc_, arm, pose, speed, wait, gripper=None, **k):
        if gripper is not None:                             # approach.run 的第一段运动（随运动下发夹爪指令）
            q = np.asarray(svc_.arm(arm).get_joints(), float)[:7]
            first.append(float(np.abs(q - q_home).max()))
            if len(first) == 1:                             # 起点不在 home：第一段运动被拒绝
                raise PathError(f"[{arm}] 关节插补路径上夹爪（两指间距 1.0 cm）经过 x（已放入 basket）（手指）（测试注入）；未下发")
        return move0(svc_, arm, pose, speed, wait, gripper=gripper, **k)

    monkeypatch.setattr(ap, "checked_move", checked_move)
    res = pp.clear(svc, objects, containers[0], execute=True)
    print("跳过：", [(x["name"], x["kind"], x["error"][:200]) for x in res.get("attempts_skipped", [])], "第一段运动起点距 home（rad）", first)
    assert res["error"] is None and res["completed"] == ["a"], (res["failed"], res["error"])
    assert len(first) == 2 and first[0] > pp.HOME_TOL and first[1] < pp.HOME_TOL, first      # 被拒绝时不在 home；回 home 后重新规划
    assert not res["attempts_skipped"], res["attempts_skipped"]                             # 同一次尝试内回 home 重试，不记为跳过
    ev = [e["kind"] for e in svc.rec.run["objects"]["a"]["events"]]
    assert "retry_from_home" in ev and "stop" in ev, ev
    world.assert_clean()


def test_touching_objects_are_grasped_off_centre(svc, monkeypatch):  # noqa: F811
    """两件紧贴的物体：遥控器（22 × 5 × 2 cm）一侧紧贴眼镜盒（10 × 5 × 3 cm，偏向遥控器的一端）。遥控器的中心抓取各姿态的两指都进入
    眼镜盒：沿长边改用偏离中心的抓取点（中心优先、偏移由小到大），取在没有挨着眼镜盒的一段；遥控器搬走后眼镜盒照常抓取。
    篓子的落点按物体中心（而不是 TCP）对准。2026-11-18 两件都只在中心被尝试，各姿态都“抓取位进入”对方，两臂都没有抓。"""
    import poses as ps

    cal = svc.calib
    e1, e2, n = basis(cal)
    d1 = np.cos(0.5) * e1 + np.sin(0.5) * e2                 # make_world 的物体长边方向（box 的 yaw = 0.5）
    d2 = np.cross(n, d1)
    rf = foot_point(cal, (-0.42, -0.05))
    cf = rf + (0.025 + 0.025 + 0.002) * d2 - 0.045 * d1      # 眼镜盒贴在遥控器 +d2 一侧，沿长边占 −9.5 ~ +0.5 cm
    world, objects, containers = make_world(svc, monkeypatch, {"remote": (-0.42, -0.05), "case": (float(cf[0]), float(cf[1]))},
                                            {"basket": ((-0.39, 0.17), BASKET)}, sizes={"remote": (0.22, 0.05, 0.02), "case": (0.10, 0.05, 0.03)})
    true_estimate(world, monkeypatch)
    res = pp.clear(svc, objects, containers[0], execute=True)
    print("跳过：", [(x["name"], x["kind"], x["error"][:240]) for x in res.get("attempts_skipped", [])])
    assert res["error"] is None and sorted(res["completed"]) == ["case", "remote"], (res["failed"], res["error"])
    gp = world.grasp_pose["remote"]
    tcp_g = cal.tcp_of(ARM, gp)
    off = float((tcp_g - rf) @ d1)
    print(f"遥控器的抓取点相对中心沿长边 {off * 100:+.1f} cm")
    assert 0.02 <= off <= ps.GRIP_OFF_MAX + 0.005, off                 # 偏离中心，在没有挨着眼镜盒的一段（+d1）
    keys = [k for k in svc.rec.run["objects"] if k.startswith("remote")]
    ev = [e for k in keys for e in svc.rec.run["objects"][k]["events"]]
    assert any(e["kind"] == "grip_offset" and e.get("why") == "blocked" for e in ev), [e["kind"] for e in ev]
    # 篓子：物体中心（随夹爪转动）位于第一个落点（篓子中心）上方，TCP 偏开抓取点的偏移量
    Rg, pr = gg.pose_to_T(gp)[:3, :3], world.release_pose["remote"]
    centre_rel = cal.tcp_of(ARM, pr) + gg.pose_to_T(pr)[:3, :3] @ Rg.T @ (rf - tcp_g)
    bc = world.items["basket"]["foot"]
    first = res["results"][[r_.get("name") for r_ in res["results"]].index("remote")]
    if first.get("drop") == 0:
        assert horiz(cal, centre_rel - bc) < 0.012 and horiz(cal, cal.tcp_of(ARM, pr) - bc) > 0.015, (horiz(cal, centre_rel - bc),
                                                                                                    horiz(cal, cal.tcp_of(ARM, pr) - bc))
    world.assert_clean()


def test_long_object_is_grasped_near_its_upper_end_for_a_deep_insertion(svc, monkeypatch):  # noqa: F811
    """细长物体（10 × 3 × 2 cm）平放进不了 Ø8.5 cm 的圆格、立起进得去：任务开始时按头部粗略占地预判立起插入，抓取点取在立起后朝上的
    一端附近，使悬挂长度 ≈ 插入深度（INSERT_DEPTH）+ 夹爪本体高出沿口所需的长度（7.5 cm，夹在中部只有 6 cm）。下放到底时夹爪本体
    下沿仍高于沿口，物体下端进入格内约 INSERT_DEPTH（夹在中部时只进入约 1.5 cm）。"""
    from motion import BODY_DEPTH

    cal = svc.calib
    rim = 0.10
    world, objects, containers = make_world(svc, monkeypatch, {"r": (-0.42, -0.05)}, {},
                                            cavity={"at": (-0.44, 0.20), "body": (0.26, 0.20, rim), "off": (0.0, -0.05),
                                                    "slot": (0.085, 0.085, rim)}, sizes={"r": (0.10, 0.03, 0.02)})
    true_estimate(world, monkeypatch)
    foot0, ax0 = world.items["r"]["foot"].copy(), np.asarray(world.items["r"]["axis"], float)     # 放入后合成世界会移动物体
    res = svc.cmd_do({"objects": objects + containers, "tasks": [{"pick": "r", "place_in": "slot"}]}, execute=True)
    assert res["error"] is None and res["completed"] == ["r"], (res["failed"], res["error"])
    r = next(x for x in res["results"] if x.get("released"))
    info = svc.rec.run["objects"]["r"]["info"]
    print("预判", info.get("upright_pref"), "悬挂", r["below"], "松开时物体下端", r["bottom_h"])
    assert info.get("upright_pref") and abs(info["upright_pref"]["offset_cm"] - 1.5) < 0.6, info.get("upright_pref")
    assert r["upright"] and r["lowered"]
    off = abs(float((cal.tcp_of(ARM, world.grasp_pose["r"]) - foot0) @ ax0))
    assert 0.008 <= off <= 0.02, off                                  # 抓取点偏离中点约 1.3 cm（头部粗略占地长 10.4 cm）
    centre_hang = 0.5 * 0.10 + pp.UPRIGHT_MARGIN                      # 夹在中部时的悬挂长度 6 cm
    assert r["below"] > centre_hang + 0.008, r["below"]
    h = cal.height_of(ARM, cal.tcp_of(ARM, world.release_pose["r"]))
    assert h - BODY_DEPTH >= rim, h                                   # 夹爪本体下沿高于沿口
    # 夹在中部时 TCP 降到沿口 + 4.5 cm 为止，物体下端在沿口以下约 1.5 cm；靠上的一端夹住时至少再深 5 mm
    assert r["bottom_h"] <= rim + pp.REL_RIM + BODY_DEPTH + pp.NEAR_MARGIN - centre_hang - 0.005, r["bottom_h"]
    world.assert_clean()


def test_object_stood_up_in_the_tray_is_registered_at_its_full_height(svc, monkeypatch):  # noqa: F811
    """立起放进带模型托盘的长物体（18 × 3 × 2.5 cm，平放放不进任何格）：放入后登记的障碍物顶端按落定模型的最终姿态计（回正落到内底：
    内底 + 长边），占地取该格的开口；下一件的搬运从它上方经过时搬运高度使物体底部高出其顶端。此前按内底 + 平放的厚度登记（低于沿口，
    实际没有登记）：2026-11-19 电视遥控器立在格 4 里、顶端高出沿口约 10 cm，左臂搬运小遥控器时撞上它。
    下一件是薄物体（12 × 3.6 × 0.9 cm）：选出的抓取姿态使指尖与物体侧面的重叠满足要求（竖直或小倾角，见 poses.tip_overlap）。"""
    import poses as ps
    cal = svc.calib
    n = cal.table_n[ARM]
    world, objects, containers = make_world(svc, monkeypatch, {"long": (-0.42, -0.05), "thin": (-0.50, -0.18)}, {}, tray=((-0.40, 0.15), 0.0),
                                            sizes={"long": (0.18, 0.03, 0.025), "thin": (0.12, 0.036, 0.009)})
    seen, take0 = {}, pp.take

    def take(svc_, arm, t, dest, *a, **k):
        txt = t.get("text")
        name = (txt[0] if isinstance(txt, (list, tuple)) else str(txt)).replace("obj ", "")     # 合成世界的文本提示为 "obj <名称>"
        seen[name] = [dict(o) for o in (svc_.path_obstacles or []) if "已放入" in o["name"]]
        return take0(svc_, arm, t, dest, *a, **k)

    monkeypatch.setattr(pp, "take", take)
    res = pp.run(svc, objects + containers, [{"pick": "long", "place_in": "tray"}, {"pick": "thin", "place_in": "tray"}],
                 before=[["long", "thin"]], execute=True)
    print("跳过：", [(x["name"], x["kind"], x["error"][:200]) for x in res.get("attempts_skipped", [])])
    assert res["error"] is None and "long" in res["completed"], (res["failed"], res["error"])
    r = next(x for x in res["results"] if x.get("name") == "long" and x.get("released"))
    assert r["upright"]
    s_ = next(x for x in world.tray["slots"] if x["id"] == r["slot_id"])
    reg = [o for o in seen.get("thin", []) if o["name"].startswith("long")]
    assert reg, seen
    top = float(reg[0]["h_up"]) - 0.01
    # 竖直尺寸按物体的长边（18 cm；估计与头部粗略占地取较长者，允许多 2 cm），不按 2 × 悬挂长度（夹靠上的一端时会算高）
    # 顶端按落定模型的最终姿态登记（take 结果的 "settled"）：回正落到内底时 = 内底 + 长边，不再按松开时的最低点计
    # 回正落到内底，或斜靠在格壁上而重心在开口之内（settle.acceptable 都接受；释放姿态优先取回正的，没有可行的才取斜靠，poses.LEAN_BIAS）
    assert r["settled"]["entered"] and r["settled"]["state"] in ("upright", "leaning"), r.get("settled")
    # 上界：长边（估计允许多 1 cm）+ 抓取点沿长边的偏差 1 cm，厚度方向站不住时按可能倒向格壁的最高值 hypot(长, 厚)
    assert 0.18 - 1e-6 <= top - float(s_["floor_h"]) <= 0.215, (top, r["bottom_h"], r["below"], r["settled"])
    assert float(r["bottom_h"]) > float(s_["floor_h"]) + 0.02                 # 松开时物体最低点在内底以上数厘米：此前登记的顶端高出同样的量
    # 圆形放置位按圆登记（半径 = 开口直径 / 2，dest.placed_obstacle），中心即开口中心。矩形放置位按落定后的占地登记（settle.registered：
    # 回正且站得住的方向取截面的范围，其余方向取整个开口），没有伸出开口时占地在开口以内。2026-12-01 用户确定：立起放入用声明了
    # upright_pref 的 1~4 号格，其中按 order 取 3 → 1 → 4 → 2，7 号窄格不是立起放入的格，立起长物体分到 3 号格；2026-12-01 16:03 起曾分到
    # order 最小的 7 号窄长格（用户给出格的编号与优先级 7 3 1 4 2 5 6）；2026-11-25 起曾优先分到 3 / 4 号矩形格（模型的 upright_pref）；再之前 long 按浪费面积分到圆格，矩形的分支没有执行过，其“中心 = 开口中心、长 = 开口长”的
    # 期望只对整个开口的登记成立（2026-11-25 同一用例两次运行：一次登记整个开口，一次按截面登记、中心偏离开口中心 24 mm）
    print("登记：", {k: reg[0].get(k) for k in ("foot", "length", "width", "radius", "h_up")}, "格", s_["id"], s_["shape"], r["settled"])
    assert r["slot_id"] == 3, r["slot_id"]                                   # 立起放入：upright_pref 的格中 order 最小的 3 号格（2026-12-01 用户确定）
    d_ = np.asarray(reg[0]["foot"], float) - s_["centre"]
    if s_.get("shape") == "round":
        assert horiz(cal, d_) < 1e-6 and abs(float(reg[0]["radius"]) - 0.5 * float(s_["length"])) < 1e-9
    else:
        ax_ = np.asarray(s_["axis"], float)
        over_ = float((r["settled"].get("reg") or {}).get("over", 0.0))
        assert abs(float(d_ @ ax_)) + 0.5 * float(reg[0]["length"]) <= 0.5 * float(s_["length"]) + over_ + 1e-6, (d_, reg[0])
        assert abs(float(d_ @ np.cross(n, ax_))) + 0.5 * float(reg[0]["width"]) <= 0.5 * float(s_["width"]) + over_ + 1e-6, (d_, reg[0])
    print(f"立起的长物体：格 {r['slot_id']}，登记顶端 {top * 100:.1f} cm（沿口 {s_['rim_h'] * 100:.1f} cm）")
    rt = next((x for x in res["results"] if x.get("name") == "thin" and x.get("grasp_height") is not None), None)
    if rt is not None:
        e = dict(rt["estimate"], vlm=(0.005, 0.019))
        assert ps.tip_overlap(e, float(rt["grasp_height"]))[0], (rt["pose_key"], rt["grasp_height"])
        assert abs(float(rt["pose_key"][0])) <= 15.0, rt["pose_key"]
        if "long（已放入 tray）" in (rt.get("over") or []):     # 搬运走廊经过立着的长物体：物体底部高出其顶端
            assert float(rt["carry_height"]) - float(rt["grasp_height"]) >= top + 0.01 + ps.CARRY_CLEAR - 1e-6
    world.assert_clean()


@pytest.mark.parametrize("recovery_mode", ["internal", "abc_first", "abc_once"])
def test_unreachable_hint_slot_falls_back_to_another_fitting_slot(svc, monkeypatch, recovery_mode):  # noqa: F811
    """指定的格放得进、但搬运 / 释放的规划不通过（不可达）：记录事件 slot_rejected（写明原因与下一个改试的格）后改试其他放得进的格，
    事件 slot 的 hint_why 写明没有用指定格的原因，结果的 slots_rejected 列出被放弃的格。指定格的不可达由替换 carry_seq 模拟。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {}, tray=((-0.44, 0.22), 0.0))
    carry0 = pp.carry_seq
    hint_idx = next(i for i, s in enumerate(world.tray["slots"]) if s["id"] == 1)

    def carry_seq(svc_, arm, c, R, h_g, dest, drop, obstacles=(), **k):
        if dest.get("model") == "tray7" and k.get("slot") == hint_idx:
            return {"poses": None, "carry": 0.3, "drop": None, "over": [], "err": "测试：格 1 的释放位不可达", "hang": None}
        return carry0(svc_, arm, c, R, h_g, dest, drop, obstacles, **k)

    monkeypatch.setattr(pp, "carry_seq", carry_seq)
    import signals
    svc.recovery = signals.RecoveryPolicy.of(recovery_mode)
    res = pp.run(svc, objects + containers, [{"pick": "a", "place_in": "tray", "slot": 1}], execute=True)
    if recovery_mode == "abc_first":
        assert res["failed"][0]["trigger"] == "first_typed_failure"
        assert res["retried"] == [] and not res["completed"]
        world.assert_clean()
        return
    if recovery_mode == "abc_once":
        assert res["retried"] == ["a"] and res["completed"] == ["a"]
        assert res["attempts_skipped"][0]["details"]["internal_action"] == "change_slot"
        assert next(x for x in res["results"] if x.get("released"))["slot_id"] != 1
        world.assert_clean()
        return
    ev = [e for o_ in svc.rec.run["objects"].values() for e in o_["events"] if e["kind"] in ("slot", "slot_rejected")]
    print("选格事件：", [(e["kind"], e.get("id"), e.get("hint_why") or e.get("reason")) for e in ev])
    assert res["error"] is None and res["completed"] == ["a"], (res["failed"], res["error"])
    r = next(x for x in res["results"] if x.get("released"))
    assert r["slot_id"] != 1
    assert any(e["kind"] == "slot_rejected" and e["id"] == 1 and "不可达" in e["reason"] and e["next"] == r["slot_id"] for e in ev)
    assert any(e["kind"] == "slot" and e["id"] == r["slot_id"] and "放得进但规划不通过" in (e.get("hint_why") or "") and e.get("rejected") == [1]
               for e in ev)
    assert [x["id"] for x in r["slots_rejected"]] == [1] and "不可达" in r["slots_rejected"][0]["reason"]
    world.assert_clean()



@pytest.mark.parametrize("always", [False, True])
def test_rechosen_slot_that_would_block_a_pending_object_is_vetoed(svc, monkeypatch, always):  # noqa: F811
    """执行时改选放置位（预定格规划不通过）时，run 经 take 的 veto 参数给出否决条件（slot_veto：改放进该格后，其余尚未放入物体的搬运高度
    会被抬到没有逆解）：_take 的 select_slot 对改选到的格（不是预定格）调用它，被否决的记事件 slot_spared（原因“会挡住其余尚未放入的物体”）
    并改试下一个；都被否决时不抓取，PlanError 写明各格挡住了谁。否决条件由替换 take 的 veto 模拟（always=False：只否决第一个改选的格；
    True：一律否决），预定格 1 的不可达同 test_unreachable_hint_slot_falls_back_to_another_fitting_slot。2026-12-01 实机：左臂的遥控器
    改选到离左臂最远的前排右列格 2，右臂随后去格 1 / 3 的眼镜盒释放位被抬到 TCP 35.9 cm、没有逆解。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {}, tray=((-0.44, 0.22), 0.0))
    left_arm_only(monkeypatch)
    carry0, take0 = pp.carry_seq, pp.take
    hint_idx = next(i for i, s in enumerate(world.tray["slots"]) if s["id"] == 1)

    def carry_seq(svc_, arm, c, R, h_g, dest, drop, obstacles=(), **k):
        if dest.get("model") == "tray7" and k.get("slot") == hint_idx:
            return {"poses": None, "carry": 0.3, "drop": None, "over": [], "err": "测试：格 1 的释放位不可达", "hang": None}
        return carry0(svc_, arm, c, R, h_g, dest, drop, obstacles, **k)

    asked = []

    def take(*a, **k):
        assert callable(k.get("veto")), "run 应经 slot_inputs 给出 veto"

        def veto(sid, top):
            asked.append((sid, round(float(top), 3)))
            return "测试：会挡住 b" if always or len(asked) == 1 else None
        k["veto"] = veto
        return take0(*a, **k)

    monkeypatch.setattr(pp, "carry_seq", carry_seq)
    monkeypatch.setattr(pp, "take", take)
    res = pp.run(svc, objects + containers, [{"pick": "a", "place_in": "tray", "slot": 1}], execute=True)
    ev = [e for o_ in svc.rec.run["objects"].values() for e in o_["events"] if e["kind"] in ("slot", "slot_rejected", "slot_spared")]
    print("选格事件：", [(e["kind"], e.get("id"), (e.get("reason") or "")[:40]) for e in ev], "否决调用：", asked)
    assert asked and all(sid != 1 for sid, _ in asked), asked           # 预定格不经 veto
    spared = [e for e in ev if e["kind"] == "slot_spared" and "会挡住其余尚未放入的物体" in (e.get("reason") or "")]
    if always:
        assert res["completed"] == [] and res["failed"] and "改选" in res["failed"][0]["error"] \
            and "都会挡住其余尚未放入的物体" in res["failed"][0]["error"], res["failed"][0]["error"]
        assert len(spared) == len({sid for sid, _ in asked}) >= 1, (spared, asked)
        assert not any(x.get("released") for x in res["results"])
    else:
        assert res["error"] is None and res["completed"] == ["a"], (res["failed"], res["error"])
        r = next(x for x in res["results"] if x.get("released"))
        assert r["slot_id"] not in (1, asked[0][0]) and [e["id"] for e in spared] == [asked[0][0]], (r["slot_id"], asked, spared)
    world.assert_clean()

def test_grasp_segment_failure_does_not_retry_other_slots(svc, monkeypatch):  # noqa: F811
    """抓取段（当前位置 → 抓取位）被旁边的物体挡住时，失败与放置位无关：carry_seq 给出 fail_seg == "grasp"（按 check_chain 的失败位置判定），
    _take 不改试其他空格、也不再试降低的释放位 / 倾斜进入，事件 slot_rejected 与 PlanError 写明“抓取段不通过，不改试其他放置位”。
    挡住抓取段的物体由替换 carry_seq 时在路径检查的障碍物中加一个立在抓取点上的小方块模拟（2026-11-19 22:11 电视遥控器旁的纸巾盒）。
    托盘中有 7 个空格。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {}, tray=((-0.44, 0.22), 0.0))
    left_arm_only(monkeypatch)
    carry0 = pp.carry_seq
    calls = []

    def carry_seq(svc_, arm, c, R, h_g, dest, drop, obstacles=(), **k):
        if dest.get("model") != "tray7":
            return carry0(svc_, arm, c, R, h_g, dest, drop, obstacles, **k)
        n_ = svc_.calib.table_n[arm]
        foot = np.asarray(c, float) - svc_.calib.height_of(arm, np.asarray(c, float)) * n_
        block = {"name": "blocker", "foot": foot, "radius": 0.006, "h_up": 0.10, "soft": False}
        saved = svc_.path_obstacles
        svc_.path_obstacles = list(saved or []) + [block]
        try:
            r_ = carry0(svc_, arm, c, R, h_g, dest, drop, obstacles, **k)
        finally:
            svc_.path_obstacles = saved
        calls.append((k.get("slot"), tuple(k.get("stages") or ()), r_.get("fail_seg"), (r_.get("err") or "")[:80]))
        return r_

    monkeypatch.setattr(pp, "carry_seq", carry_seq)
    res = pp.run(svc, objects + containers, [{"pick": "a", "place_in": "tray"}], execute=True)
    print("carry_seq 调用：", calls)
    print("失败：", [(f["name"], f["error"][:200]) for f in res["failed"]])
    assert calls and all(seg == "grasp" for _, _, seg, _ in calls), calls
    assert all(st == ("carry",) for _, st, _, _ in calls)                     # 没有进入降低的释放位 / 倾斜进入
    for key, o_ in svc.rec.run["objects"].items():                          # 每次 take（含任务层的重试）只选一个格
        ev = o_["events"]
        assert sum(e["kind"] == "slot" for e in ev) <= 1, (key, ev)
        rej = [e for e in ev if e["kind"] == "slot_rejected"]
        assert all(e.get("grasp_only") and e["next"] is None and "抓取段不通过" in e["note"] for e in rej), rej
    assert res["failed"] and "抓取段不通过，不改试其他放置位" in res["failed"][0]["error"]
    world.assert_clean()


def _strip_slot_order(monkeypatch) -> None:
    """把读取到的托盘模型换成去掉各格 order / upright_pref 的副本：没有声明放置顺序与立起偏好的托盘（2026-11-25 之前的 tray7）。"""
    real = dest_model.load

    def load(name):
        m = real(name)
        return dict(m, slots=[{k: v for k, v in s_.items() if k not in ("order", "upright_pref")} for s_ in m["slots"]])

    monkeypatch.setattr(dest_model, "load", load)


def test_rise_is_reported_and_slots_that_do_not_interact_cost_nothing(svc, monkeypatch):  # noqa: F811
    """只规划：返回值 rise 仍给出各件预计放入后是否高出沿口（dest.rise_above_rim，只作报告）。长物体 long（18 × 3 × 2.5 cm）平放放不进
    任何格，预计立起插入、高出沿口；small（7 × 3 × 4 cm）分配到格后平放，不高出。模型去掉 order / upright_pref（_strip_slot_order）时
    long 立起放进 6 号圆格（左后），small 平放进前排的 1 号格：两格相距远，两种顺序的阻挡代价都为 0（order_cost 没有阻挡的一对），
    顺序由难度与模型顺序决定。2026-12-03 前按“高出沿口者排后”（order.py 规则 3）把 long 排到 small 之后。"""
    _strip_slot_order(monkeypatch)
    world, objects, containers = make_world(svc, monkeypatch, {"long": (-0.42, -0.05), "small": (-0.50, -0.18)}, {}, tray=((-0.40, 0.15), 0.0),
                                            sizes={"long": (0.18, 0.03, 0.025), "small": (0.07, 0.03, 0.04)})
    res = pp.run(svc, objects + containers, [{"pick": "long", "place_in": "tray"}, {"pick": "small", "place_in": "tray"}])
    print("预计：", {k: (v["state"], v["pose"], v["slots"], v["why"]) for k, v in res["rise"].items()}, "顺序：", res["order"], res["order_cost"])
    assert res["rise"]["long"]["state"] is True and res["rise"]["long"]["pose"] == "upright", res["rise"]
    assert res["rise"]["small"]["state"] is False and res["rise"]["small"]["slots"] == [res["slots"]["small"]["id"]], res["rise"]
    assert (res["slots"]["long"]["id"], res["slots"]["small"]["id"]) == (6, 1), res["slots"]
    assert res["order_cost"]["blocked"] == [] and sorted(res["order"]) == ["long", "small"] and not res["executed"], res["order_cost"]


def test_low_object_goes_before_the_tall_one_that_would_block_it(svc, monkeypatch):  # noqa: F811
    """只规划（2026-12-03 起按阻挡代价排序，order.py）：small（7 × 3 × 4 cm）指定放进前排中间的 1 号格，平放、不高出沿口，不阻挡任何任务；
    long（18 × 3 × 2.5 cm）立起放进 1 号格正后方的 3 号格（分配：声明了 upright_pref 的格中 order 最小者），高出沿口：先放 long 时 small 的
    搬运走廊经过它、搬运高度被抬高。模型顺序 long 在前时排序把 small 提前（reordered 的原因为“减少托盘中的阻挡”），order_cost 没有阻挡的一对；
    plan 的 before 要求 long 在前时按 before，order_cost 记下 long 对 small 的阻挡。slots[物体].order 仍给出格的等级。
    此前（托盘模型的放置顺序等级，order.py 规则 3）long 的格等级 1 小于 small 的 2，long 在前。"""
    world, objects, containers = make_world(svc, monkeypatch, {"long": (-0.42, -0.05), "small": (-0.50, -0.18)}, {}, tray=((-0.40, 0.15), 0.0),
                                            sizes={"long": (0.18, 0.03, 0.025), "small": (0.07, 0.03, 0.04)})
    tasks = [{"pick": "long", "place_in": "tray"}, {"pick": "small", "place_in": "tray", "slot": 1}]
    res = pp.run(svc, objects + containers, tasks)
    print("分配：", {k: (v["id"], v["mode"], v.get("order")) for k, v in res["slots"].items()}, "顺序：", res["order"], res["reordered"],
          res["order_cost"])
    assert (res["slots"]["small"]["id"], res["slots"]["small"]["mode"], res["slots"]["small"]["order"]) == (1, "flat", 2), res["slots"]["small"]
    assert (res["slots"]["long"]["id"], res["slots"]["long"]["mode"], res["slots"]["long"]["order"]) == (3, "upright", 1), res["slots"]["long"]
    assert res["rise"]["long"]["state"] is True and res["rise"]["small"]["state"] is False, res["rise"]
    assert res["order"] == ["small", "long"] and not res["executed"], res["order"]
    assert {x["name"]: x["reason"] for x in res["reordered"]}["long"] == "减少托盘中的阻挡", res["reordered"]
    assert res["order_cost"]["blocked"] == [], res["order_cost"]
    held = pp.run(svc, objects + containers, tasks, before=[["long", "small"]])
    assert held["order"] == ["long", "small"], held["order"]
    assert [(x["first"], x["then"]) for x in held["order_cost"]["blocked"]] == [("long", "small")], held["order_cost"]


def test_slot_blocked_by_a_placed_tall_object_falls_back_to_another_slot(svc, monkeypatch):  # noqa: F811
    """选定的格下放路径被已放入的高物体挡住、另一个空格可行时改用另一个格（_take 的 SLOT_RETRY）。2026-11-19 实机：水瓶立在格 5、电视遥控器
    立起插在格 3，两个眼镜盒都只试了圆格 6，下放时夹爪本体经过水瓶，24 / 12 种姿态组合与 4 个偏离中心的抓取点全部不通过，未抓取；
    当时格 1、2、4 空着、立起放得进。
    合成场景：长物体 remote（18 × 3 × 2.5 cm，平放放不进任何格）立起放进格 3，真实顶端约 18 cm、高出沿口约 7 cm（首选格可行：不改试，
    结果没有 slots_rejected，与原有行为相同）；之后 b 指定放进格 3 后方的长条格 7，下放时手指经过立着的 remote 而不通过（离线探查：
    指定格 1、4、6 时可行，不改试），记录 slot_rejected 后改用其他格并放入。独立碰撞判定按物体的真实姿态检查全部运动。
    2026-11-23 起（S1）先在指定的格上试备选抓取姿态：在该格的时间内找到可行姿态时 b 留在格 7（没有 slots_rejected），否则照旧改用其他格；
    两种结果都要求放入且没有碰撞（备选姿态的搜索受规划时间预算约束，结果随计算速度变化）。"""
    cal = svc.calib
    world, objects, containers = make_world(svc, monkeypatch, {"remote": (-0.42, -0.05), "b": (-0.30, -0.10)}, {}, tray=((-0.40, 0.15), 0.0),
                                            sizes={"remote": (0.18, 0.03, 0.025), "b": (0.07, 0.03, 0.04)})
    HINT = 7
    res = pp.run(svc, objects + containers, [{"pick": "remote", "place_in": "tray", "slot": 3}, {"pick": "b", "place_in": "tray", "slot": HINT}],
                 before=[["remote", "b"]], execute=True)
    ev = [(k_, e) for k_, o_ in svc.rec.run["objects"].items() for e in o_["events"] if e["kind"] in ("slot", "slot_rejected")]
    print("选格事件：", [(k_, e["kind"], e.get("id"), e.get("next"), (e.get("reason") or e.get("hint_why") or "")[:160]) for k_, e in ev])
    print("跳过：", [(x["name"], x["kind"], x["error"][:200]) for x in res.get("attempts_skipped", [])])
    assert res["error"] is None and res["completed"] == ["remote", "b"], (res["failed"], res["error"])
    r = next(x for x in res["results"] if x.get("name") == "remote" and x.get("released"))
    assert r["upright"] and r["slot_id"] == 3 and "slots_rejected" not in r, r.get("slots_rejected")
    rb_ = next(x for x in res["results"] if x.get("name") == "b" and x.get("released"))
    rej = rb_.get("slots_rejected") or []
    if rb_["slot_id"] == HINT:                                   # S1：指定的格以备选抓取姿态可行，不改试
        assert not rej, rej
        world.assert_clean()
        return
    # 2026-12-01 起立起放入后不再归位重新拍摄（P2），遥控器搬运期间为 b 做的预先规划被沿用：格 7 不可行在预先规划中已判定，b 直接改选，
    # b 的结果没有 slots_rejected，选格事件的 hint_why 写明“预先规划 … 判定放置位 6 不可行”
    pre_ = [e for k_, e in ev if k_.startswith("b") and e["kind"] == "slot" and e.get("hint") == HINT
            and "预先规划" in (e.get("hint_why") or "") and f"放置位 {HINT} 不可行" in (e.get("hint_why") or "")]
    if not rej and pre_:
        assert rb_["slot_id"] not in (HINT, 3) and rb_["lowered"] and "释放位" in pre_[0]["hint_why"], (rb_, pre_)
        world.assert_clean()
        return
    # 放弃格 7 的原因出在与放置位有关的段（释放 / 下放）。按方向的倾斜候选使首个列出的原因不一定是已放入的遥控器（也可能是头部相机的间距、关节限位）
    assert rej and rej[0]["id"] == HINT and "释放位" in rej[0]["reason"], rej
    assert rb_["slot_id"] not in [x["id"] for x in rej] and rb_["slot_id"] != 3 and rb_["lowered"], rb_
    assert any(k_.startswith("b") and e["kind"] == "slot_rejected" and e["id"] == HINT and e["next"] is not None for k_, e in ev)
    assert any(k_.startswith("b") and e["kind"] == "slot" and e["id"] == rb_["slot_id"] and e.get("rejected") for k_, e in ev)
    s_ = next(x for x in world.tray["slots"] if x["id"] == rb_["slot_id"])
    print(f"b：放弃格 {[x['id'] for x in rej]}，放进格 {rb_['slot_id']}，TCP 相对该格中心 "
          f"{horiz(cal, cal.tcp_of(ARM, world.release_pose['b']) - s_['centre']) * 1e3:.1f} mm")
    world.assert_clean()


def test_regression_upright_object_in_the_tray_is_not_hit_by_the_next_carry(svc, monkeypatch):  # noqa: F811
    """回归（2026-11-19 实机）：电视遥控器（18 × 3 × 2.5 cm，平放放不进任何格）立起放进托盘的格 3，真实顶端约 18.4 cm、高出沿口约 7 cm；
    下一件 b 指定放进格 7，从 (−0.30, −0.10) 搬过去的途中经过格 3 上方。修复前（0d16c39 之前）立起的物体按内底 + 平放的厚度登记（低于沿口，
    实际没有登记为障碍物），搬运高度只按托盘沿口定（b 的底面约 17 cm），b 与两指撞上立着的遥控器（当天小遥控器在搬运途中撞上它）。
    独立碰撞判定按物体的真实姿态（松开后转正、立在格 3 的内底上）检查，不看程序登记了什么：在恢复修复前登记方式的代码上记为“手指 /
    被夹持物体进入 remote 12.5 mm”。修复后按松开时的位置与物体长度登记：b 的搬运要么抬高越过它，要么在规划阶段被拒绝（不运动）。"""
    cal = svc.calib
    n = cal.table_n[ARM]
    world, objects, containers = make_world(svc, monkeypatch, {"remote": (-0.42, -0.05), "b": (-0.30, -0.10)}, {}, tray=((-0.40, 0.15), 0.0),
                                            sizes={"remote": (0.18, 0.03, 0.025), "b": (0.07, 0.03, 0.04)})
    res = pp.run(svc, objects + containers, [{"pick": "remote", "place_in": "tray", "slot": 3}, {"pick": "b", "place_in": "tray", "slot": 7}],
                 before=[["remote", "b"]], execute=True)
    print("跳过：", [(x["name"], x["kind"], x["error"][:200]) for x in res.get("attempts_skipped", [])])
    assert res["error"] is None and "remote" in res["completed"], (res["failed"], res["error"])
    r = next(x for x in res["results"] if x.get("name") == "remote" and x.get("released"))
    s3 = next(x for x in world.tray["slots"] if x["id"] == 3)
    top = max(float((b.c - cal.table_p[ARM]) @ n) + float(np.abs(b.R.T @ n) @ b.half) for b in world.items["remote"]["solid"])
    print(f"遥控器：格 {r['slot_id']}，立起 {r['upright']}，真实顶端 {top * 100:.1f} cm（沿口 {s3['rim_h'] * 100:.1f} cm）")
    assert r["upright"] and r["slot_id"] == 3 and top > s3["rim_h"] + 0.05, (r["upright"], r["slot_id"], top)
    if "b" not in res["completed"]:                         # 规划阶段拒绝：没有夹着物体停下，失败类别为规划
        assert [(f["name"], f["kind"]) for f in res["failed"]] == [("b", "plan")] and "搬运路径" in res["failed"][0]["error"], res["failed"]
    world.assert_clean()


def test_placed_flat_height_uses_the_estimate_and_the_plan_midpoint():
    """平放的物体放进格后登记的竖直尺寸（pickplace.flat_vert）：估计的高度与 plan 高度范围中值中较大者，不再叠加估计的上界与 plan 上限。
    2026-11-24 实机（任务 154013）：口香糖罐（高 83 mm）按 plan 上限 12 cm 登记、黑色摆件按估计上界 9.5 cm 登记，都高于格的沿口最低处
    （约 8.5 cm）而成为障碍物。透明水瓶的闭环估计偏低，仍由 plan 中值补足（回放的 registered_top 一项）。"""
    assert pp.flat_vert(0.07125, (0.075, 0.09)) == pytest.approx(0.0825)      # 口香糖罐：plan 范围按实测给出时取中值
    assert pp.flat_vert(0.08, (0.06, 0.085)) == pytest.approx(0.08)          # 估计高于中值：取估计值，不再加上界的 1.5 cm
    assert pp.flat_vert(0.1575, (0.16, 0.19)) == pytest.approx(0.175)        # 透明水瓶：估计偏低，由 plan 中值补足（实测 17.7 cm）
    assert pp.flat_vert(0.04) == pytest.approx(0.04)                         # 没有 plan 高度范围


@pytest.mark.parametrize("patched", [False, True, "fits"])
def test_upright_object_is_checked_against_the_rim_at_the_next_home(svc, monkeypatch, patched):  # noqa: F811
    """立起放进托盘、按落定模型登记为高出沿口的物体：在下一次两臂都在 home 的拍摄中（换臂、重试、任务结束）按放入前后的图像判断是否真的
    伸出沿口（top_check，与没有模型的格的 cavity_check 相同的判据），判为没有伸出时不再作为障碍物。2026-11-24 实机（任务 154013）：灰色眼镜盒
    立起放进 5 号格后倒下平躺，仍按长边登记为顶端 19.4 cm，挡住了相邻圆格水瓶的释放位。
    2026-11-24 ~ 12-01 在下一件之前先归位拍摄；12-01 起不为它单独归位（用户要求放完直接抓下一件）：下一件 b 不经过“放入格之后”的重新拍摄
    直接接着抓，规划时 rod 按落定模型的顶端登记（b 的障碍物中有它，偏保守），核对在任务结束时的拍摄中进行。
    合成场景同 test_regression_upright_object_in_the_tray_is_not_hit_by_the_next_carry：rod（18 cm）立起放进格 3，真实顶端高出沿口约 7 cm。
    物体名不含 tray7 放置规则的关键词（2026-11-30 起名称含 remote 的物体只能立起放进 1、2、3、4 号格，plan 的 slot 5 不被采用）：本用例检查
    放入后的顶端核对，与放置规则无关。
    patched=False：按图像判为伸出，登记不变。
    patched="fits"：rod 改放进 5 号格（165.5 × 87.5 mm：18 cm 的物体在其中斜躺时可以低到沿口），把图像的判断替换为“没有伸出”（模拟
    立起后倒下），任务结束时登记降到沿口最低处（合成世界中 rod 仍立着，不检查碰撞）。
    patched=True（2026-11-25 起）：同样替换为“没有伸出”，但 rod 在 3 号格（81.5 × 77.5 mm，深约 10 cm）：18 cm 的物体在该格内几何上的最低
    顶端约 15.7 cm，不可能低到沿口，图像的判断不采用（decided 为 "impossible"），登记不变。此前这种情形也降到沿口。"""
    seen, take0 = [], pp.take

    def take(*a, **k):
        seen.append([str(o.get("name")) for o in (svc.path_obstacles or [])])
        return take0(*a, **k)

    monkeypatch.setattr(pp, "take", take)
    if patched:
        monkeypatch.setattr(opening, "protrude", lambda *a, **k: {"protrude": "no", "basis": "image", "top_min": None, "why": "测试：替换为没有伸出"})
    slot_r = 5 if patched == "fits" else 3
    world, objects, containers = make_world(svc, monkeypatch, {"rod": (-0.42, -0.05), "b": (-0.30, -0.10)}, {}, tray=((-0.40, 0.15), 0.0),
                                            sizes={"rod": (0.18, 0.03, 0.025), "b": (0.07, 0.03, 0.04)})
    res = pp.run(svc, objects + containers, [{"pick": "rod", "place_in": "tray", "slot": slot_r}, {"pick": "b", "place_in": "tray", "slot": 7}],
                 before=[["rod", "b"]], execute=True)
    r = next(x for x in res["results"] if x.get("name") == "rod" and x.get("released"))
    assert r["upright"] and r["slot_id"] == slot_r, (r.get("upright"), r.get("slot_id"))
    ev = [e for o_ in svc.rec.run["objects"].values() for e in o_["events"] if e["kind"] == "slot_top_check"]
    print("核对：", [(e["name"], e["protrude"], e["basis"], e["top_before_cm"], e["top_cm"], e["rim_cm"], e["why"][:80]) for e in ev])
    assert len(ev) == 1 and ev[0]["name"] == "rod" and ev[0]["slot"] == slot_r and ev[0]["upright"], ev
    assert len(seen) >= 2, seen
    held = [x for x in seen[1] if x.startswith("rod（已放入")]
    refreshed = [e.get("reason") for o_ in svc.rec.run["objects"].values() for e in o_["events"] if e["kind"] == "refresh"] + \
                [e.get("reason") for e in svc.rec.run["events"] if e["kind"] == "refresh"]
    assert "放入格之后" not in refreshed and held, (refreshed, seen[1])       # 不归位拍摄，b 按落定模型的登记规划
    assert res["completed"] == ["rod", "b"], (res["completed"], res["failed"])
    if patched == "fits":
        assert ev[0]["protrude"] == "no" and ev[0]["decided"] == "below_rim" and ev[0]["top_cm"] == ev[0]["rim_cm"], ev
        assert ev[0]["top_min_cm"] <= ev[0]["rim_cm"] + 2.0, ev
    elif patched:
        assert ev[0]["protrude"] == "no" and ev[0]["decided"] == "impossible" and ev[0]["top_cm"] == ev[0]["top_before_cm"], ev
        assert ev[0]["top_min_cm"] > ev[0]["rim_cm"] + 4.0, ev
    else:
        assert ev[0]["protrude"] in ("yes", "unknown") and ev[0]["top_cm"] == ev[0]["top_before_cm"], ev
        world.assert_clean()


def test_tray7_place_rules_override_a_plan_slot_outside_the_allowed_slots(svc, monkeypatch):  # noqa: F811
    """tray7 的缺省放置规则（2026-11-30 用户确定）：名称含 remote 的物体只能立起放进 1、2、3、4 号格。plan 给 slot 5（纸巾包的格）时
    不采用（place_rules 带 hint_dropped，warnings 说明），任务开始时的分配为允许的格中的立起；plan 任务写了 slots / upright 时以任务为准。只规划。"""
    sizes = {"tv_remote": (0.18, 0.03, 0.025), "rod": (0.18, 0.03, 0.025)}
    world, objects, containers = make_world(svc, monkeypatch, {"tv_remote": (-0.42, -0.05), "rod": (-0.30, -0.10)}, {}, tray=((-0.40, 0.15), 0.0),
                                            sizes=sizes)
    res = pp.run(svc, objects + containers, [{"pick": "tv_remote", "place_in": "tray", "slot": 5},
                                             {"pick": "rod", "place_in": "tray", "slots": [7, 3], "upright": True}], execute=False)
    pr = res["place_rules"]
    assert pr["tv_remote"]["slots"] == [1, 2, 3, 4] and pr["tv_remote"]["upright"] and pr["tv_remote"]["hint_dropped"] == 5, pr
    assert pr["rod"] == {"slots": [3, 7], "upright": True, "source": "plan"}, pr
    assert res["slots"]["tv_remote"]["id"] in (1, 2, 3, 4) and res["slots"]["tv_remote"]["mode"] == "upright", res["slots"]["tv_remote"]
    assert res["slots"]["rod"]["id"] in (3, 7) and res["slots"]["rod"]["mode"] == "upright", res["slots"]["rod"]
    assert any("tv_remote" in w and "不在允许的格" in w for w in res["warnings"]), res["warnings"]


def test_untrusted_tray_pose_rejects_registration_and_is_not_cached(svc, monkeypatch):  # noqa: F811
    """带模型的托盘位姿两条臂都只来自头部图像、重合度低（2026-12-04 11:48 new_4090：0.17，6 号格算到托盘外的桌面上）：登记失败
    （RegisterError，do 在 resolve 阶段被拒绝、不运动），错误点名托盘与 point，位姿不写入缓存；之后位姿可信时照常登记。
    带模型的托盘按模型登记的分割短语补全 text（dest_model.seg_text），不改调用方的 plan。"""
    world, objects, containers = make_world(svc, monkeypatch, {"rod": (-0.42, -0.05)}, {}, tray=((-0.40, 0.15), 0.0),
                                            sizes={"rod": (0.18, 0.03, 0.025)})
    monkeypatch.setattr(svc, "_dest_poses", {}, raising=False)
    truth = dest_pose.estimate                              # make_world 替换的真值估计（腕部对齐）
    head_only = {}

    def low(svc_, arm, snap_id, head_mask, model, ignore=None):
        head_only[arm] = True
        return dict(truth(svc_, arm, snap_id, head_mask, model, ignore=ignore), source="head", iou=0.2,
                    warning=f"{arm}_wrist 对齐未采用（测试），位姿只来自头部图像")

    monkeypatch.setattr(dest_pose, "estimate", low)
    tasks = [{"pick": "rod", "place_in": "tray"}]
    with pytest.raises(pp.RegisterError) as ei:
        pp.run(svc, objects + containers, tasks, execute=False)
    msg = "；".join(ei.value.errors)
    assert len(ei.value.errors) == 1 and msg.startswith("tray：位姿不可信") and "重合度 0.20" in msg and "point" in msg, msg
    assert set(head_only) == set(gg.ARMS) and "tray" not in svc._dest_poses
    assert containers[-1]["text"] == "tray"                 # 调用方的 plan 不变
    monkeypatch.setattr(dest_pose, "estimate", truth)
    res = pp.run(svc, objects + containers, tasks, execute=False)
    assert res["containers"]["tray"]["cached"] is False and {e["source"] for e in res["containers"]["tray"]["pose"].values()} == {"wrist"}
    assert "tray" in svc._dest_poses


def test_tray7_tissue_rule_forbids_standing_up(svc, monkeypatch):  # noqa: F811
    """tray7 的放置规则：名称含 tissue 的物体不得立起（用户 2026-12-01：纸巾包按偏大的头部占地被判为平放放不进 5 号格，立起放入后高出沿口）。
    合成场景：两件 18 × 3 cm 的细长物体，平放超过所有格的开口、立起放得进。tissue_pack 按规则不立起：任务开始时没有分配到格，执行时
    不抓取（no_free_placement_slot，错误说明含“不得立起”）；plan 任务写 "upright": false 的 rod 同样不立起（来源为 plan）；
    不受限的 bar 照常立起。规则建议的 5 号格（prefer）与 plan 写了 slot 相同，放不进时仍按试探性平放（tentative）保留到执行时确认。"""
    sizes = {"tissue_pack": (0.18, 0.03, 0.025), "rod": (0.18, 0.03, 0.025), "bar": (0.18, 0.03, 0.025)}
    world, objects, containers = make_world(svc, monkeypatch, {"tissue_pack": (-0.42, -0.05), "rod": (-0.30, -0.10), "bar": (-0.36, 0.02)}, {},
                                            tray=((-0.40, 0.15), 0.0), sizes=sizes)
    tasks = [{"pick": "tissue_pack", "place_in": "tray"}, {"pick": "rod", "place_in": "tray", "upright": False}, {"pick": "bar", "place_in": "tray"}]
    res = pp.run(svc, objects + containers, tasks, execute=False)
    pr = res["place_rules"]
    assert pr["tissue_pack"]["upright"] is False and pr["tissue_pack"]["source"].endswith("的放置规则"), pr
    assert pr["rod"] == {"slots": None, "upright": False, "source": "plan"}, pr
    s_t = res["slots"]["tissue_pack"]
    assert s_t["id"] == 5 and s_t["mode"] == "flat" and s_t["tentative"], s_t
    assert res["slots"]["rod"] is None or res["slots"]["rod"]["id"] is None, res["slots"]["rod"]
    assert res["slots"]["bar"]["mode"] == "upright", res["slots"]["bar"]
    world, objects, containers = make_world(svc, monkeypatch, {"tissue_pack": (-0.42, -0.05)}, {}, tray=((-0.40, 0.15), 0.0),
                                            sizes={"tissue_pack": sizes["tissue_pack"]})
    res = pp.run(svc, objects + containers, [{"pick": "tissue_pack", "place_in": "tray"}], execute=True)
    print("失败：", [(f["name"], f.get("failure_type"), f["error"][:200]) for f in res["failed"]])
    assert res["completed"] == [] and not any(r.get("released") for r in res["results"]), res["results"]
    assert res["failed"] and "不得立起" in res["failed"][0]["error"], res["failed"]


def test_far_arm_is_confirmed_only_when_a_retry_switches_to_it(svc, monkeypatch):  # noqa: F811
    """只按单次位移放宽才可达的臂（grasp_reachable 的 "reach_unconfirmed"：抓取位超出单次位移上限、预抓取位在上限内）不在选臂时做完整的
    预抓取位规划（离线回归每次中位 0.53 s，几乎都是不会被选中的远臂），只在实际使用该臂之前确认：选中时由 confirm_arms，换臂重试前由
    confirm_switch。物体在左臂基座系 (-0.42, -0.05)（距右臂 home 约 0.71 m，见 left_arm_only）；take 一律抛出规划失败。
      1. 只规划：右臂判为可达，但不调用 grasp_plannable；
      2. 左臂规划失败后换右臂重试：先确认右臂，确认通过则用右臂重试；
      3. 确认不通过：记事件 retry_arm_unplannable，右臂记为不可达，不换臂重试。"""
    import poses

    gp_calls = []
    gp0 = pp.grasp_plannable
    verdict = {"right": None}

    def gp(svc_, arm, t):
        gp_calls.append(arm)
        if arm == "right" and verdict["right"] is not None:
            return verdict["right"], "测试：右臂的预抓取位不可规划"
        return gp0(svc_, arm, t)
    monkeypatch.setattr(pp, "grasp_plannable", gp)
    monkeypatch.setattr(poses, "grasp_plannable", gp)
    takes = []

    def take(svc_, arm, t, dest, drop, obstacles, speed, mode, grip=None, **k):
        takes.append(arm)
        e = pp.PlanError(f"[{arm}] 测试：规划不通过；未抓取")
        e.skip_ok, e.kind = True, "plan"
        raise e
    monkeypatch.setattr(pp, "take", take)
    reach = []
    gr0 = pp.grasp_reachable

    def gr(svc_, arm, t, **kw):
        r = gr0(svc_, arm, t, **kw)
        reach.append((arm, r[0], bool(t.get("reach_unconfirmed"))))
        return r
    monkeypatch.setattr(pp, "grasp_reachable", gr)
    task = [{"pick": "a", "place_in": "near_box"}]
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {"near_box": ((-0.28, -0.28), SMALL)})
    res = pp.run(svc, objects + containers, task, execute=False)
    assert ("right", True, True) in reach and res["arms"]["a"] == "left", (reach, res["arms"])
    assert "right" not in gp_calls, gp_calls

    gp_calls.clear()
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {"near_box": ((-0.28, -0.28), SMALL)})
    res = pp.run(svc, objects + containers, task, execute=True)
    assert takes[:2] == ["left", "right"] and gp_calls.count("right") == 1, (takes, gp_calls)

    takes.clear(), gp_calls.clear()
    verdict["right"] = False
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {"near_box": ((-0.28, -0.28), SMALL)})
    res = pp.run(svc, objects + containers, task, execute=True)
    ev = [e for o_ in svc.rec.run["objects"].values() for e in o_["events"] if e["kind"] == "retry_arm_unplannable"] + \
         [e for e in svc.rec.run.get("events", []) if e.get("kind") == "retry_arm_unplannable"]
    assert "right" not in takes and gp_calls.count("right") == 1, (takes, gp_calls)
    assert ev and ev[0]["arm"] == "right", ev
    assert res["completed"] == [] and res["failed"] and res["failed"][0]["kind"] == "plan", res["failed"]


def test_top_grasp_whose_carry_fails_is_retried_with_a_side_grasp(svc, monkeypatch):  # noqa: F811
    """顶部下抓的搬运序列（抬起位 → 释放位）规划不通过、尚未抓取时，回 home 改用侧向抓取重试一次（SIDE_FALLBACK）。2026-11-24 实机
    （任务 154013）：水瓶顶抓的释放位 TCP 35.2 cm 不可达，未抓取即放弃；侧抓时物体在 TCP 下方只有约半高，释放位低得多。
    合成场景：高 16 cm 的物体 tall 放进篓子；take 在非侧抓时抛出顶抓的搬运失败（carry_error，与 _take 相同），侧抓时抛出另一个规划失败
    （合成世界的夹取判定不支持侧抓，侧抓的实际放入由实机验证）。检查流程：记事件 side_fallback、紧接着以 mode="side" 调用，两种方式都不通过时
    错误说明中保留顶抓的原因。矮物体（低于 SIDE_MIN_H）不重试。"""
    calls = []

    def take(svc_, arm, t, dest, drop, obstacles, speed, mode, grip=None, **k):
        calls.append(mode)
        e = pp.carry_error(f"[{arm}] 搬运路径：测试：顶抓的释放位不可达；未抓取，机械臂停在预抓取位", "top") if mode != "side" else \
            pp.PlanError(f"[{arm}] 测试：侧抓也不通过；未抓取")
        e.skip_ok, e.kind = True, "plan"
        raise e

    monkeypatch.setattr(pp, "take", take)
    world, objects, containers = make_world(svc, monkeypatch, {"tall": (-0.46, -0.10)}, {"near_box": ((-0.28, -0.28), SMALL)},
                                            sizes={"tall": (0.06, 0.06, 0.16)})
    res = pp.run(svc, objects + containers, [{"pick": "tall", "place_in": "near_box"}], execute=True)
    ev = [e for o_ in svc.rec.run["objects"].values() for e in o_["events"] if e["kind"] == "side_fallback"]
    print("调用：", calls, "失败：", [(f["name"], f["error"][:240]) for f in res["failed"]], "事件：", len(ev))
    assert calls[:2] == [calls[0], "side"] and calls[0] != "side", calls
    assert ev and "测试：顶抓的释放位不可达" in ev[0]["reason"], ev
    assert res["completed"] == [] and res["failed"] and res["failed"][0]["kind"] == "plan", res["failed"]
    err = res["failed"][0]["error"]
    assert "测试：侧抓也不通过" in err and "此前顶部下抓" in err and "测试：顶抓的释放位不可达" in err, err

    calls.clear()                                                               # 矮物体：不改用侧抓，照常记为规划失败
    world, objects, containers = make_world(svc, monkeypatch, {"low": (-0.46, -0.10)}, {"near_box": ((-0.28, -0.28), SMALL)},
                                            sizes={"low": (0.06, 0.04, 0.03)})
    res = pp.run(svc, objects + containers, [{"pick": "low", "place_in": "near_box"}], execute=True)
    assert calls and "side" not in calls and res["completed"] == [] and res["failed"][0]["kind"] == "plan", (calls, res["failed"])


def test_regression_thin_object_is_not_grasped_by_its_upper_edge(svc, monkeypatch):  # noqa: F811
    """回归（2026-11-19 实机）：小遥控器（12 × 3.6 × 0.9 cm）在 (−0.48, 0.02) 处时，修复前（5b39c3c）的姿态搜索选 −15° 倾斜下抓，TCP 按
    tilt_floor 抬到离桌面 7.6 mm（与实机相同），两指与侧面只重叠约 2 mm（要求 4.5 mm），闭合后滑脱；换姿态重试时 TCP 6.7 mm、重叠 3 mm，
    再次滑脱。独立夹取判定按实际 TCP 位姿与手指几何计算重叠（不用程序的 tip_overlap），在修复前的代码上判为两次都没夹到；修复后
    （poses.tip_overlap）选接近竖直的姿态（−5°），指尖降到桌面，每次闭合都夹到。"""
    world, objects, containers = make_world(svc, monkeypatch, {"thin": (-0.48, 0.02)}, {"near_box": ((-0.28, -0.28), SMALL)},
                                            sizes={"thin": (0.12, 0.036, 0.009)})
    res = svc.cmd_do({"objects": objects + containers, "tasks": [{"pick": "thin", "place_in": "near_box"}]}, execute=True)
    closes = [g for g in world.judge.grasps if g["name"] == "thin"]
    print("闭合：", [(g["grasped"], round(g["tcp_h"] * 1e3, 1), [round(x * 1e3, 1) for x in g["overlap"]], g["why"][:60]) for g in closes])
    assert closes and all(g["grasped"] for g in closes), [g["why"] for g in closes]     # 每次闭合都从两侧夹住（没有夹住上沿后滑脱）
    assert res["error"] is None and res["completed"] == ["thin"], (res["failed"], res["error"])
    world.assert_clean()


def test_object_already_inside_the_tray_occupies_its_slot(svc, monkeypatch):  # noqa: F811
    """plan 中 inside 写托盘 name 的物体（任务开始时已在带模型托盘里）：由程序按 point 判断它在哪个格（头部视线与各高度水平面的交点
    落在哪个格的开口内最多），占用该格，占地取该格的开口、顶端 = 该格沿口 + 高出沿口的上限；不按头部粗定位的大框登记。统一分配不再
    使用该格；执行时作为“已放入”的障碍物参与路径检查。height_cm 为 [0, 0]（不高出沿口）时只标记占用。"""
    cal = svc.calib
    n = cal.table_n[ARM]
    world, objects, containers = make_world(svc, monkeypatch, {"b": (-0.50, -0.18)}, {}, tray=((-0.44, 0.22), 0.0))
    s3 = next(s_ for s_ in world.tray["slots"] if s_["id"] == 3)
    s7 = next(s_ for s_ in world.tray["slots"] if s_["id"] == 7)
    f3 = np.asarray(s3["centre"], float) - cal.height_of(ARM, np.asarray(s3["centre"], float)) * n
    f7 = np.asarray(s7["centre"], float) - cal.height_of(ARM, np.asarray(s7["centre"], float)) * n
    # x：立在格 3 里的细长物体（3 × 3 × 17 cm，底在内底上，顶端高出沿口约 6 cm）；y：平放在格 7 内底上的薄物体（不高出沿口）
    for k, foot, dims in (("x", f3 + s3["floor_h"] * n, (0.03, 0.03, 0.17)), ("y", f7 + s7["floor_h"] * n, (0.10, 0.03, 0.02))):
        world.items[k] = {"pts": box(cal, foot, dims[0], dims[1], dims[2], 0.0)[0], "text": f"obj {k}", "foot": foot, "fixed": True}
        world.visible[k] = True
    x = {"name": "x", "text": "obj x", "inside": "tray", "height_cm": [4, 7],
         "point": [float(v) for v in np.rint(cal.project_head(ARM, [f3 + (s3["rim_h"] + 0.03) * n])[0])]}
    y = {"name": "y", "text": "obj y", "inside": "tray", "height_cm": [0, 0],
         "point": [float(v) for v in np.rint(cal.project_head(ARM, [f7 + (s7["floor_h"] + 0.02) * n])[0])]}
    plan = {"objects": objects + containers + [x, y], "tasks": [{"pick": "b", "place_in": "tray"}]}
    dry = svc.cmd_do(plan)
    assert dry["accepted"], dry
    assert dry["inside"]["x"]["slot"] == 3 and dry["inside"]["x"]["registered"] == "slot", dry["inside"]
    assert abs(dry["inside"]["x"]["top_cm"] - (s3["rim_h"] * 100 + 7)) < 0.11
    assert dry["inside"]["y"]["slot"] == 7 and dry["inside"]["y"]["registered"] == "none" and dry["inside"]["y"]["top_cm"] is None
    assert dry["containers"]["tray"]["holds"] == {"3": "x", "7": "y"} and dry["obstacles"] == ["x"], (dry["containers"], dry["obstacles"])
    assert dry["slots"]["b"]["id"] not in (3, 7), dry["slots"]
    seen, take0 = [], pp.take

    def take(*a, **k):
        seen.append([dict(o) for o in (svc.path_obstacles or [])])
        return take0(*a, **k)

    monkeypatch.setattr(pp, "take", take)
    res = svc.cmd_do(dict(plan, tasks=[{"pick": "b", "place_in": "tray", "slot": 3}]), execute=True)     # 指定已被占用的格：改用其他空格
    assert res["error"] is None and res["completed"] == ["b"], (res["failed"], res["error"])
    r = next(v for v in res["results"] if v.get("name") == "b" and v.get("released"))
    assert r["slot_id"] not in (3, 7)
    held = [o for o in seen[0] if o["name"] == "x（已放入 tray）"]
    assert len(held) == 1 and horiz(cal, np.asarray(held[0]["foot"], float) - s3["centre"]) < 1e-6, [o["name"] for o in seen[0]]
    assert abs(held[0]["length"] - s3["length"]) < 1e-9 and abs(held[0]["h_up"] - (s3["rim_h"] + 0.07 + 0.01)) < 1e-6
    assert not [o for o in seen[0] if o["name"].startswith("y")], [o["name"] for o in seen[0]]      # 不高出沿口：不登记为障碍物
    world.assert_clean()


def test_wrong_inside_slot_is_registered_with_the_voted_slot_and_does_not_reject_the_plan(svc, monkeypatch):  # noqa: F811
    """回归（2026-12-02 11:19 实机，只规划失败）：上一次任务把两个遥控器放进 1、3 号格，规划模型却给两件都写 "inside_slot": 7（实际是空格）。
    修复前第二件抛出 ValueError（“一个格只登记一件”），只放纸巾包的任务被整个拒绝。修复后：视线投票明确（过半）而写明的格 0 票时，写明的格
    与投票的格都登记；两件登记到同一个格时合并登记、写入 warnings，plan 照常接受，统一分配不使用这三个格。"""
    cal = svc.calib
    n = cal.table_n[ARM]
    world, objects, containers = make_world(svc, monkeypatch, {"b": (-0.50, -0.18)}, {}, tray=((-0.44, 0.22), 0.0))
    extra = []
    for k, sid in (("p", 1), ("q", 3)):
        s_ = next(x for x in world.tray["slots"] if x["id"] == sid)
        f_ = np.asarray(s_["centre"], float) - cal.height_of(ARM, np.asarray(s_["centre"], float)) * n
        world.items[k] = {"pts": box(cal, f_ + s_["floor_h"] * n, 0.03, 0.03, 0.15, 0.0)[0], "text": f"obj {k}", "foot": f_, "fixed": True}
        world.visible[k] = True
        extra.append({"name": k, "text": f"obj {k}", "inside": "tray", "inside_slot": 7, "height_cm": [2, 5],
                      "point": [float(v) for v in np.rint(cal.project_head(ARM, [f_ + (s_["rim_h"] + 0.02) * n])[0])]})
    dry = svc.cmd_do({"objects": objects + containers + extra, "tasks": [{"pick": "b", "place_in": "tray"}]})
    print("inside：", dry.get("inside"), "warnings：", dry.get("warnings"), "error：", dry.get("error"))
    assert dry["accepted"], dry
    assert dry["inside"]["p"]["slot"] == 7 and dry["inside"]["q"]["slot"] == 7, dry["inside"]
    assert dry["containers"]["tray"]["holds"] == {"7": "p", "1": "p", "3": "q"}, dry["containers"]["tray"]
    assert "两个格都登记" in dry["inside"]["p"]["conflict"] and "合并登记" in dry["inside"]["q"]["conflict"], dry["inside"]
    assert any(w.startswith("q：") and "同一个格 7" in w for w in dry["warnings"]), dry["warnings"]
    assert dry["slots"]["b"]["id"] not in (1, 3, 7), dry["slots"]


def test_object_found_in_another_slot_after_the_placement_is_re_registered(svc, monkeypatch):  # noqa: F811
    """放入托盘并回 home 后的核对（slot_check）：物体松开后实际在另一个格（合成世界中在 take 返回后把它移到离记录的格最远的空格、顶面与
    沿口齐平）。记录的格在放入前后的图像中没有变化、另一个空格有变化：更正占用登记，记事件 slot_mismatch，结果带 slot_actual。
    2026-11-19：细长遥控器记录在格 7、实际滑进格 2。物体留在记录的格里（落在内底上，被格壁挡住、各视角都看不到）时没有证据，不改动。"""
    cal = svc.calib
    n = cal.table_n[ARM]
    for move in (True, False):
        world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {}, tray=((-0.44, 0.22), 0.0))
        take1, moved = pp.take, {}

        def take(*a, _take=take1, _world=world, _moved=moved, _move=move, **k):
            out = _take(*a, **k)
            if _move and out.get("released"):
                it = _world.items["a"]
                s_r = next(s_ for s_ in _world.tray["slots"] if s_["id"] == out["slot_id"])
                s_j = max(_world.tray["slots"], key=lambda s_: horiz(cal, np.asarray(s_["centre"], float) - s_r["centre"]))
                _world.judge.flush()
                top = float(((np.asarray(it["pts"], float) - cal.table_p[ARM]) @ n).max())
                d = np.asarray(s_j["centre"], float) - s_r["centre"]
                d = d - (d @ n) * n + (float(s_j["rim_lo"]) - top) * n
                Td = np.eye(4)
                Td[:3, 3] = d
                it["pts"] = np.asarray(it["pts"], float) + d
                it["solid"], it["_solid_of"] = [b.moved(Td) for b in it["solid"]], it["pts"]
                it["foot"] = np.asarray(it["foot"], float) + d - (d @ n) * n
                _moved.update(recorded=out["slot_id"], actual=s_j["id"])
            return out

        monkeypatch.setattr(pp, "take", take)
        res = svc.cmd_do({"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "tray"}]}, execute=True)
        assert res["error"] is None and res["results"], (res["failed"], res["error"])
        r = next(v for v in res["results"] if v.get("name") == "a" and v.get("released"))
        ev = [e for e in svc.rec.run["objects"].get("a", {}).get("events", []) if e["kind"] in ("slot_check", "slot_mismatch")] \
            if getattr(svc.rec, "run", None) else []
        print("核对：", res.get("slot_mismatch"), [(e["kind"], e.get("state"), e.get("scores")) for e in ev])
        if move:
            mm = res.get("slot_mismatch")
            assert mm and mm[0]["name"] == "a" and mm[0]["recorded"] == moved["recorded"] and mm[0]["actual"] == moved["actual"], (mm, moved)
            assert r["slot_id"] == moved["recorded"] and r["slot_actual"] == moved["actual"] and r["slot_mismatch"]
        else:
            assert not res.get("slot_mismatch") and "slot_actual" not in r
        monkeypatch.setattr(pp, "take", take1)


def test_long_objects_whose_flat_slot_is_taken_are_planned_upright(svc, monkeypatch):  # noqa: F811
    """只规划：立起放入纳入任务开始时的统一决定。三件约 16 cm 的长物体平放都只放得进托盘最大的格 5，该格指定给了 pack。
    此前立起只在“平放放不进任何空格”时才作为候选，三件都没有分配到放置位（slots 的 id / mode 为 None，警告“放得进的空放置位所用的
    臂都到不了，或已分配给其他物体”），执行时才逐件决定，且“放入后高出沿口者排后”对它们不起作用（2026-11-20 实机：两个眼镜盒与
    电视遥控器排在最前）。现在三件各分配到一个格、方式为立起，预计高出沿口。
    2026-11-25 起（托盘的放置顺序与立起偏好）：三件中有两件分到声明了 upright_pref 的 3、4 号格，第三件在其余格（此前按浪费面积分配）；
    2026-12-01 16:03 起（用户给出格的编号与优先级 7 3 1 4 2 5 6，所用格的 order 之和排在 upright_pref 之前）三件曾分到 order 最小的
    7、3、1 号格；2026-12-01 用户确定：立起放入用声明了 upright_pref 的 1~4 号格，其中按 order 取 3 → 1 → 4 → 2，7 号窄格不是立起放入的格，
    三件分到 3、1、4 号格。2026-12-03 起顺序按阻挡代价（order.py）：pack 平放进左侧的 5 号格、不高出沿口，不阻挡任何任务，排在最前；
    3 号格（1 号格正后方）的一件先于 1 号格的一件（反过来时立起插入 3 号格的夹爪手指与本体经过 1 号格里高出沿口的物体），剩下的阻挡只有
    搬运高度的抬高（每对代价 < 0.5）。此前按格的放置顺序等级由小到大，pack（等级 5）排在最后。"""
    world, objects, containers = make_world(svc, monkeypatch, {"c1": (-0.50, -0.18), "c2": (-0.34, -0.16), "c3": (-0.30, 0.0), "pack": (-0.42, -0.05)},
                                            {}, tray=((-0.44, 0.22), 0.0),
                                            sizes={"pack": (0.14, 0.046, 0.05), "c1": (0.16, 0.058, 0.04), "c2": (0.159, 0.051, 0.035),
                                                   "c3": (0.16, 0.045, 0.02)})
    tasks = [{"pick": k, "place_in": "tray"} for k in ("c1", "c2", "c3")] + [{"pick": "pack", "place_in": "tray", "slot": 5}]
    res = pp.run(svc, objects + containers, tasks)
    print("统一决定：", {k: (v["id"], v["mode"]) for k, v in res["slots"].items()}, "顺序：", res["order"], "耗时", res["decide_s"], "s")
    assert (res["slots"]["pack"]["id"], res["slots"]["pack"]["mode"]) == (5, "flat"), res["slots"]["pack"]
    longs = ("c1", "c2", "c3")
    assert all(res["slots"][k]["mode"] == "upright" and res["slots"][k]["id"] is not None for k in longs), res["slots"]
    assert len({res["slots"][k]["id"] for k in longs}) == 3 and 5 not in {res["slots"][k]["id"] for k in longs}
    assert not any("没有分配到放置位" in w for w in res["warnings"]), res["warnings"]
    assert all(res["rise"][k]["state"] is True and res["rise"][k]["pose"] == "upright" for k in longs), res["rise"]
    assert res["rise"]["pack"]["state"] is False and not res["executed"], res["rise"]["pack"]
    assert {res["slots"][k]["id"] for k in longs} == {3, 1, 4}, res["slots"]
    at = {res["slots"][k]["id"]: k for k in longs}
    pos = res["order"].index
    assert res["order"][0] == "pack" and pos(at[3]) < pos(at[1]), (res["order"], res["slots"])
    assert all(x["cost"] < 0.5 for x in res["order_cost"]["blocked"]), res["order_cost"]


def test_arm_that_cannot_plan_the_pregrasp_is_dropped_before_execution(svc, monkeypatch):  # noqa: F811
    """只规划：选中的臂须通过与规划相同判据的预检（poses.grasp_plannable）。不通过时改选另一条抓取位有逆解的臂；都不通过时该件在
    只规划阶段进入 skipped 并带上原因，不等到执行时才失败（2026-11-20 灰色眼镜盒：只规划阶段判为右臂可达，执行时预先规划 75 s 后
    失败）。预检本身的判据见 test_coarse.test_precheck_rejects_what_the_planner_rejects；这里用替身检查选臂与跳过的处理。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {"basket": ((-0.39, 0.17), BASKET)})
    tasks = [{"pick": "a", "place_in": "basket"}, {"pick": "b", "place_in": "basket"}]
    base = pp.run(svc, objects + containers, tasks)
    assert base["arms"]["a"] is not None and not base["skipped"], base
    arm_a = base["arms"]["a"]
    other = "right" if arm_a == "left" else "left"
    real, asked = pp.grasp_plannable, []

    def stub(deny):
        def f(svc_, arm, t):
            asked.append(arm)
            return (False, "替身：预抓取位规划没有结果") if arm in deny else real(svc_, arm, t)
        return f

    monkeypatch.setattr(pp, "grasp_plannable", stub({arm_a, other}))
    res = pp.run(svc, objects + [o for o in containers], [tasks[0]])
    assert res["order"] == [] and [s_["name"] for s_ in res["skipped"]] == ["a"], res
    assert "预抓取位规划没有结果" in str(res["skipped"][0]["arms"]) and asked[0] == arm_a, (res["skipped"], asked)


def test_head_footprint_is_recomputed_with_the_measured_height(svc, monkeypatch):  # noqa: F811
    """头部粗略占地按 plan 高度中值沿视线方向腐蚀；plan 高度偏低时斜视看到的侧面留在占地中，逐维取大后覆盖了准确的闭环实测。
    2026-11-24 实机：纸巾包 13 × 9.5 × 5 cm 大面朝外立着，plan 高度 [4, 8] cm，头部占地 16.0 × 10.3 cm，88 mm 宽的 5 号格放不进
    （“没有放得进的空放置位”）；腕部相机在预抓取位实测 13.2 × 5.5 cm、高 9.5 cm。现在闭环实测可信且明显高于 h0 时按实测高度重求
    头部占地，放进 5 号格。关闭重求（FP_REHEIGHT_MIN 取极大值）时复现原来的失败。
    关闭影子检查：2026-12-01 起执行时也按影子检查测得的高度先修正 plan 的高度（apply_heights，见
    test_execution_uses_the_height_measured_by_the_shadow_check），本用例只检查闭环实测的重求。"""
    import shadow as sh_
    monkeypatch.setattr(sh_, "ENABLED", False)

    def setup():
        world, objects, containers = make_world(svc, monkeypatch, {"pack": (-0.42, -0.08)}, {}, tray=((-0.44, 0.22), 0.0),
                                                sizes={"pack": (0.05, 0.13, 0.095)})   # 长边横向、5 cm 的一边沿视线方向（同实机）
        for o in objects:
            if o["name"] == "pack":
                o["height_cm"] = [4, 8]          # 合成世界不模拟软物体的变形，这里按硬物体夹取
        return world, objects + containers, [{"pick": "pack", "place_in": "tray", "slot": 5}]

    def head_fp_cm():
        return [round(float(x) * 100, 1) for x in (svc.rec.run["objects"]["pack"]["info"]["fp"]["length"],
                                                    svc.rec.run["objects"]["pack"]["info"]["fp"]["width"])]

    monkeypatch.setattr(pp, "FP_REHEIGHT_MIN", 1.0)
    world, objs, tasks = setup()
    res0 = pp.run(svc, objs, tasks, execute=True)
    print("不重求：头部占地", head_fp_cm(), "结果", res0["completed"], [f["error"][:80] for f in res0["failed"]])
    monkeypatch.setattr(pp, "FP_REHEIGHT_MIN", 0.01)
    world, objs, tasks = setup()
    res = pp.run(svc, objs, tasks, execute=True)
    ev = [e for e in svc.rec.run["objects"]["pack"]["events"] if e["kind"] in ("head_fp_remeasured", "slot")]
    print("重求：", ev)
    assert res0["completed"] == [] and "没有放得进的空放置位" in res0["failed"][0]["error"], res0["failed"]
    assert res["error"] is None and res["completed"] == ["pack"], (res["failed"], res["error"])
    re_ = next(e for e in ev if e["kind"] == "head_fp_remeasured")
    assert re_["after_cm"][1] < 7.0 < re_["before_cm"][1], re_
    rel = next(r for r in res["results"] if r.get("released"))
    assert rel["slot_id"] == 5, rel["slot_id"]
    world.assert_clean()


def test_slot_assignment_uses_the_height_measured_by_the_shadow_check(svc, monkeypatch):  # noqa: F811
    """只规划：任务开始时的选格分配按影子检查测得的高度（置信度 high、比 plan 中值高出 FP_REHEIGHT_MIN 以上）重求头部占地。
    2026-11-24 任务 192459：纸巾包立着（高 9.5 cm），plan 高度 [4, 8] cm，头部占地 16.0 × 10.3 cm，分配为 tentative；影子检查测得 8.5 cm。
    关闭重求（FP_REHEIGHT_MIN 取极大值）时复现 tentative 的分配。"""
    import shadow as sh_
    monkeypatch.setattr(sh_, "ENABLED", True)

    def plan_once():
        world, objects, containers = make_world(svc, monkeypatch, {"pack": (-0.42, -0.08)}, {}, tray=((-0.44, 0.22), 0.0),
                                                sizes={"pack": (0.05, 0.13, 0.095)})
        for o in objects:
            if o["name"] == "pack":
                o["height_cm"] = [4, 8]
        return pp.run(svc, objects + containers, [{"pick": "pack", "place_in": "tray", "slot": 5}])

    monkeypatch.setattr(pp, "FP_REHEIGHT_MIN", 1.0)
    res0 = plan_once()
    monkeypatch.setattr(pp, "FP_REHEIGHT_MIN", 0.01)
    res = plan_once()
    print("不重求：", res0["slots"]["pack"], "\n重求：", res["slots"]["pack"], "\n影子检查：", res["checks"]["pack"]["height"])
    assert res["checks"]["pack"]["height"]["confidence"] == "high", res["checks"]["pack"]["height"]
    assert res0["slots"]["pack"]["tentative"] and "size_height_cm" not in res0["slots"]["pack"], res0["slots"]["pack"]
    s_ = res["slots"]["pack"]
    assert s_["id"] == 5 and s_["mode"] == "flat" and not s_["tentative"] and s_["size_height_cm"] > 8.0, s_
    assert s_["size_cm"][1] < res0["slots"]["pack"]["size_cm"][1] - 2.0, (s_["size_cm"], res0["slots"]["pack"]["size_cm"])


def test_execution_uses_the_height_measured_by_the_shadow_check(svc, monkeypatch):  # noqa: F811
    """执行（execute=True）同样按影子检查测得的高度修正 plan 的高度（apply_heights）。2026-12-01 实机：纸巾包立着（占地 13 × 5 cm、高 9.5 cm），
    plan 高度 [4, 6] cm；影子检查当时挪到任务结束之后，腕部闭环跟踪又不可信（不按实测重求头部占地），按 5 cm 腐蚀的头部占地 16.5 × 10.6 cm
    判为平放放不进 5 号格而被立起；抓取高度按 5 cm 定，指尖下到桌面，夹爪本体低于纸巾包顶面约 2 cm。
    合成场景：闭环实测的重求替换为不重求（head_fp_measured 返回 None，同闭环不可信）。修正后平放进 5 号格，抓取高度按修正后的高度定；
    关闭影子检查时不能平放进 5 号格（复现原来的问题）。"""
    import shadow as sh_
    monkeypatch.setattr(pp, "head_fp_measured", lambda *a, **k: None)

    def run_once():
        world, objects, containers = make_world(svc, monkeypatch, {"pack": (-0.42, -0.08)}, {}, tray=((-0.44, 0.22), 0.0),
                                                sizes={"pack": (0.05, 0.13, 0.095)})
        for o in objects:
            if o["name"] == "pack":
                o["height_cm"] = [4, 6]
        return world, pp.run(svc, objects + containers, [{"pick": "pack", "place_in": "tray", "slot": 5}], execute=True)

    monkeypatch.setattr(sh_, "ENABLED", False)
    _, res0 = run_once()
    monkeypatch.setattr(sh_, "ENABLED", True)
    world, res = run_once()
    rel0 = next((r for r in res0["results"] if r.get("released")), {})
    rel = next((r for r in res["results"] if r.get("released")), {})
    print("不修正：", res0["completed"], rel0.get("slot_id"), rel0.get("upright"), [f["error"][:100] for f in res0["failed"]],
          "\n修正：", res["completed"], rel.get("slot_id"), rel.get("upright"), rel.get("grasp_height"), [w for w in res["warnings"] if "修正为" in w])
    assert not (rel0.get("slot_id") == 5 and not rel0.get("upright")), rel0
    assert res["error"] is None and res["completed"] == ["pack"] and rel["slot_id"] == 5 and not rel["upright"], (res["failed"], rel)
    assert any("pack" in w and "按影子检查测得" in w for w in res["warnings"]), res["warnings"]
    assert rel["grasp_height"] > 0.03, rel["grasp_height"]                     # 按修正后的高度（约 9 cm）定，不再下到桌面
    world.assert_clean()


def test_direct_path_check_runs_against_the_robot_utils_collision_model(svc):  # noqa: F811
    """F1：规划阶段的 robot_utils 直接路径检查（motion.ru_direct_reason）在合成环境中可用：home → home 通过；与执行时 plan_joint_path 判断
    “直接路径是否可行”的检查一致（同一条路径：前者通过时后者不绕行）。"""
    import motion as mo
    a_ = svc.arm(ARM)
    q_home = np.asarray(a_.settings.home_joints, float)[:7]
    q2 = q_home + np.radians([10.0, 5.0, 0.0, -5.0, 0.0, 5.0, 0.0])
    r_ = mo.ru_direct_reason(svc, ARM, q_home, q2)
    print("ru_direct_reason：", r_, "collision：", getattr(a_, "_collision", None) is not None)
    assert mo.ru_direct_reason(svc, ARM, q_home, q_home) is None
    if r_ is None and hasattr(a_, "plan_joint_path"):
        assert len(np.atleast_2d(a_.plan_joint_path(joints7=q2))) == 1           # 直接路径可行：不绕行


def test_lift_blocked_by_the_robot_utils_check_is_planned_with_a_pre_lift_point(svc, monkeypatch):  # noqa: F811
    """F1：抓取位 → 抬起位一段的直接路径不满足 robot_utils 的安全距离时（执行时会改走随机绕行路径），规划阶段就不采用，改为先竖直上移
    （提升位，poses.escape_options）再去抬起位；执行时按该序列运动，放入。2026-11-24 实机任务 220418：细长遥控器紧贴托盘左前角，夹起后抬起段
    改走绕行路径、腕部相机经过托盘，放回松开。合成场景：用替身检查拒绝“从抓取位出发、一段升高 8 cm 以上”的夹持段（模拟抬起途中整条臂靠近抓取位附近的固定物）。"""
    import poses as ps_
    cal = svc.calib
    n = cal.table_n[ARM]
    rejected, low = [], [1.0]

    def fake(svc_, arm, q0, q1, obstacles=None, **k):
        a_ = svc_.arm(arm)
        t0, t1 = cal.tcp_of(arm, a_.fk_pose(q0)), cal.tcp_of(arm, a_.fk_pose(q1))
        d = t1 - t0
        h0 = float(cal.height_of(arm, t0))
        low[0] = min(low[0], h0)                                                # 夹持段起点的最低者：抓取位
        if h0 <= low[0] + 0.01 and float(cal.height_of(arm, t1)) - h0 > 0.08:
            rejected.append(round(float(cal.height_of(arm, t1)), 3))
            return "测试：抓取位附近的固定物"
        return None

    monkeypatch.setattr(ps_, "ru_direct_reason", fake)
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {}, tray=((-0.44, 0.22), 0.0))
    res = pp.run(svc, objects + containers, [{"pick": "a", "place_in": "tray"}], execute=True)
    ev = [e for o_ in svc.rec.run["objects"].values() for e in o_["events"] if e["kind"] == "release_pose"]
    print("拒绝的段：", len(rejected), "释放：", [e["label"][:80] for e in ev], "失败：", [f["error"][:200] for f in res["failed"]])
    assert rejected, "替身检查没有被调用"
    assert res["error"] is None and res["completed"] == ["a"], (res["failed"], res["error"])
    assert ev and "提升位" in ev[-1]["label"], ev
    world.assert_clean()


def test_top_grasp_without_any_tracked_frame_falls_back_to_a_side_grasp(svc, monkeypatch):  # noqa: F811
    """F2：顶部下抓的闭环跟踪启动了却一帧也没有跟上（frame_stats 只有 untracked）时，不按头部粗估计下探，按顶抓不通过处理，回 home 改用侧向抓取
    （UNTRACKED_TO_SIDE）。2026-11-24 实机任务 220418：透明水瓶 11 帧都没有跟上，按粗估计下探，中心偏 3 cm 没有夹到并把瓶子推动；随后侧抓正常。
    合成场景：替身把顶抓接近的结果改为 11 帧未跟上；侧抓时抛出规划失败（合成世界的夹取判定不支持侧抓）。检查：顶抓没有下探（没有“下探”
    阶段的运动）、记事件 servo_untracked 与 side_fallback、紧接着以 mode="side" 调用。矮物体（低于 SIDE_MIN_H）照原做法按粗估计抓取。"""
    import approach as ap_
    run0, take0, calls, phases = ap_.run, pp.take, [], []

    def run_(svc_, arm, t, **k):
        r = run0(svc_, arm, t, **k)
        if k.get("mode", "top") in ("top", "auto") and k.get("execute"):
            r = dict(r, frame_stats={"untracked": 11}, trusted=False)
        return r

    def take(svc_, arm, t, dest, drop, obstacles, speed, mode, grip=None, **k):
        calls.append(mode)
        if mode == "side":
            e = pp.PlanError(f"[{arm}] 测试：侧抓不通过；未抓取")
            e.skip_ok, e.kind = True, "plan"
            raise e
        return take0(svc_, arm, t, dest, drop, obstacles, speed, mode, grip, **k)

    import approach
    monkeypatch.setattr(approach, "run", run_)
    monkeypatch.setattr(pp, "take", take)
    mp0 = pp.motion_phase
    monkeypatch.setattr(pp, "motion_phase", lambda svc_, ph: (phases.append(ph), mp0(svc_, ph))[1])
    monkeypatch.setattr(pp, "RETRY_NOW", False)
    world, objects, containers = make_world(svc, monkeypatch, {"tall": (-0.46, -0.10)}, {"near_box": ((-0.28, -0.28), SMALL)},
                                            sizes={"tall": (0.06, 0.06, 0.16)})
    res = pp.run(svc, objects + containers, [{"pick": "tall", "place_in": "near_box"}], execute=True)
    evs = [e["kind"] for o_ in svc.rec.run["objects"].values() for e in o_["events"]]
    print("调用：", calls, "阶段：", phases, "事件：", [k for k in evs if k in ("servo_untracked", "side_fallback")])
    assert calls[:2] == ["auto", "side"] or (calls[0] != "side" and calls[1] == "side"), calls
    assert "servo_untracked" in evs and "side_fallback" in evs, evs
    assert "下探" not in phases, phases

    calls.clear()                                                               # 矮物体：照原做法按粗估计下探
    phases.clear()
    world, objects, containers = make_world(svc, monkeypatch, {"low": (-0.46, -0.10)}, {"near_box": ((-0.28, -0.28), SMALL)},
                                            sizes={"low": (0.07, 0.03, 0.03)})
    res = pp.run(svc, objects + containers, [{"pick": "low", "place_in": "near_box"}], execute=True)
    assert "side" not in calls and "下探" in phases, (calls, phases)


def test_untrusted_side_approach_switches_to_a_top_grasp_only_when_the_top_sequence_is_feasible(svc, monkeypatch):  # noqa: F811
    """SIDE_TO_TOP：放进格、plan 没有指定抓取方式的物体，侧向接近的闭环跟踪不可信时，先按头部粗估计检查从 home 顶部下抓的整个序列；可行才
    退回、回 home 改用顶部下抓（按求得的规划重新接近），不可行时照常侧抓（侧抓的可达范围更大）。2026-11-25 实机任务 222143：透明水瓶侧向
    接近末段 14 帧都被截断，按粗估计夹取，放进 6 号圆格后斜倒在沿口上。
    合成世界的夹取判定不支持侧抓：替身把第一次接近（auto）的结果标为侧向、不可信（机械臂实际停在顶抓的预抓取位）。三种情形：
      1. 顶抓可行：记事件 side_untrusted_top（top_ok）与 side_to_top，接着以 mode="top" 调用、沿用求得的接近规划（plan_reused），放入成功；
      2. 顶抓不可行（替身让 plan_with_carry 求不出接近路径）：不改用顶抓，_take 照常往下（替身在夹持宽度一步抛出规划失败以结束这一件）；
      3. 改用顶抓后按实测仍不通过（顶抓时抛出 carry_error）：回 home 改回侧向抓取（side_fallback，after_top_switch）。"""
    import approach as ap_
    run0, take0, plan0, gp0 = ap_.run, pp.take, pp.plan_with_carry, pp.grasp_params
    calls, n_app = [], [0]

    def run_(svc_, arm, t, **k):
        r = run0(svc_, arm, t, **k)
        if k.get("execute") and k.get("pregrasp", True):
            n_app[0] += 1
            if n_app[0] == 1:
                r = dict(r, mode="side", trusted=False)
        return r

    def take(svc_, arm, t, dest, drop, obstacles, speed, mode, grip=None, **k):
        calls.append(mode)
        if mode == "top" and fail_top[0]:
            e = pp.carry_error(f"[{arm}] 搬运路径：测试：顶抓按实测不通过；未抓取，机械臂停在预抓取位", "top")
            e.skip_ok, e.kind = True, "plan"
            raise e
        if mode == "side":
            e = pp.PlanError(f"[{arm}] 测试：侧抓；未抓取")
            e.skip_ok, e.kind = True, "plan"
            raise e
        return take0(svc_, arm, t, dest, drop, obstacles, speed, mode, grip, **k)

    def gp_stop(*a, **k):
        raise pp.PlanError("测试：已越过顶抓检查，照常侧抓")

    fail_top = [False]
    monkeypatch.setattr(ap_, "run", run_)
    monkeypatch.setattr(pp, "take", take)
    monkeypatch.setattr(pp, "RETRY_NOW", False)
    sizes = {"a": (0.07, 0.03, 0.06)}

    def scene():
        calls.clear()
        n_app[0] = 0
        world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {}, tray=((-0.44, 0.22), 0.0), sizes=sizes)
        left_arm_only(monkeypatch)
        res = pp.run(svc, objects + containers, [{"pick": "a", "place_in": "tray"}], execute=True)
        evs = [e for o_ in svc.rec.run["objects"].values() for e in o_["events"]]
        return world, res, {k_: [e for e in evs if e["kind"] == k_] for k_ in ("side_untrusted_top", "side_to_top", "side_fallback", "plan_reused")}

    world, res, ev = scene()                                                    # 1. 顶抓可行：改用顶抓并放入
    print("1 调用：", calls, "检查：", ev["side_untrusted_top"], "失败：", [f["error"][:200] for f in res["failed"]])
    assert ev["side_untrusted_top"] and ev["side_untrusted_top"][0]["top_ok"], ev
    assert ev["side_to_top"] and not ev["side_fallback"] and calls[:2] == ["auto", "top"], (calls, ev)
    assert ev["plan_reused"], "改用顶抓时没有沿用求得的接近规划"
    assert res["error"] is None and res["completed"] == ["a"], (res["failed"], res["error"])
    world.assert_clean()

    monkeypatch.setattr(pp, "plan_with_carry", lambda *a, **k: {"q0": None, "pg": None, "why": {"top": "测试：顶抓不可达"}, "start": None, "seconds": 0.0})
    monkeypatch.setattr(pp, "grasp_params", gp_stop)
    world, res, ev = scene()                                                    # 2. 顶抓不可行：照常侧抓
    print("2 调用：", calls, "检查：", ev["side_untrusted_top"], "失败：", [f["error"][:200] for f in res["failed"]])
    assert ev["side_untrusted_top"] and not ev["side_untrusted_top"][0]["top_ok"], ev
    assert "测试：顶抓不可达" in ev["side_untrusted_top"][0]["reason"], ev
    assert not ev["side_to_top"] and "top" not in calls, (calls, ev)
    assert res["failed"] and "测试：已越过顶抓检查" in res["failed"][0]["error"], res["failed"]

    monkeypatch.setattr(pp, "plan_with_carry", plan0)
    monkeypatch.setattr(pp, "grasp_params", gp0)
    fail_top[0] = True
    world, res, ev = scene()                                                    # 3. 改用顶抓后仍不通过：改回侧抓
    print("3 调用：", calls, "事件：", ev["side_fallback"], "失败：", [f["error"][:200] for f in res["failed"]])
    assert calls[:3] == ["auto", "top", "side"], calls
    assert ev["side_to_top"] and ev["side_fallback"] and ev["side_fallback"][0]["after_top_switch"], ev
    assert "测试：顶抓按实测不通过" in ev["side_fallback"][0]["reason"], ev
    assert res["failed"] and "测试：侧抓" in res["failed"][0]["error"] and "此前顶部下抓" in res["failed"][0]["error"], res["failed"]


def test_fragment_estimate_of_a_long_object_is_placed_upright_by_the_head_long_axis(svc, monkeypatch):  # noqa: F811
    """闭环估计只看到长物体的一部分（2026-12-01 14:09 实机，任务 140954 第 2 次：灰色眼镜盒 161 × 62 × 33 mm，头部占地 15.2 × 5.9 cm；
    闭环估计 5.0 × 4.4 cm、不可信，长边与开合方向只差 13.6°（真实长边与开合方向垂直），接近途中在抓取点处沿这一部分的长边测得 4.9 cm）。
    改前 _take 按它判为圆形，立起放入时悬挂方向按估计的长边求得接近开合方向，poses.keep_R 不给姿态、落定模型允许的倾角为 0°，
    各格都没有释放姿态（transfer_path_infeasible）。改后长边方向、尺寸与是否按圆形计改按头部占地（pickplace.head_estimate），
    沿这一部分测得的宽度不采用，立起放进托盘。替身按实机记录改写每次顶部下抓接近的结果。"""
    import approach as ap_
    run0 = ap_.run

    def run_(svc_, arm, t, **k):
        r = run0(svc_, arm, t, **k)
        if k.get("execute") and k.get("pregrasp", True) and r.get("mode") == "top" and r.get("estimate") is not None:
            n_ = svc_.calib.table_n[arm]
            c_ = np.asarray(r["R"], float)[:, 2] - (np.asarray(r["R"], float)[:, 2] @ n_) * n_
            c_ /= np.linalg.norm(c_)
            th = np.radians(13.6)
            ax_ = np.cos(th) * c_ + np.sin(th) * np.cross(n_, c_)               # 与开合方向只差 13.6° 的“长边”
            r = dict(r, estimate=dict(r["estimate"], length=0.050, width=0.044, axis=ax_), trusted=False, final_rect=None,
                     site_meas={"width": 0.049, "axis": ax_, "src": "local"})
        return r

    monkeypatch.setattr(ap_, "run", run_)
    world, objects, containers = make_world(svc, monkeypatch, {"glasses": (-0.42, -0.05)}, {}, tray=((-0.44, 0.22), 0.0),
                                            sizes={"glasses": (0.161, 0.062, 0.033)})
    res = pp.run(svc, objects + containers, [{"pick": "glasses", "place_in": "tray", "upright": True}], execute=True)
    evs = [e for o_ in svc.rec.run["objects"].values() for e in o_["events"]]
    slot_ev = [e for e in evs if e["kind"] == "slot"]
    gw = [e for e in evs if e["kind"] == "grip_width"]
    print("选格：", [(e["id"], e["upright"], e["size_cm"], e["size_src"]) for e in slot_ev], "测宽：", [(e["w_cm"], e["src"]) for e in gw],
          "失败：", [f["error"][:200] for f in res["failed"]])
    assert res["error"] is None and res["completed"] == ["glasses"], (res["failed"], res["error"])
    assert any(e["kind"] == "head_axis" for e in evs)
    assert slot_ev and slot_ev[-1]["upright"] and slot_ev[-1]["size_cm"][0] > 0.14 * 100, slot_ev
    assert gw and gw[-1]["w_cm"] >= 5.5, gw                                       # 不按沿那一部分测得的 4.9 cm
    world.assert_clean()


def test_placed_flat_height_ignores_an_untrusted_estimate():
    """F3：平放放进格的物体登记的竖直尺寸：闭环估计不可信时只按 plan 中值（2026-11-24 任务 220418：纸巾包立着高 9.5 cm，不可信的估计 12 cm，
    plan [8.5, 11] cm）；可信时取两者中较大者（透明水瓶的估计偏低，由 plan 中值补足）；没有 plan 范围时仍用估计。"""
    e = {"height": 0.12, "height_upper": 0.135}
    assert abs(pp.placed_flat_vert(e, False, (0.085, 0.11)) - 0.0975) < 1e-9
    assert abs(pp.placed_flat_vert(e, True, (0.085, 0.11)) - 0.12) < 1e-9
    assert abs(pp.placed_flat_vert(e, False, None) - 0.12) < 1e-9


def test_protruding_object_is_registered_at_the_measured_height(svc, monkeypatch):  # noqa: F811
    """F3：放入后的图像核对判为伸出沿口、且多视角测到物体表面（重合度不低于 TOP_IMG_SCORE）时，登记的顶端降为“沿口 + 测得的伸出高度 +
    TOP_IMG_MARGIN”（不高于原登记值）。2026-11-24 实机任务 220418：灰色眼镜盒斜靠在 3 号格，落定模型登记 18.0 cm，图像测得伸出沿口 1.4 cm
    （重合度 0.78）。重合度低的测量不采用（同次电视遥控器 0.52）。合成场景同 test_upright_object_is_checked_against_the_rim_at_the_next_home：
    替身把图像核对替换为“伸出、表面高出沿口若干厘米”。
    2026-11-25 起按落定模型的候选状态核对（settle.candidates / choose，事件的 decided）：
      重合度 0.78、测得 1.4 cm（"measured"）：登记不低于物体在该格内几何上的最低顶端（事件的 top_min_cm：18 cm 的遥控器在 3 号格里斜躺时
      朝下一面的上端约 15.7 cm，高于“沿口 + 1.4 + 2.5 cm”= 14.0 cm；此前登记 14.0 cm，低于物体实际可能的最低位置）；
      重合度 0.52、测得 1.4 cm（"kept"）：比斜躺的下界低 2 cm 以上，测量低估，保持原登记；
      重合度 0.45、测得 5.0 cm（"slid"）：与“滑倒后斜躺”的状态相符，降到该状态的顶端上界，占地为整个开口（重合度门限不适用于这一分支）。"""
    cs0 = opening.cavity_state
    for score, top_img, decided in ((0.78, 0.014, "measured"), (0.52, 0.014, "kept"), (0.45, 0.05, "slid")):
        def cs(*a, score=score, top_img=top_img, **k):
            st = cs0(*a, **k)
            return dict(st, surface={"views": ["head", "left_wrist", "right_wrist"], "score": score, "top": top_img})

        monkeypatch.setattr(opening, "cavity_state", cs)
        monkeypatch.setattr(opening, "protrude", lambda *a, **k: {"protrude": "yes", "basis": "image", "top_min": None, "why": "测试：伸出"})
        world, objects, containers = make_world(svc, monkeypatch, {"remote": (-0.42, -0.05), "b": (-0.30, -0.10)}, {}, tray=((-0.40, 0.15), 0.0),
                                                sizes={"remote": (0.18, 0.03, 0.025), "b": (0.07, 0.03, 0.04)})
        pp.run(svc, objects + containers, [{"pick": "remote", "place_in": "tray", "slot": 3}, {"pick": "b", "place_in": "tray", "slot": 7}],
               before=[["remote", "b"]], execute=True)
        ev = [e for o_ in svc.rec.run["objects"].values() for e in o_["events"] if e["kind"] == "slot_top_check"]
        print("重合度", score, "核对：", [(e["name"], e["top_before_cm"], e["top_cm"], e["rim_cm"], e["decided"], e["top_min_cm"], e["picked"]) for e in ev])
        assert len(ev) == 1, ev
        e = ev[0]
        assert e["decided"] == decided and 15.0 < e["top_min_cm"] < 16.5, e
        if decided == "measured":
            assert abs(e["top_cm"] - max(round(e["rim_cm"] + 1.4 + pp.TOP_IMG_MARGIN * 100, 1), e["top_min_cm"])) <= 0.11 and e["top_cm"] < e["top_before_cm"], e
        elif decided == "slid":
            assert e["picked"] is not None and abs(e["top_cm"] - e["picked"]["top_cm"]) <= 0.11 and e["top_min_cm"] <= e["top_cm"] < e["top_before_cm"] - 1.0, e
            assert e["rim_cm"] + 5.0 <= e["top_cm"] + 0.11                                   # 不低于测得值
        else:
            assert e["top_cm"] == e["top_before_cm"] and e["picked"] is None, e


def test_missed_object_is_retried_right_away(svc, monkeypatch):  # noqa: F811
    """F4：没有夹到的物体立即重试一次（归位、重新拍摄后接着抓它），不排到其余物体之后（RETRY_NOW）。2026-11-24 实机任务 220418：水瓶没有夹到、
    细长遥控器搬运被拒放回，重试排在其余 4 件之后，托盘里已放入的物体挡住了两件的放入。合成场景：a 第一次 take 返回没有夹到。"""
    order, take0, first = [], pp.take, {"a": True}

    def take(svc_, arm, t, dest, drop, obstacles, speed, mode, grip=None, **k):
        nm = next((o["name"] for o in objects if np.allclose(np.asarray(o["point"], float), np.asarray(t.get("point", o["point"]), float))), None)
        out = take0(svc_, arm, t, dest, drop, obstacles, speed, mode, grip, **k) if not (nm == "a" and first.pop("a", False)) else \
            {"arm": arm, "mode": mode, "grasped": False, "released": False, "force_n": 0.1, "width_closed_m": 0.05}
        return out

    monkeypatch.setattr(pp, "take", take)
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18), "c": (-0.34, -0.16)}, {},
                                            tray=((-0.44, 0.22), 0.0))
    res = pp.run(svc, objects + containers, [{"pick": k, "place_in": "tray"} for k in ("a", "b", "c")], before=[["a", "b"], ["a", "c"]],
                 execute=True)
    seq = [str(o_.get("key")) for o_ in svc.rec.run["objects"].values()]
    print("顺序：", seq, "完成：", res["completed"], "失败：", [(f["name"], f["error"][:80]) for f in res["failed"]])
    assert seq[:2] == ["a", "a#2"], seq
    assert sorted(res["completed"]) == ["a", "b", "c"], (res["completed"], res["failed"])


def _near_foot(svc, world, name: str):  # noqa: F811
    """判断函数 (臂, 抓取点) → 抓取点是否在合成物体 name 的占地中心 5 cm 以内（各臂基座系；替换规划函数时按抓取点区分物体）。"""
    cal = svc.calib
    f0 = np.asarray(world.items[name]["foot"], float)

    def near(arm, c) -> bool:
        n_ = cal.table_n[arm]
        f_ = f0 if arm == ARM else np.asarray(cal.to_arm(ARM, arm, [f0])[0], float)
        d = np.asarray(c, float) - f_
        return float(np.linalg.norm(d - (d @ n_) * n_)) < 0.05

    return near


def _place_fail(msg: str) -> dict:
    """替换 carry_seq 时的“释放 / 下放段不通过”结果（poses.carry_seq 的格式，fail_seg 为 "place"）。"""
    return {"poses": None, "carry": 0.3, "drop": None, "over": [], "hang": None, "fail_seg": "place", "err": msg}


def _fix_order(monkeypatch, names):
    """按 names 的顺序固定排序（难度依次加 100），不用 before：带 before 约束的物体不允许先做别的件（pickplace.run 的 defer_ok）。"""
    diff0 = pp.difficulty

    def difficulty(svc_, arm, name, t, others):
        d = diff0(svc_, arm, name, t, others)
        return dict(d, score=d["score"] + 100.0 * names.index(name)) if name in names else d

    monkeypatch.setattr(pp, "difficulty", difficulty)


def test_plan_timeout_on_the_first_attempt_defers_the_object_and_retries_with_the_full_budget(svc, monkeypatch):  # noqa: F811
    """PLAN_FIRST_S：第一次尝试时预抓取位的规划超过 15 s 仍无可行解（实机 11-20 至 11-24：超过 15 s 的 5 次中 4 次最终不可行）时停止规划、
    不抓取，按规划失败跳过（事件 plan_deferred），不改用侧向抓取、不立即重试；先做其余物体，之后用完整预算 PLAN_BUDGET_S 重试一次。
    合成场景：a（高 7 cm，侧抓的高度条件成立）第一次 take 期间每次搬运序列检查耗时 4 s 且在释放 / 下放段不通过（替换 carry_seq），
    重试（记录 "a#2"）时恢复真实检查。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {}, tray=((-0.44, 0.22), 0.0),
                                            sizes={"a": (0.07, 0.03, 0.07)})
    left_arm_only(monkeypatch)
    carry0, calls = pp.carry_seq, []

    def carry_seq(svc_, arm, c, R, h_g, dest, drop, obstacles=(), **k):
        if svc_ is svc and getattr(svc.rec, "cur", None) == "a":       # a 的第一次尝试（主线程中的规划）
            calls.append(k.get("slot"))
            time.sleep(4.0)
            return _place_fail("测试：释放位 → 下放位不通过")
        return carry0(svc_, arm, c, R, h_g, dest, drop, obstacles, **k)

    monkeypatch.setattr(pp, "carry_seq", carry_seq)
    _fix_order(monkeypatch, ["a", "b"])
    res = pp.run(svc, objects + containers, [{"pick": k, "place_in": "tray"} for k in ("a", "b")], execute=True)
    ev = {k_: list(o_["events"]) for k_, o_ in svc.rec.run["objects"].items()}
    pt = {k_: [e for e in v if e["kind"] == "plan_time"] for k_, v in ev.items()}
    print("顺序：", list(ev), "规划耗时：", {k_: [(e["seconds"], e["budget_s"], e["ok"]) for e in v] for k_, v in pt.items()},
          "a 的检查次数：", len(calls), "完成：", res["completed"], "跳过：", [(x["name"], x["kind"], x["error"][:120]) for x in res["attempts_skipped"]])
    assert list(ev) == ["a", "b", "a#2"], list(ev)
    first = pt["a"][-1]
    assert first["budget_s"] == pp.PLAN_FIRST_S and not first["ok"] and pp.PLAN_FIRST_S <= first["seconds"] < pp.PLAN_BUDGET_S, first
    assert any(e["kind"] == "plan_deferred" for v in ev.values() for e in v)
    assert not any(e["kind"] in ("side_fallback", "retry_now") for v in ev.values() for e in v)
    skipped = [x for x in res["attempts_skipped"] if x["name"] == "a"]
    assert len(skipped) == 1 and skipped[0]["kind"] == "plan" and f"超出规划时间预算（每件 {pp.PLAN_FIRST_S:.0f} s" in skipped[0]["error"], skipped
    assert pt["a#2"] and pt["a#2"][-1]["budget_s"] == pp.PLAN_BUDGET_S and pt["a#2"][-1]["ok"], pt["a#2"]
    assert sorted(res["completed"]) == ["a", "b"] and res["error"] is None, (res["completed"], res["failed"], res["error"])
    world.assert_clean()


def test_object_constrained_by_before_is_not_deferred(svc, monkeypatch):  # noqa: F811
    """defer_ok：plan 的 before 要求 a 在 b 之前时，a 的第一次规划不按 PLAN_FIRST_S 截断、不排到 b 之后（先做别的件会违反 before）；
    规划预算为完整的 PLAN_BUDGET_S。合成场景同 PLAN_FIRST_S 的用例：a 第一次尝试的搬运序列检查每次 4 s 且不通过。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {}, tray=((-0.44, 0.22), 0.0),
                                            sizes={"a": (0.07, 0.03, 0.07)})
    carry0 = pp.carry_seq

    def carry_seq(svc_, arm, c, R, h_g, dest, drop, obstacles=(), **k):
        if svc_ is svc and getattr(svc.rec, "cur", None) == "a":
            time.sleep(4.0)
            return _place_fail("测试：释放位 → 下放位不通过")
        return carry0(svc_, arm, c, R, h_g, dest, drop, obstacles, **k)

    monkeypatch.setattr(pp, "carry_seq", carry_seq)
    res = pp.run(svc, objects + containers, [{"pick": k, "place_in": "tray"} for k in ("a", "b")], before=[["a", "b"]], execute=True)
    ev = {k_: list(o_["events"]) for k_, o_ in svc.rec.run["objects"].items()}
    pt = [e for e in ev["a"] if e["kind"] == "plan_time"]
    print("顺序：", list(ev), "a 的规划：", [(e["seconds"], e["budget_s"], e["ok"]) for e in pt], "完成：", res["completed"])
    assert list(ev)[:2] == ["a", "b"] and pt and pt[-1]["budget_s"] == pp.PLAN_BUDGET_S, (list(ev), pt)
    assert not any(e["kind"] == "plan_deferred" for v in ev.values() for e in v)
    world.assert_clean()

def test_object_found_infeasible_by_the_pre_carry_check_is_not_approached(svc, monkeypatch):  # noqa: F811
    """PRE_CARRY_SKIP：上一件搬运期间按头部粗估计预先检查下一件的搬运序列（pre_carry，后台线程，_take 的 dry 模式），预定的放置位与其余
    全部放得进的空放置位、各备选抓取姿态都在释放 / 下放段不通过时，不去接近它（事件 pre_carry_skip、plan_deferred；该次记录中没有
    plan_time），先做其余物体，之后用完整预算按闭环实测重试一次。合成场景：a、b、c 依次放进托盘；b 的第一次（含预先检查）搬运序列检查与
    释放位预筛都不通过（替换 carry_seq / release_probe_at，按抓取点是否在 b 附近区分），重试（记录 "b#2"）时恢复真实检查。SLOT_RETRY 放宽
    到 10，使预先检查能按完整流程试完全部空格（tray7 有 7 格，缺省至多试 4 个，还有没试过的空格时照常接近）。预先检查不写入正在搬运的
    a 的记录（a 只有自己的一次 plan_time）。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18), "c": (-0.34, -0.16)}, {},
                                            tray=((-0.44, 0.22), 0.0))
    monkeypatch.setattr(pp, "SLOT_RETRY", 10)
    at_b = _near_foot(svc, world, "b")
    carry0, probe0, calls = pp.carry_seq, pp.release_probe_at, []

    def first_b(arm, c) -> bool:
        return at_b(arm, c) and getattr(svc.rec, "cur", None) != "b#2"

    def carry_seq(svc_, arm, c, R, h_g, dest, drop, obstacles=(), **k):
        if first_b(arm, c):
            calls.append((svc_ is not svc, k.get("slot")))
            return _place_fail("测试：释放位不可达")
        return carry0(svc_, arm, c, R, h_g, dest, drop, obstacles, **k)

    def release_probe_at(svc_, arm, dest, slot, drop, obstacles, extent, pl, c, *a_):
        return False if first_b(arm, c) else probe0(svc_, arm, dest, slot, drop, obstacles, extent, pl, c, *a_)

    monkeypatch.setattr(pp, "carry_seq", carry_seq)
    monkeypatch.setattr(pp, "release_probe_at", release_probe_at)
    _fix_order(monkeypatch, ["a", "b", "c"])
    res = pp.run(svc, objects + containers, [{"pick": k, "place_in": "tray"} for k in ("a", "b", "c")], execute=True)
    ev = {k_: list(o_["events"]) for k_, o_ in svc.rec.run["objects"].items()}
    pc = [e for e in ev.get("b", []) if e["kind"] == "pre_carry"]
    print("顺序：", list(ev), "预先检查：", pc, "检查调用（是否预先检查, 格序号）：", calls, "完成：", res["completed"],
          "跳过：", [(x["name"], x["kind"], x["error"][:160]) for x in res["attempts_skipped"]])
    assert list(ev) == ["a", "b", "c", "b#2"], list(ev)
    assert pc and pc[0]["verdict"] == "infeasible" and pc[0]["left"] is None and set(pc[0]["segs"]) == {"place"}, pc
    assert len(pc[0]["tried"]) >= 6, pc                                     # a 放入后托盘里其余空格都按完整流程试过
    assert calls and all(dry for dry, _ in calls), calls                    # b 的第一次只有预先检查，没有在预抓取位规划
    assert any(e["kind"] == "pre_carry_skip" for e in ev["b"]) and not any(e["kind"] == "plan_time" for e in ev["b"]), ev["b"]
    assert any(e["kind"] == "plan_deferred" for v in ev.values() for e in v)
    assert sum(e["kind"] == "plan_time" for e in ev["a"]) == 1, [e["kind"] for e in ev["a"]]
    pt2 = [e for e in ev["b#2"] if e["kind"] == "plan_time"]
    assert pt2 and pt2[-1]["budget_s"] == pp.PLAN_BUDGET_S and pt2[-1]["ok"], pt2
    assert sorted(res["completed"]) == ["a", "b", "c"] and res["error"] is None, (res["completed"], res["failed"], res["error"])
    world.assert_clean()


def test_pre_carry_pose_is_used_for_the_approach_and_confirmed_on_arrival(svc, monkeypatch):  # noqa: F811
    """PRE_CARRY：上一件搬运期间预先求得的可行抓取姿态（备选姿态）与接近规划所用的不同时，以它为优先姿态重新规划接近路径；到位后 _take 先按
    闭环实测复核该方案（事件 pre_carry_used），一次搬运序列检查通过即采用，不在预抓取位改换姿态（没有 alt_pose 事件）。合成场景：a、b 依次
    放进托盘；b 的搬运序列在接近方向偏离竖直不足 2° 的抓取姿态下不通过（替换 carry_seq），倾斜的姿态照常检查。为使接近规划起初选竖直姿态，
    本例关闭接近规划中按释放位可达性的降级（REL_RANK）。"""
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {}, tray=((-0.44, 0.22), 0.0))
    monkeypatch.setattr(pp, "REL_RANK", False)
    cal = svc.calib
    at_b = _near_foot(svc, world, "b")
    carry0, calls = pp.carry_seq, []

    def tilt_of(arm, R) -> float:
        return float(np.degrees(np.arccos(np.clip(-np.asarray(R, float)[:, 0] @ cal.table_n[arm], -1.0, 1.0))))

    def carry_seq(svc_, arm, c, R, h_g, dest, drop, obstacles=(), **k):
        if at_b(arm, c):
            calls.append((svc_ is not svc, round(tilt_of(arm, R), 1)))
            if tilt_of(arm, R) < 2.0:
                return _place_fail("测试：竖直的抓取姿态下释放位不可达")
        return carry0(svc_, arm, c, R, h_g, dest, drop, obstacles, **k)

    monkeypatch.setattr(pp, "carry_seq", carry_seq)
    res = pp.run(svc, objects + containers, [{"pick": k, "place_in": "tray"} for k in ("a", "b")], before=[["a", "b"]], execute=True)
    ev = {k_: list(o_["events"]) for k_, o_ in svc.rec.run["objects"].items()}
    pc = [e for e in ev.get("b", []) if e["kind"] == "pre_carry"]
    print("顺序：", list(ev), "预先检查：", pc, "检查调用（是否预先检查, 倾角）：", calls,
          "b 的事件：", [(e["kind"], {x: e.get(x) for x in ("same", "slot_id", "pose", "checks", "seconds")}) for e in ev.get("b", [])
                       if e["kind"] in ("pre_plan", "plan_reused", "plan_not_reused", "pre_carry_used", "pre_carry_rejected", "alt_pose", "plan_time")])
    assert res["error"] is None and sorted(res["completed"]) == ["a", "b"], (res["completed"], res["failed"])
    assert pc and pc[0]["verdict"] == "ok" and abs(pc[0]["pose"][0]) >= 2.0, pc
    assert any(dry and t_ < 2.0 for dry, t_ in calls), calls                # 预先检查先以竖直姿态（接近规划起初所选）检查、不通过
    assert pc[0]["replanned"] is True, pc                                   # 以预先求得的姿态重新规划了接近路径
    used = [e for e in ev["b"] if e["kind"] == "pre_carry_used"]
    assert used and not any(e["kind"] == "alt_pose" for e in ev["b"]), ev["b"]
    pt = [e for e in ev["b"] if e["kind"] == "plan_time"]
    assert pt and pt[-1]["ok"] and pt[-1]["checks"] == 1, pt
    assert not any(not dry and t_ < 2.0 for dry, t_ in calls), calls        # 到位时的姿态即预先求得的倾斜姿态
    world.assert_clean()


@pytest.mark.parametrize("recovery_mode", ["immediate", "abc_first"])
def test_immediate_mode_returns_terminal_failure_without_internal_retry(svc, monkeypatch, recovery_mode):  # noqa: F811
    """内部恢复关闭（SAIL 条件 b）：第一次没有夹到即成为终止失败，不立即重试，也不继续下一件。"""
    import signals

    def take(svc_, arm, t, dest, drop, obstacles, speed, mode, grip=None, **k):
        assert k.get("budget") is None                      # 第一次尝试即用完整规划预算（short_first_budget 关闭）
        return {"arm": arm, "mode": mode, "grasped": False, "released": False, "force_n": 0.1, "width_closed_m": 0.05}

    monkeypatch.setattr(pp, "take", take)
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {},
                                            tray=((-0.44, 0.22), 0.0))
    svc.recovery = signals.RecoveryPolicy.of(recovery_mode)
    res = pp.run(svc, objects + containers, [{"pick": k, "place_in": "tray"} for k in ("a", "b")], before=[["a", "b"]], execute=True)
    assert res["completed"] == [] and [x["name"] for x in res["attempts_skipped"]] == ["a"]
    f = res["failed"][0]
    assert (f["failure_type"], f["type_source"], f["cls"], f["trigger"]) == ("missed_grasp", "kind", "terminal", "first_typed_failure")
    assert res["error"]["name"] == "a" and res["error"]["terminal"] and res["recovery"]["mode"] == recovery_mode
    ev = [e["kind"] for o in svc.rec.run["objects"].values() for e in o["events"]]
    assert "terminal_failure" in ev and "code_failure" in ev and "retry_now" not in ev
    world.assert_clean()


def _run_events(svc, kind: str) -> list:
    return [e for o_ in svc.rec.run["objects"].values() for e in o_["events"] if e["kind"] == kind] + \
        [e for e in svc.rec.run.get("events", []) if e.get("kind") == kind]


@pytest.mark.parametrize("recovery_mode", ["once", "abc_once"])
def test_once_mode_recovers_a_missed_grasp_once_on_the_spot_then_stops(svc, monkeypatch, recovery_mode):  # noqa: F811
    """条件 d（recovery_mode once）：没有夹到后当场用原臂恢复一次（不排到队尾），仍没有夹到即为终止失败（internal_recovery_once_failed），
    任务到此返回，b 不处理。第一次尝试即用完整规划预算。第一次没有夹到、恢复时夹到则照常继续下一件。"""
    import signals

    take0, takes = pp.take, []

    def miss(svc_, arm, t, dest, drop, obstacles, speed, mode, grip=None, **k):
        assert k.get("budget") is None                      # short_first_budget 关闭
        takes.append((t.get("name"), arm))
        return {"arm": arm, "mode": mode, "grasped": False, "released": False, "force_n": 0.1, "width_closed_m": 0.05}

    monkeypatch.setattr(pp, "take", miss)
    left_arm_only(monkeypatch)
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {},
                                            tray=((-0.44, 0.22), 0.0))
    svc.recovery = signals.RecoveryPolicy.of(recovery_mode)
    res = pp.run(svc, objects + containers, [{"pick": k, "place_in": "tray"} for k in ("a", "b")], before=[["a", "b"]], execute=True)
    assert [x["name"] for x in res["attempts_skipped"]] == ["a", "a"] and res["completed"] == [], res["attempts_skipped"]
    assert [a_ for _, a_ in takes] == ["left", "left"], takes
    f = res["failed"][0]
    assert (f["name"], f["failure_type"], f["trigger"]) == ("a", "missed_grasp", "internal_recovery_once_failed"), f
    assert len(f["details"]["internal_attempts"]) == 2
    assert res["error"]["name"] == "a" and res["error"]["trigger"] == "internal_recovery_once_failed" and res["recovery"]["mode"] == recovery_mode
    ro = _run_events(svc, "retry_once")
    assert len(ro) == 1 and ro[0]["arm"] == "left" and ro[0]["switch"] is False, ro
    assert not _run_events(svc, "retry_now") and not _run_events(svc, "retry_skipped")
    assert "b" not in svc.rec.run["objects"]
    world.assert_clean()

    first = {"n": 0}

    def miss_once(svc_, arm, t, *a_, **k):
        first["n"] += 1
        if first["n"] == 1:
            return {"arm": arm, "mode": a_[4], "grasped": False, "released": False, "force_n": 0.1, "width_closed_m": 0.05}
        return take0(svc_, arm, t, *a_, **k)

    monkeypatch.setattr(pp, "take", miss_once)
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {},
                                            tray=((-0.44, 0.22), 0.0))
    svc.recovery = signals.RecoveryPolicy.of(recovery_mode)
    res = pp.run(svc, objects + containers, [{"pick": k, "place_in": "tray"} for k in ("a", "b")], before=[["a", "b"]], execute=True)
    assert res["error"] is None and sorted(res["completed"]) == ["a", "b"], (res["completed"], res["failed"], res["error"])
    assert len(_run_events(svc, "retry_once")) == 1
    world.assert_clean()


@pytest.mark.parametrize("recovery_mode", ["once", "abc_once"])
def test_once_mode_switches_arm_on_the_spot_or_stops_without_a_recovery(svc, monkeypatch, recovery_mode):  # noqa: F811
    """条件 d（once）的规划失败：另一条臂可达且按 grasp_plannable 确认可规划时当场换臂恢复一次，再失败为 internal_recovery_once_failed；
    另一条臂确认不可规划（details 记 once_recovery）或不可达时没有可用的恢复，第一次失败即为终止失败（first_typed_failure）。
    场景同 test_far_arm_is_confirmed_only_when_a_retry_switches_to_it：take 一律抛出规划失败。"""
    import poses
    import signals

    verdict = {"right": None}
    gp0 = pp.grasp_plannable

    def gp(svc_, arm, t):
        if arm == "right" and verdict["right"] is not None:
            return verdict["right"], "测试：右臂的预抓取位不可规划"
        return gp0(svc_, arm, t)
    monkeypatch.setattr(pp, "grasp_plannable", gp)
    monkeypatch.setattr(poses, "grasp_plannable", gp)
    takes = []

    def take(svc_, arm, t, dest, drop, obstacles, speed, mode, grip=None, **k):
        takes.append(arm)
        e = pp.PlanError(f"[{arm}] 测试：规划不通过；未抓取")
        e.skip_ok, e.kind = True, "plan"
        raise e
    monkeypatch.setattr(pp, "take", take)
    task = [{"pick": "a", "place_in": "near_box"}]

    def run_once():
        takes.clear()
        world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {"near_box": ((-0.28, -0.28), SMALL)})
        svc.recovery = signals.RecoveryPolicy.of(recovery_mode)
        return world, pp.run(svc, objects + containers, task, execute=True)

    world, res = run_once()                                 # 换臂恢复一次
    ro = _run_events(svc, "retry_once")
    assert takes == ["left", "right"] and len(ro) == 1 and ro[0]["switch"] is True and ro[0]["arm"] == "right", (takes, ro)
    assert res["failed"][0]["trigger"] == "internal_recovery_once_failed" and res["error"]["name"] == "a", res["failed"]
    world.assert_clean()

    verdict["right"] = False                                # 换臂的臂确认不可规划：不恢复
    world, res = run_once()
    f = res["failed"][0]
    assert takes == ["left"] and f["trigger"] == "first_typed_failure" and "once_recovery" in f["details"], (takes, f)
    assert _run_events(svc, "retry_arm_unplannable") and res["error"]["trigger"] == "first_typed_failure"
    world.assert_clean()

    verdict["right"] = None
    left_arm_only(monkeypatch)                              # 另一条臂不可达：规则不给出恢复
    world, res = run_once()
    f = res["failed"][0]
    assert takes == ["left"] and f["trigger"] == "first_typed_failure" and not _run_events(svc, "retry_once"), (takes, f)
    assert ("once_recovery" in f["details"]) == (recovery_mode == "abc_once")
    world.assert_clean()


def test_internal_mode_marks_exhausted_failures_as_terminal(svc, monkeypatch):  # noqa: F811
    """缺省（内部恢复开启）：重试后仍没有夹到的物体在 failed 中是带类型的终止失败，触发原因为内部恢复用尽。"""
    def take(svc_, arm, t, dest, drop, obstacles, speed, mode, grip=None, **k):
        return {"arm": arm, "mode": mode, "grasped": False, "released": False, "force_n": 0.1, "width_closed_m": 0.05}

    monkeypatch.setattr(pp, "take", take)
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {}, tray=((-0.44, 0.22), 0.0))
    res = pp.run(svc, objects + containers, [{"pick": "a", "place_in": "tray"}], execute=True)
    assert res["completed"] == [] and len(res["attempts_skipped"]) == 2 and res["recovery"]["mode"] == "internal"
    assert all(not x["terminal"] for x in res["attempts_skipped"])
    f = res["failed"][-1]
    assert (f["failure_type"], f["cls"], f["trigger"]) == ("missed_grasp", "terminal", "internal_recovery_exhausted")
    world.assert_clean()


def test_gripper_leaves_the_slot_by_retracing_the_lowering_path_when_the_raise_is_rejected(svc, monkeypatch):  # noqa: F811
    """2026-12-01 18:04 实机：眼镜盒放进格里松开后，退回释放位的直线运动在下发前被拒绝（起点 j2 读数 1.7454 rad 超出限位 1.7453 rad），
    错误只被记录，右臂随后从格里直接回 home，夹爪把托盘带起，机械臂状态反馈中断。现在直线退回没有下发时沿下放时走过的关节路径原路
    退回（motion.retrace），任务照常继续：这里让松开之后的每一次直线退回都抛出 PathError，两件物体仍然放入，退回后夹爪高于沿口，
    事件中有 raise_retraced。原路退回也没有下发时任务中止、不再运动（RetreatBlocked）。"""
    cal = svc.calib
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {}, tray=((-0.44, 0.22), 0.0))
    plan = {"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "tray"}, {"pick": "b", "place_in": "tray"}]}
    line0, heights, events = pp.move_line, [], []

    def move_line(svc_, arm, pose, speed, holding=False, below=0.0, width=None, **kw):
        if not holding and world_released(svc_, arm):
            raise pp.PathError(f"[{arm}] 直线运动复查未通过：JointLimitError: [{arm}] move_path 路径第 0 点 j2=1.7454 超出 [-1.7453, 1.7453]；未下发")
        return line0(svc_, arm, pose, speed, holding, below, width, **kw)

    def world_released(svc_, arm):
        """夹爪已张开、TCP 仍低于托盘最高沿口：正处于“松开后退出放置位”这一步。"""
        a_ = svc_.arm(arm)
        tcp = cal.tcp_of(arm, np.asarray(a_.get_pose(), float))
        opened = float(np.asarray(a_.get_joints(), float)[7]) > 0.5
        return opened and cal.height_of(arm, tcp) < world.tray["rim_max"] + 0.06 and horiz(cal, tcp - world.tray["centre"]) < 0.2

    retrace0 = pp.retrace

    def retrace(svc_, arm, done, speed):
        out = retrace0(svc_, arm, done, speed)
        heights.append(float(cal.height_of(arm, cal.tcp_of(arm, np.asarray(svc_.arm(arm).get_pose(), float)))))
        return out

    monkeypatch.setattr(pp, "move_line", move_line)
    monkeypatch.setattr(pp, "retrace", retrace)
    ev0 = svc.rec.event
    monkeypatch.setattr(svc.rec, "event", lambda kind, **kw: (events.append(kind), ev0(kind, **kw))[1])
    res = svc.cmd_do(plan, execute=True)
    assert res["error"] is None and sorted(res["completed"]) == ["a", "b"], (res["failed"], res["error"])
    assert len(heights) == 2 and events.count("raise_retraced") == 2, (heights, events.count("raise_retraced"))
    rim = max(float(s_["rim_h"]) for s_ in world.tray["slots"])
    assert all(h > rim + 0.03 for h in heights), (heights, rim)                         # 退回后夹爪高于沿口，之后的运动不会带动托盘

    # 原路退回也没有下发：任务中止，不回 home
    world2, objects2, containers2 = make_world(svc, monkeypatch, {"a": (-0.42, -0.05)}, {}, tray=((-0.44, 0.22), 0.0))
    monkeypatch.setattr(pp, "retrace", lambda *a_, **k_: (_ for _ in ()).throw(pp.PathError("原路退回复查未通过；未下发")))
    homes = []
    home0 = pp.go_home
    monkeypatch.setattr(pp, "go_home", lambda *a_, **k_: (homes.append(1), home0(*a_, **k_))[1])
    res2 = svc.cmd_do({"objects": objects2 + containers2, "tasks": [{"pick": "a", "place_in": "tray"}]}, execute=True)
    assert res2["error"] is not None and "没有退出" in str(res2["error"]["error"]) and not homes, (res2["error"], homes)


def test_blocked_lowering_lifts_releases_and_continues_with_the_next_object(svc, monkeypatch):  # noqa: F811
    """2026-12-03 实机：下放 31 次水瓶受阻 8 次（瓶底停在圆格沿口上），跟踪偏差超过 0.05 rad 后夹着物体停止，放回抓取位不通过，
    整次任务结束（11 次中 9 次，32 件未执行）。现在下放受阻（ArmFaultError “跟踪偏差 … 可能受阻”）时竖直抬起 LOWER_BLOCK_LIFT
    （不高于释放位）、在该处松开、退回释放位，任务继续。复现方式：第一件的下放直线走到一半时抛出跟踪偏差超限。两件都放入，第一件结果带 lower_blocked、
    不求落定结果，事件中有 lower_blocked（lifted），没有 holding_stop。拖动模式等其他 ArmFaultError 不按受阻处理。"""
    cal = svc.calib
    world, objects, containers = make_world(svc, monkeypatch, {"a": (-0.42, -0.05), "b": (-0.50, -0.18)}, {}, tray=((-0.44, 0.22), 0.0))
    plan = {"objects": objects + containers, "tasks": [{"pick": "a", "place_in": "tray"}, {"pick": "b", "place_in": "tray"}]}
    line0, events, lifts, waits = pp.move_line, [], [], []

    class ArmFaultError(RuntimeError):
        pass

    def h_of(arm, pose):
        return float(cal.height_of(arm, cal.tcp_of(arm, np.asarray(pose, float))))

    def move_line(svc_, arm, pose, speed, holding=False, below=0.0, width=None, **kw):
        p0 = np.asarray(svc_.arm(arm).get_pose(), float)
        if holding and h_of(arm, pose) < h_of(arm, p0) - 0.02 and not lifts:          # 第一件的下放：走到一半时受阻
            waits.append(kw.get("not_before"))
            mid = cal.flange_for_R(arm, 0.5 * (cal.tcp_of(arm, p0) + cal.tcp_of(arm, np.asarray(pose, float))), gg.pose_to_T(pose)[:3, :3])
            line0(svc_, arm, mid, speed, holding, below, width)
            lifts.append(h_of(arm, svc_.arm(arm).get_pose()))
            raise ArmFaultError(f"[{arm}] move_path 跟踪偏差 0.051 rad 超过 0.05 rad（测试），可能受阻；已停止并以 move_j 保持当前位置")
        if holding and lifts and len(lifts) == 1 and h_of(arm, pose) > h_of(arm, p0):  # 受阻之后的抬起
            r_ = line0(svc_, arm, pose, speed, holding, below, width, **kw)
            lifts.append(h_of(arm, svc_.arm(arm).get_pose()))
            return r_
        return line0(svc_, arm, pose, speed, holding, below, width, **kw)

    monkeypatch.setattr(pp, "move_line", move_line)
    ev0 = svc.rec.event
    monkeypatch.setattr(svc.rec, "event", lambda kind, **kw: (events.append((kind, kw)), ev0(kind, **kw))[1])
    res = svc.cmd_do(plan, execute=True)
    assert res["error"] is None and sorted(res["completed"]) == ["a", "b"], (res["failed"], res["error"])
    blk = [kw for k, kw in events if k == "lower_blocked"]
    lift = min(pp.LOWER_BLOCK_LIFT * 100, blk[0]["rel_h_cm"] - blk[0]["tcp_h_cm"]) if blk else None     # 不高于释放位
    assert len(blk) == 1 and blk[0]["lifted"] and abs(blk[0]["lift_cm"] - lift) < 0.15, blk
    assert len(lifts) == 2 and abs((lifts[1] - lifts[0]) * 100 - blk[0]["lift_cm"]) < 0.3, lifts      # 竖直抬起后松开
    assert not any(k == "holding_stop" for k, _ in events)
    assert waits and waits[0] is not None                                               # 下放前等待摆动衰减（settle_wait）
    by = {r["name"]: r for r in res["results"] if r.get("released")}
    first = next(k for k in ("a", "b") if by[k].get("lower_blocked"))
    assert by[first].get("settled") is None and all(not by[k].get("lower_blocked") for k in by if k != first)
    world.assert_clean()

    class Drag(RuntimeError):
        pass

    Drag.__name__ = "ArmFaultError"
    assert not pp.lower_blocked(svc, ARM, Drag(f"[{ARM}] move_path 执行中进入拖动模式，已停止下发。"))
    assert pp.lower_blocked(svc, ARM, ArmFaultError("move_path 跟踪偏差 0.051 rad 超过 0.05 rad，可能受阻"))


def test_column_check_bounds_the_dilation_radius_when_a_projection_explodes(svc):  # noqa: F811
    """放入后的顶端核对（opening._column）：膨胀半径按 COL_TOL 在开口中心处对应的像素数计算。开口中心靠近相机光心所在平面时带畸变的投影
    可达 1e5~1e7 像素，结构元素按该半径申请内存（2026-12-03 15:09 实机：186 GB / 352 TB，OpenCV 抛出 Insufficient memory，核对失败两次）。
    现在半径限制在 COL_R_MAX × 图像长边以内，非有限值取 1。复现方式：该视角对开口中心两点的投影相距 1e7 像素。"""
    cal = svc.calib
    e1, _, n = basis(cal)
    e = {"centre": foot_point(cal, (-0.44, 0.22)), "axis": e1, "length": 0.08, "width": 0.077, "height": 0.10}
    H, W = 480, 640
    D = np.zeros((H, W), bool)
    rs = []

    def project(cam, arm, pose, P, shape):
        P = np.asarray(P, float)
        if len(P) == 2:                                     # 开口中心与沿轴 COL_TOL 处：投影相距 1e7 像素（或非有限值）
            rs.append(1)
            return np.array([[0.0, 0.0], [1e7 if len(rs) == 1 else np.nan, 0.0]])
        uv = cal.project_head(ARM, P, img_size=(W, H))
        return uv

    for _ in range(2):
        out = opening._column(cal, ARM, e, [("head", ARM, None, None, D, D)], project, svc, "s0", None)
        assert out is not None and out["views"] == ["head"], out
    assert len(rs) == 2


def test_ambiguous_top_check_registers_the_matching_candidates_overhang():
    """放入后的图像核对判为 ambiguous（分辨不出是否滑倒）时，伸出开口的范围按相符的斜躺候选登记（各侧取较大者），顶端与占地不变；
    此前伸出量为 0（2026-12-03 16:11 实机：判为 ambiguous 的细长遥控器实际斜靠伸向相邻格）。slid 的处理不变，其余结论不修改占地。"""
    s = {"length": 0.0815, "width": 0.0775}
    picked = {"reach": [0.019, 0.011, 0.033, 0.033]}
    f0 = {"cx": 0.01, "cy": 0.0, "lx": 0.05, "ly": 0.0775, "over": 0.0, "reach": [0.0, 0.02, 0.0, 0.0]}
    f = pp.checked_foot(f0, "ambiguous", picked, s, False)
    assert f["reach"] == [0.019, 0.02, 0.033, 0.033] and f["over"] == 0.033 and (f["cx"], f["lx"]) == (0.01, 0.05), f
    f = pp.checked_foot(None, "ambiguous", picked, s, False)
    assert (f["lx"], f["ly"], f["reach"], f["over"]) == (0.0815, 0.0775, picked["reach"], 0.033), f
    f = pp.checked_foot(f0, "slid", picked, s, True)
    assert (f["cx"], f["lx"], f["reach"], f["over"]) == (0.0, 0.0815, picked["reach"], 0.033), f
    assert pp.checked_foot(f0, "slid", picked, s, False) is None
    assert pp.checked_foot(f0, "kept", None, s, False) is None and pp.checked_foot(f0, "ambiguous", {"reach": [0.0] * 4}, s, False) is None


def test_settle_wait_is_one_pendulum_period_of_the_hang_capped():
    """下放前等待被夹持物体摆动衰减的时长：以悬挂长度为摆长的单摆周期，不超过 LOWER_SETTLE_MAX（悬挂 18 cm 约 0.85 s、5 cm 约 0.45 s）。"""
    assert abs(pp.settle_wait(0.18) - 2 * np.pi * np.sqrt(0.18 / 9.81)) < 1e-9 and 0.84 < pp.settle_wait(0.18) < 0.86
    assert 0.44 < pp.settle_wait(0.05) < 0.46 and pp.settle_wait(1.0) == pp.LOWER_SETTLE_MAX and pp.settle_wait(-0.01) == 0.0
