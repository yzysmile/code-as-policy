"""分割提示与几何对应的单元测试：文本优先的头部掩码（_head_mask_src，含格排除外壁的规则）、短语列表（_phrases）、配准平移下的覆盖比例（_register）、
腕部跟踪初始化的实机回放（init_point，testdata/20261202_init）。

运行：cd rb && uv run --no-project --python 3.11 --with numpy --with opencv-python-headless --with scipy --with pytest \
      python -m pytest test_prompt.py -q
init_point 的回放需要 robot_utils 源码与 pin（缺少时跳过）：
      cd rb && PYTHONPATH=../../robot_utils/src uv run --no-project --python 3.11 --with numpy --with pyyaml --with opencv-python-headless \
      --with pin --with scipy --with pytest python -m pytest test_prompt.py -q -k init_point
"""
from pathlib import Path

import numpy as np
import pytest

import motion as mo
import target as tg
import poses as ps

H, W = 960, 1280


def rect(x0, y0, x1, y1):
    m = np.zeros((H, W), bool)
    m[y0:y1, x0:x1] = True
    return m


class FakeSvc:
    """segment(snap, cam, text, point)：text 按短语查表；point 返回固定的点提示掩码。"""

    def __init__(self, by_text, point_mask):
        self.by_text, self.point_mask, self.calls = by_text, point_mask, []

    def segment(self, snap_id, cam, text=None, point=None):
        self.calls.append(("text", text) if text else ("point", tuple(point)))
        if text:
            return [{"mask": m, "score": s} for m, s in self.by_text.get(text, [])]
        return [{"mask": self.point_mask, "score": 1.0}]


def test_phrases():
    assert tg._phrases(None) == [] and tg._phrases("") == []
    assert tg._phrases("orange") == ["orange"]
    assert tg._phrases(["can", " ", "white jar "]) == ["can", "white jar"]


def test_head_mask_prefers_text_instance_containing_point():
    whole, leaf, other = rect(100, 700, 220, 800), rect(140, 740, 160, 760), rect(600, 600, 700, 700)
    svc = FakeSvc({"orange": [(other, 0.9), (whole, 0.8)]}, leaf)
    m, src = tg._head_mask_src(svc, "s", [150, 750], text="orange")
    assert src == "text:orange" and m.sum() == whole.sum()
    assert all(k == "text" for k, _ in svc.calls)                  # 文本可用时不做点提示


def test_head_mask_tries_next_phrase_then_falls_back_to_point():
    whole, part = rect(200, 620, 280, 710), rect(230, 650, 250, 670)
    svc = FakeSvc({"white jar": [(whole, 0.6)]}, part)
    m, src = tg._head_mask_src(svc, "s", [240, 666], text=["can", "white jar"])
    assert src == "text:white jar" and m.sum() == whole.sum()
    svc2 = FakeSvc({"can": [(rect(600, 600, 700, 700), 0.9)]}, part)  # 文本实例不包含给定点：退回点提示
    m2, src2 = tg._head_mask_src(svc2, "s", [240, 666], text="can")
    assert src2 == "point" and m2.sum() == part.sum()


def test_head_mask_rejects_oversized_text_instance():
    huge = rect(0, 300, 1280, 960)                                  # 超过图像面积 3%：桌面等背景
    part = rect(230, 650, 250, 670)
    m, src = tg._head_mask_src(FakeSvc({"table": [(huge, 0.9)]}, part), "s", [240, 666], text="table")
    assert src == "point"


class CavitySvc:
    """格的头部掩码用：point 处及四周的点提示依次返回 point_masks[k]；带负点时返回 neg_mask；文本按短语查表。"""

    def __init__(self, by_text, point_masks, neg_mask=None):
        self.by_text, self.point_masks, self.neg_mask, self.calls = by_text, point_masks, neg_mask, []

    def segment(self, snap_id, cam, text=None, point=None, neg=None):
        if text:
            self.calls.append(("text", text))
            return [{"mask": m, "score": s} for m, s in self.by_text.get(text, [])]
        if neg:
            self.calls.append(("neg", tuple(map(tuple, neg))))
            return [] if self.neg_mask is None else [{"mask": self.neg_mask, "score": 1.0}]
        k = sum(1 for c in self.calls if c[0] == "point")
        self.calls.append(("point", tuple(point)))
        return [{"mask": self.point_masks[k % len(self.point_masks)], "score": 1.0}]


def test_cavity_head_mask_excludes_masks_containing_the_outer_wall(monkeypatch):
    """格（rim_lo 给出）：含外壁点的文本实例与点提示结果不采用；点提示都含外壁点时以外壁点为负点再提示一次；判据不能区分时
    （负点提示仍含外壁点）结果与原做法相同。外壁点由标定求得（_wall_uv），这里固定为 (300, 760)。"""
    monkeypatch.setattr(tg, "_wall_uv", lambda svc, point, rim_lo: (300, 760))
    pt = [300, 700]
    opening, tower = rect(250, 660, 350, 740), rect(240, 650, 360, 820)    # 塔体含开口与其前方的外壁（外壁点在其中）
    # 1. 点提示有开口也有塔体：取不含外壁点者中面积最大的（原做法取面积最大者，即塔体）
    svc = CavitySvc({}, [opening, tower, tower, opening, tower])
    m, src = tg._head_mask_src(svc, "s", pt, rim_lo=0.11)
    assert src == "point" and m.sum() == opening.sum() and not any(c[0] == "neg" for c in svc.calls)
    assert tg._head_mask_src(CavitySvc({}, [opening, tower]), "s", pt)[0].sum() == tower.sum()     # 不是格：规则不变
    # 2. 文本实例是塔体：不采用，改做点提示
    svc = CavitySvc({"square holder": [(tower, 0.9)]}, [opening])
    diag: dict = {}
    m, src = tg._head_mask_src(svc, "s", pt, text="square holder", diag=diag, rim_lo=0.11)
    assert src == "point" and m.sum() == opening.sum() and diag["phrases"][0]["wall"] == 1
    # 3. 五个点提示都是塔体：负点提示得到开口
    svc = CavitySvc({}, [tower], neg_mask=opening)
    m, src = tg._head_mask_src(svc, "s", pt, diag=diag, rim_lo=0.11)
    assert m.sum() == opening.sum() and diag["cavity"]["how"] == "point_neg" and ("neg", ((300.0, 760.0),)) in svc.calls
    # 4. 开口沿视线方向很长、外壁点透过开口可见（文本实例、点提示、负点提示都含外壁点）：与原做法相同（文本实例）
    slot = rect(270, 600, 330, 780)
    svc = CavitySvc({"red slot": [(slot, 0.8)]}, [slot], neg_mask=slot)
    m, src = tg._head_mask_src(svc, "s", pt, text="red slot", diag=diag, rim_lo=0.06)
    assert src == "text:red slot" and m.sum() == slot.sum() and diag["cavity"]["how"] == "fallback"
    # 5. 负点提示的结果不在塔体之内（分到别处）：不采用，退回原做法
    svc = CavitySvc({}, [tower], neg_mask=rect(600, 600, 700, 760) | rect(295, 695, 305, 705))
    m, src = tg._head_mask_src(svc, "s", pt, diag=diag, rim_lo=0.11)
    assert m.sum() == tower.sum() and diag["cavity"]["how"] == "fallback"


def test_register_absorbs_shift_and_measures_coverage():
    core = rect(500, 400, 600, 460)
    moved = rect(530, 380, 630, 440)                                 # 与必含区同样大小，平移 (30, −20)
    cover, (du, dv) = tg._register(moved, core, 100)
    assert cover > 0.95 and abs(du - 30) <= 4 and abs(dv + 20) <= 4
    whole = rect(520, 370, 640, 450)                                 # 物体整体比必含区大：平移不唯一，只检查覆盖比例
    assert tg._register(whole, core, 100)[0] > 0.95
    half = rect(530, 380, 580, 440)                                  # 只覆盖必含区的一半（物体局部）
    cover_half, _ = tg._register(half, core, 100)
    assert 0.4 < cover_half < 0.6
    far = rect(900, 100, 1000, 160)                                  # 超出搜索范围
    assert tg._register(far, core, 100)[0] < 0.05


def test_shape_class_uses_multiview_estimate():
    assert tg.shape_class({"length": 0.079, "width": 0.078}, True) == "compact"        # 橙子
    assert tg.shape_class({"length": 0.042, "width": 0.035}, True) == "compact"        # 比值 < 1.3 且相差 < 1 cm
    assert tg.shape_class({"length": 0.173, "width": 0.045}, True) == "elongated"      # 香蕉
    assert tg.shape_class({"length": 0.173, "width": 0.045}, False) == "unknown"       # 估计不可信：不旋转
    assert tg.shape_class({"length": 0.173, "width": 0.045, "implausible": True}, True) == "unknown"


def test_scene_boxes_skip_near_objects_and_convert_far_ones():
    from types import SimpleNamespace
    n = np.array([0.0, 0.0, 1.0])
    cal = SimpleNamespace(table_n={"left": n}, table_p={"left": np.zeros(3)}, height_of=lambda arm, p: float(np.asarray(p)[2]))
    obs = [{"name": "near", "foot": np.array([-0.40, 0.05, 0.0]), "axis": np.array([1.0, 0.0, 0.0]), "length": 0.06, "width": 0.04, "h_up": 0.08},
           {"name": "far", "foot": np.array([-0.40, 0.30, 0.0]), "axis": np.array([0.0, 1.0, 0.0]), "length": 0.20, "width": 0.10, "h_up": 0.12},
           {"name": "round", "foot": np.array([-0.60, -0.30, 0.0]), "axis": None, "radius": 0.04, "h_up": 0.07}]
    svc = SimpleNamespace(calib=cal, path_obstacles=obs)
    boxes = mo.scene_boxes(svc, "left", [np.array([-0.40, 0.0, 0.15]), np.array([-0.45, 0.0, 0.20])])
    assert [b["name"] for b in boxes] == ["far", "round"]              # 起点附近的物体由夹爪点模型检查，不交给 robot_utils
    far, rnd = boxes
    assert far["box"] == [0.20, 0.10, 0.12] and np.allclose(far["xyz"], [-0.40, 0.30, 0.06])
    assert abs(abs(far["rpy"][2]) - np.pi / 2) < 1e-6                  # 长边沿 y：绕 z 转 90°
    assert rnd["box"] == [0.08, 0.08, 0.07] and far["margin"] == mo.SCENE_MARGIN


def test_grasp_height_uses_model_upper_bound_when_available():
    """有模型高度范围时指尖尽量低，只保证夹爪本体不碰顶面；腕部估计的顶面高度偏低或偏高都不改变结果的量级。"""
    n = np.array([0.0, 0.0, 1.0])
    R = np.column_stack([-n, [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])          # 竖直向下
    depth = mo.FINGER_LEN - 0.01
    orange_low = {"height": 0.036, "height_top": 0.036, "vlm": (0.06, 0.09)}      # 估计偏低 3.6 cm（实际约 7 cm）
    orange_high = {"height": 0.10, "height_top": 0.10, "vlm": (0.06, 0.09)}       # 估计偏高 10 cm
    assert abs(ps.grasp_height(orange_low, R, n) - (0.09 - depth)) < 1e-9
    assert abs(ps.grasp_height(orange_high, R, n) - (0.10 - depth)) < 1e-9          # 取较高者：夹爪本体不碰顶面
    # 矮物体：指尖离桌面的高度按模型给的厚度下限取（2026-12-01 用户确认；此前一律降到桌面以上 2 mm，夹爪碰到桌面）：厚 3 cm 为上限 10 mm，
    # 厚 1.3 cm 的薄物体仍为 2 mm；没有精修的估计顶面（这里 3 mm）不用来压低厚度
    assert ps.grasp_height({"height": 0.003, "height_top": 0.003, "vlm": (0.03, 0.05)}, R, n) == ps.TABLE_CLEAR_MAX
    assert ps.grasp_height({"height": 0.003, "height_top": 0.003, "vlm": (0.013, 0.025)}, R, n) == ps.GRASP_TABLE_CLEAR
    assert abs(ps.grasp_height({"height": 0.10, "height_top": 0.10}, R, n) - (0.10 - min(ps.GRASP_DEPTH, depth))) < 1e-9   # 没有模型范围：原规则


# ---------------------------------------------------------------- 2026-12-01 22:57 new_4090：物体被移动后 plan 的 point 过时
def _moved_remote_masks():
    import cv2
    from pathlib import Path
    d = Path(__file__).resolve().parent / "testdata/20261201_moved_remote"
    remote = cv2.imread(str(d / "remote_text_s036.png"), cv2.IMREAD_UNCHANGED) > 0      # 文本提示 'remote control'：移动后的遥控器（约 6 千 px）
    cloth = cv2.imread(str(d / "cloth_point_s035.png"), cv2.IMREAD_UNCHANGED) > 0       # 原 point 处的点提示：整片桌布（约 31 万 px）
    return remote, cloth


class MovedSvc:
    def __init__(self, remote, cloth):
        self.remote, self.cloth = remote, cloth

    def segment(self, snap_id, cam, text=None, point=None, neg=None):
        if text:
            return [{"mask": self.remote, "score": 0.9}] if "remote" in text else []
        return [{"mask": self.cloth, "score": 1.0}]


def test_moved_object_is_found_by_text_near_the_stale_point():
    """遥控器在执行中途被人平移约 6 cm（文本实例距原 point [327, 793] 约 62 px）：near=True 时按附近的文本实例登记（text_near），
    不再退回点提示；near=False（原做法）时退回点提示，点提示的结果超过普通物体的面积上限，判为没有分割到物体。"""
    remote, cloth = _moved_remote_masks()
    svc = MovedSvc(remote, cloth)
    diag: dict = {}
    m, src = tg._head_mask_src(svc, "s036", [327, 793], text=["remote control", "black remote"], diag=diag, near=True)
    assert src == "text_near:remote control" and np.array_equal(m, remote)
    assert 50 < diag["near"]["dist_px"] < tg.TEXT_NEAR_PX and not diag["near"]["ambiguous"]
    with pytest.raises(RuntimeError, match="没有分割到物体"):
        tg._head_mask_src(svc, "s036", [327, 793], text=["remote control", "black remote"])


def test_text_near_skips_an_instance_that_belongs_to_another_object():
    """附近的文本实例包含另一件已登记物体的 point（others）时不采用：那是另一件物体（例如另一只遥控器）。"""
    remote, cloth = _moved_remote_masks()
    ys, xs = np.nonzero(remote)
    other = [float(xs.mean()), float(ys.mean())]
    with pytest.raises(RuntimeError):
        tg._head_mask_src(MovedSvc(remote, cloth), "s036", [327, 793], text=["remote control"], near=True, others=[other])


def test_text_near_is_not_used_when_the_point_lies_on_another_object():
    """point 落在另一件已登记的物体上（plan 把两件物体指向了同一个实例）：附近虽有可区分的同名文本实例，也不重新定位，照原做法退回
    点提示（结果是那件物体），由登记阶段的“同一个实例”核对拦截。"""
    a_mask, b_mask = rect(300, 700, 360, 760), rect(380, 700, 440, 760)   # a 在 point 处；b 的文本实例在其右侧约 20 px

    class Svc:
        def segment(self, snap_id, cam, text=None, point=None, neg=None):
            if text:
                return [{"mask": b_mask, "score": 0.9}] if text == "b thing" else []
            u, v = int(round(point[0])), int(round(point[1]))
            return [{"mask": a_mask, "score": 1.0}] if a_mask[v, u] else []

    pt = [330.0, 730.0]
    diag: dict = {}
    m, src = tg._head_mask_src(Svc(), "s001", pt, text=["b thing"], diag=diag, near=True, others=[pt])
    assert src == "point" and np.array_equal(m, a_mask) and diag["near"]["on_other"]
    m2, src2 = tg._head_mask_src(Svc(), "s001", pt, text=["b thing"], near=True, others=[])     # 没有其他物体：按附近实例重新定位
    assert src2 == "text_near:b thing" and np.array_equal(m2, b_mask)


def test_cloth_mask_from_the_large_obstacle_fallback_is_rejected():
    """障碍物按大件规则分割得到的整片桌布（多块、实心度低、触及边缘）不登记；规则的整块大件（托盘）照常登记。"""
    import pickplace as pp
    _, cloth = _moved_remote_masks()
    assert pp.implausible_obstacle_mask(cloth) is not None
    assert pp.implausible_obstacle_mask(rect(400, 500, 720, 860)) is None


def test_head_only_dest_pose_needs_overlap_and_a_mask_that_is_not_background():
    """带模型容器的位姿（2026-12-04 11:48 new_4090：托盘的 point 落在桌布上，点提示分到桌布，两条臂的腕部对齐都未采用，重合度 0.17 的
    位姿被采用，水瓶放在托盘外的桌面上）：只来自头部图像时，重合度低于 DEST_HEAD_IOU_MIN、或掩码来自点提示且疑似背景，都不可信；
    有一条臂经腕部对齐即可信；文本提示分到的掩码碎成几块（托盘被其中的物体遮挡）不按背景处理。"""
    import pickplace as pp
    cloth = np.zeros((H, W), bool)                          # 碎成许多小块的桌布花纹（11:48 的掩码 68 块、最大一块占 51%）
    for y in range(500, 900, 12):
        for x in range(0, 500, 12):
            cloth[y:y + 5, x:x + 5] = True
    tray = rect(400, 500, 720, 860)

    def est(iou, left="head"):
        w = "left_wrist 对齐未采用（边线到图像边缘的平均距离 5.4 px 超过 4.0 px），位姿只来自头部图像"
        return {"left": {"source": left, "iou": iou, "warning": None if left == "wrist" else w},
                "right": {"source": "head", "iou": iou - 0.01, "warning": w.replace("left", "right")}}

    why = pp.dest_untrusted(est(0.17), "point", cloth)
    assert why is not None and "重合度 0.17" in why and "疑似背景" in why and "腕部对齐都未采用" in why, why
    why = pp.dest_untrusted(est(0.9), "point", cloth)
    assert why is not None and "疑似背景" in why and "重合度" not in why, why
    assert "重合度 0.30" in pp.dest_untrusted(est(0.30), "text:organizer tray", tray)
    assert pp.dest_untrusted(est(0.9), "text:organizer tray", cloth) is None
    assert pp.dest_untrusted(est(0.9), "point", tray) is None
    assert pp.dest_untrusted(est(0.17, left="wrist"), "point", cloth) is None


# ---------------- 腕部跟踪初始化（init_point）：new_4090 实机初始化帧的回放 ---------------- #
INIT_20261202 = Path(__file__).resolve().parent / "testdata/20261202_init"


class _InitFrameSvc:
    """一次跟踪初始化的回放：腕部图像（快照 m）、按记录的预测区域 ring_uv 求得的腕部位姿；segment_each 返回当时保存的分割结果
    （文本实例在前，之后按点提示的顺序，没有结果的点为空掩码）。"""

    def __init__(self, cal, d, arm, pose6):
        import cv2
        self.calib, self.d = cal, d
        self._w = cv2.cvtColor(cv2.imread(str(d / "wrist.jpg")), cv2.COLOR_BGR2RGB)
        self.snaps = {"m": {"poses": {arm: pose6}, "files": {}}}

    def snap_image(self, sid, cam):
        return self._w

    def segment_each(self, sid, cam, points, text=None):
        import cv2

        def idx(p):
            return int(p.stem.rsplit("_", 1)[1])
        texts = sorted(self.d.glob("sam_text_*.png"), key=idx)
        out = [{"prompt": "text", "mask": cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0} for p in texts]
        for j in range(len(points)):
            p = self.d / f"sam_each_{len(texts) + j}.png"
            out.append({"prompt": "point", "mask": cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) > 0 if p.exists() else np.zeros(self._w.shape[:2], bool)})
        assert all(idx(p) < len(texts) + len(points) for p in self.d.glob("sam_each_*.png")), "候选点数与保存的分割结果不符"
        return out


def _init_replay(name: str, masks: str = "rb"):
    """按 testdata/20261202_init/<name> 重放 init_point。头部掩码与头部外参补偿（pickplace 的 HEAD_FIX，任务记录中没有）按记录的占地
    估计 fp 从会话的头部分割结果中选出并拟合（与 fp 相差 case.json 的 head_fp_err_mm）。返回 (调用 init_point 的函数, case)。

    masks：夹爪掩码。"rb"（当时 new_4090 实际使用的 rb 掩码）：候选点位置与保存的分割结果对应，用于检查候选的判据；
    "new_4090"（该机现在使用的本机掩码，gripper_masks/new_4090）：候选点位置改变、保存的分割结果不再对应，只用于在分割之前
    即作出判断的可见比例。"""
    import cv2
    import json
    import grasp_geom as gg
    pytest.importorskip("robot_utils.calibration")
    d = INIT_20261202 / name
    case = json.loads((d / "case.json").read_text())
    tcp = json.loads((INIT_20261202.parent.parent / "tcp_override_robot_calib_new4090.json").read_text())
    cal = gg.Calib(str(INIT_20261202 / case["calib"]), {a: tcp[a] for a in ("left", "right")})
    arm = case["arm"]
    if case["head_R"] is not None:
        cal.fix_head(arm, np.asarray(case["head_R"], float))
    svc = _InitFrameSvc(cal, d, arm, case["pose6"])
    head = cv2.cvtColor(cv2.resize(cv2.imread(str(d / "head.jpg")), (W, H)), cv2.COLOR_BGR2RGB)
    head_mask = cv2.imread(str(d / "head_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    from types import SimpleNamespace
    gm = None if masks == "rb" else SimpleNamespace(gripper_mask_dir=tg.GRIPPER_MASK_DIR / masks)
    ign = tg.gripper_ignore(gm, arm, *case["width_m"])
    return (lambda: tg.init_point(svc, arm, "m", case["fp"], case["h0"], ign, head_mask, head, h_up=case["h_up"], text=case["text"])), case


@pytest.mark.parametrize("name, masks, why", [
    # 2026-12-02 20:47 / 20:34：初始化帧拍摄时腕部仍在转向目标，遥控器刚进入视野、一部分在两指指尖之后；遥控器自身的掩码覆盖不足，
    # 桌布花纹平移 82 / 76 px 后被选中（记录的选取：面积 11420 / 9456 px 的点候选）。0.4 s 后遥控器完整可见。按本机掩码可见比例为
    # 0.43 / 0.24（按当时的 rb 掩码为 0.68 / 0.48：rb 掩码与本机夹爪相差数十 px，指尖附近的夹爪计入了可见区域）
    ("tv_remote_2047", "new_4090", "可见"),
    ("black_remote_right_2034", "new_4090", "可见"),
    # 2026-12-01 14:20：头部预测偏离眼镜盒 140 px 以上，托盘里的遥控器在配准平移 (−100, −100)（边界）时覆盖 0.93，被选中
    ("grey_glasses_case_1409", "rb", "均不合格"),
])
def test_init_point_declines_frames_without_sufficient_evidence(name, masks, why):
    """证据不足的帧不选（InitError，_Init 换下一帧重试）。三例原做法都选中了桌布花纹或相邻物体（都没有夹到）。"""
    run, case = _init_replay(name, masks)
    with pytest.raises(tg.InitError, match=why) as ei:
        run()
    if why == "可见":
        assert ei.value.data["visible"] < tg.INIT_VIS_MIN
    if name == "grey_glasses_case_1409":
        rec_ = [t for t in ei.value.data["tried"] if t["area"] == case["recorded"]["area"]]
        assert rec_ and rec_[0]["far"] and rec_[0]["prompt"] == "point"


def test_init_point_visibility_depends_on_the_machine_gripper_masks():
    """同一帧按 rb 的掩码与按 new_4090 本机的掩码计算可见比例：rb 的掩码偏离本机夹爪，指尖附近被挡住的部分计入可见区域。"""
    vis = {}
    for masks in ("rb", "new_4090"):
        run, _ = _init_replay("tv_remote_2047", masks)
        try:
            vis[masks] = run()["visible"]
        except tg.InitError as e:
            vis[masks] = e.data["visible"]
    assert vis["new_4090"] < tg.INIT_VIS_MIN <= vis["rb"] and vis["rb"] - vis["new_4090"] > 0.2


@pytest.mark.parametrize("name", [
    "grey_glasses_case_1624",   # 文本候选；另有一个不重叠的点候选也合格（覆盖 0.71、区内 0.95）：点候选不构成歧义
    "thin_remote_1631",         # 文本候选（平移 20 px）；另一只遥控器的文本候选在平移边界（−100, 68）时也相符：边界上的候选不构成歧义
    "tissue_pack_1602",         # 文本候选的配准平移在边界（−100, −92）：文本候选不受边界限制
    "black_remote_1559",        # 普通的点候选（覆盖 0.94，平移 38 px）
    "tv_remote_1802",           # 点候选（得分 0.70）；相邻的纸巾包（点候选，平移 113 px 后覆盖 1.0）平移超过 INIT_POINT_SHIFT_MAX，不构成歧义
])
def test_init_point_keeps_the_recorded_correct_choice(name):
    """2026-12-01 / 02 实机选对（任务完成）的初始化：新规则下选取不变。"""
    run, case = _init_replay(name)
    r = run()
    assert r["prompt"] == case["recorded"]["prompt"] and r["area"] == case["recorded"]["area"]


def test_gripper_ignore_uses_the_mask_directory_of_the_service(tmp_path):
    """gripper_ignore 按 svc.gripper_mask_dir（rb_server --gripper-masks）选用本机的分档掩码，不同目录分别缓存；svc 为 None 时用
    GRIPPER_MASK_DIR（rb 上拍摄）。"""
    import cv2
    from types import SimpleNamespace
    for name, x0 in (("a", 100), ("b", 600)):
        d = tmp_path / name
        d.mkdir()
        for mm in (10, 100):
            m = np.zeros((H, W), np.uint8)
            m[800:, x0:x0 + 200] = 255
            cv2.imwrite(str(d / f"left_{mm:03d}.png"), m)
    ga = tg.gripper_ignore(SimpleNamespace(gripper_mask_dir=tmp_path / "a"), "left", 0.01, 0.01)
    gb = tg.gripper_ignore(SimpleNamespace(gripper_mask_dir=tmp_path / "b"), "left", 0.01, 0.01)
    assert ga[900, 200] and not ga[900, 700] and gb[900, 700] and not gb[900, 200]
    ref = cv2.imread(str(tg.GRIPPER_MASK_DIR / "left_010.png"), cv2.IMREAD_GRAYSCALE) > 0
    g0 = tg.gripper_ignore(None, "left", 0.01, 0.01)
    assert (g0 | ~ref).all() and not (g0 == ga).all()


def test_new4090_gripper_masks_cover_every_width_of_both_arms():
    """new_4090 的掩码目录（start_server.sh 在该机缺省传入）：两臂各 7 档间距与夹爪轮廓用的张开 / 闭合两张，尺寸与腕部图像一致。"""
    import cv2
    d = tg.GRIPPER_MASK_DIR / "new_4090"
    for arm in ("left", "right"):
        ws = sorted(int(p.stem.split("_")[1]) for p in d.glob(f"{arm}_*.png"))
        assert len(ws) == 7 and ws[0] <= 10 and ws[-1] >= 99
        for f in [d / f"{arm}_{w:03d}.png" for w in ws] + [d / f"gripper_mask_{arm}.png", d / f"gripper_mask_{arm}_closed.png"]:
            m = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
            assert m is not None and m.shape == (H, W) and 0.2 < (m > 0).mean() < 0.4, f


def test_obstacle_registration_is_reused_only_while_its_image_region_is_unchanged():
    """只作障碍物的物体本次分割失败时：point 与上一次登记相同、掩码范围内的头部图像没有变化才沿用上一次的掩码；被遮挡（区域内图像变化）、
    point 改过、或本次服务运行中没有登记过时不沿用（2026-12-04 11:28 红色撮箕）。"""
    import pickplace as pp

    class Svc:
        pass

    rng = np.random.default_rng(0)
    img = rng.integers(60, 200, size=(H, W, 3), dtype=np.uint8)
    m = rect(500, 400, 700, 520)
    svc = Svc()
    assert pp.obstacle_reuse(svc, "scoop", [600, 460], img)[0] is None
    pp.obstacle_cache_put(svc, "scoop", [600, 460], m, img, "s001")
    noisy = np.clip(img.astype(np.int16) + rng.integers(-6, 7, size=img.shape), 0, 255).astype(np.uint8)    # 曝光与噪声的微小变化
    got, why = pp.obstacle_reuse(svc, "scoop", [600, 460], noisy)
    assert got is not None and np.array_equal(got, m) and "s001" in why
    occluded = img.copy()
    occluded[380:540, 560:720] = 20                                                          # 机械臂挡住约一半
    assert pp.obstacle_reuse(svc, "scoop", [600, 460], occluded)[0] is None
    assert pp.obstacle_reuse(svc, "scoop", [610, 460], img)[0] is None                      # plan 的 point 改过
    elsewhere = img.copy()
    elsewhere[800:900, 100:300] = 0                                                          # 范围以外的变化不影响
    assert pp.obstacle_reuse(svc, "scoop", [600, 460], elsewhere)[0] is not None
