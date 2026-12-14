"""实拍回归集：用实机试验中保存的图像与任务记录，离线复核依赖真实图像或真实布局的判断（合成世界覆盖不到的部分）。

    testdata/20261118_organizer/   2026-11-18 没有模型的收纳盒试验：4 对“放入前 / 放入后”的快照（两臂都在 home，头部与两个腕部
                                   相机，按格的范围裁剪的 JPEG，共约 0.8 MB）、当时的标定文件、cases.json（快照的法兰位姿与两指间距、
                                   裁剪位置、各格放入之前测得的开口、人工核对的结论）。数据由 rb 上 logs/<会话>/snaps 与任务记录整理而来。
    testdata/20261118_tray_bottle.json   2026-11-18 21:01 水瓶放进托盘 tray7 圆格（任务 20261118_205614__210105_do，左臂）：任务记录中
                                   该件的结果（抓取高度、所选的格、选格余量）与逐帧记录中抓取、释放、下放、松开四帧的关节角与 TCP（约 2 KB）。
                                   由任务记录 run_tray.json 与逐帧记录 bottle_frames.json 裁剪而来；标定沿用 20261118_organizer 中的文件。
    testdata/20261120_length/      2026-11-19 / 20 托盘任务闭环接近阶段的跟踪掩码（8 例，每例至多 17 帧，1 位 PNG，共约 0.5 MB）与各帧的法兰
                                   位姿、头部粗略占地、卷尺真值、当时的估计值（cases.json，含来源目录）。由 scratch/len_study/make_testdata.py
                                   从 rb 上 logs/<会话>/snaps/track_* 与任务记录整理；标定沿用 20261118_organizer。
    testdata/20261119_organizer/   2026-11-19 没有模型的收纳盒试验（rb 会话 20261119_173845、20261119_180821）：3 对“放入前 / 放入后”的
                                   快照（笔 → 笔筒、木块 → 后圆筒、透明水瓶 → 前圆筒；同一会话的快照按同一范围裁剪为 JPEG，含物体放入前在
                                   桌面上的位置）与任务记录中的物体信息（头部掩码轮廓、闭环实测与头部粗略占地、竖直尺寸的下限）；笔筒同一静止
                                   场景 3 次拍摄的开口测量输入（头部掩码与两张腕部图像中选中的掩码，PNG）；同一场景 7 次拍摄的头部点提示候选
                                   （180821_pen_holder_head_cands.npz，约 43 KB，见 cases.json 的 head_select）。共约 0.6 MB，标定沿用 20261118_organizer。

| 用例 | 内容 |
|---|---|
| test_cavity_state_on_real_snapshots | opening.cavity_state：格里是否多了东西、物体表面是否在沿口以下（8 例：3 例落到沿口以下、透明水瓶、看不到的口香糖、3 例没有放入的相邻格） |
| test_protrusion_on_real_snapshots | opening.protrude：放进格的物体是否伸出沿口（笔、木块落到沿口以下且看不到表面：判为没有伸出；透明水瓶：按先验判为伸出，只看图像不能判为没有伸出） |
| test_opening_two_view_fallback_on_real_masks | opening.measure 的两视角回退（笔筒：三视角正常、左腕选错时回退到头部 + 右腕、头部掩码选错时回退不成立） |
| test_cavity_head_mask_excludes_the_outer_wall | 格的头部掩码排除含外壁的掩码（笔筒 7 次拍摄：原做法 3 次选中整个塔体，现在 7 次都选中开口） |
| test_remote_next_to_an_occupied_cup | 第 16 次执行的实际布局（两个圆筒相距 0.9 cm）：格的登记方式对“遥控器立起放进后圆筒”的搬运规划的影响 |
| test_tray_bottle_release_pose_is_rejected_by_the_tilt_limit | 水瓶放进圆格时的释放姿态（瓶身偏离竖直 33°）：按悬挂长度与选格余量的倾斜约束应被拒绝 |
| test_length_estimate_on_real_tracking_frames | 闭环接近的长度估计（8 例实拍跟踪掩码：6 例当时偏大或偏小，2 例当时正确）：一端在图像边界以外或夹爪之下时不得给出偏大的长度，选格尺寸与卷尺真值之差在 −2.0 ~ +1.5 cm 之内 |

    cd rb && CALIB=/tmp/calib_rb.json PYTHONPATH=../../robot_utils/src uv run --no-project --python 3.11 \\
      --with numpy --with pyyaml --with opencv-python-headless --with pin --with scipy --with pytest python -m pytest test_real.py -q -s
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import dest as dst
import grasp_geom as gg
import opening
import pickplace as pp
from poses import OPEN_MARGIN, carry_seq, grasp_height
from test_approach import svc  # noqa: F401

DATA = Path(__file__).resolve().parent / "testdata" / "20261118_organizer"


def _snap(meta: dict, key: str) -> dict:
    """裁剪保存的快照 → 与 Service.snaps 相同的结构。裁剪范围以外填 0：放入前后两幅图像在范围以外相同，不产生变化。"""
    s = meta["snaps"][key]
    W, H = meta["size"]
    images = {}
    for cam, (x0, y0) in s["crops"].items():
        crop = cv2.cvtColor(cv2.imread(str(DATA / f"{key}_{cam}.jpg")), cv2.COLOR_BGR2RGB)
        img = np.zeros((H, W, 3), np.uint8)
        img[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
        images[cam] = img
    return {"images": images, "files": {cam: {} for cam in images}, "poses": s["poses"], "grippers": s["grippers"]}


def test_cavity_state_on_real_snapshots():
    """放入前后的实拍图像：落到沿口以下的物体（蓝色眼镜盒、黑色遥控器、木块）判为多了东西、物体表面在沿口以下；高出沿口约 6 cm 的
    透明水瓶判为多了东西，但瓶身检测不到、瓶盖不在开口的投影内，不给出物体表面（不能据此判为没有高出沿口）；落进深筒看不到的
    口香糖、同一对快照中没有放入的相邻格：没有变化。"""
    pytest.importorskip("pinocchio")
    meta = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
    cal = gg.Calib(str(DATA / meta["calib"]), json.loads((Path(__file__).resolve().parent / "tcp_override_unified.json").read_text()))
    cache: dict = {}
    for c in meta["cases"]:
        snaps = {k: cache.setdefault(k, _snap(meta, k)) for k in (c["before"], c["after"])}
        stub = SimpleNamespace(calib=cal, snaps=snaps, snap_image=lambda sid, cam, s=snaps: s[sid]["images"][cam], gripper_masks={},
                               gripper_masks_closed={})
        cv_ = c["cavity"]
        est = {c["arm"]: {"centre": np.array(cv_["centre"]), "axis": np.array(cv_["axis"]), "length": cv_["length"], "width": cv_["width"],
                          "height": cv_["rim_h"] - opening.RIM_MARGIN}}
        st = opening.cavity_state(stub, c["before"], c["after"], est, z_max=0.15, arms=(c["arm"], "right" if c["arm"] == "left" else "left"))
        sf = st["surface"]
        print(f"{c['name']}：占用 {st['occupied']}，物体表面 {sf}，变化比例 {({k: v['changed'] for k, v in st['views'].items()})}")
        assert st["occupied"] is c["occupied"], (c["name"], st)
        if c["expect"] == "below":
            assert sf is not None and sf["score"] >= opening.TRI_MIN and sf["top"] <= -opening.BELOW_MARGIN, (c["name"], sf)
        else:
            assert sf is None, (c["name"], sf)
        if c["expect"] == "none":                           # 没有放入的相邻格：各视角都没有变化
            assert all(v["changed"] == 0.0 for v in st["views"].values()), (c["name"], st["views"])


DATA19 = Path(__file__).resolve().parent / "testdata" / "20261119_organizer"


def _snap_from(data: Path, meta: dict, key: str) -> dict:
    """同 _snap，数据目录为 data；没有裁剪图像的快照（只用于开口测量）图像为全 0。"""
    s = meta["snaps"][key]
    W, H = meta["size"]
    images = {}
    for cam in ("head", "left_wrist", "right_wrist"):
        img = np.zeros((H, W, 3), np.uint8)
        if cam in s["crops"]:
            x0, y0 = s["crops"][cam]
            crop = cv2.cvtColor(cv2.imread(str(data / f"{key}_{cam}.jpg")), cv2.COLOR_BGR2RGB)
            img[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
        images[cam] = img
    return {"images": images, "files": {cam: {} for cam in images}, "poses": s["poses"], "grippers": s["grippers"]}


def _calib19(meta: dict):
    return gg.Calib(str((DATA19 / meta["calib"]).resolve()), json.loads((Path(__file__).resolve().parent / "tcp_override_unified.json").read_text()))


def test_protrusion_on_real_snapshots():
    """2026-11-19 放进格之后的检查（放入前后的实拍）：
      笔（白色笔身、黑色笔帽，约 14 cm）立起放进笔筒后掉进筒里，笔帽在沿口以下、头部图像中透过开口看得到；木块平放进后圆筒落到底，
      三路都看不到。两者都看不到物体表面（surface 为 None），此前保留按松开时的位置计的上界（笔 32.3 cm，挡住了相邻圆筒的水瓶）。
      沿口以上的柱体在三个视角中都没有两个视角一致的物体本身变化 → 判为没有伸出（依据：图像）。
      透明水瓶（17.7 cm）放进前圆筒（沿口 13.2 cm）：竖直尺寸的下限 17 cm 高于沿口 → 判为伸出（依据：先验）；不看先验时柱体有大量
      明暗变化、闭环实测明显小于头部粗略占地（疑似透明），只看图像也不能判为没有伸出。"""
    pytest.importorskip("pinocchio")
    meta = json.loads((DATA19 / "cases.json").read_text(encoding="utf-8"))
    cal = _calib19(meta)
    cache: dict = {}
    for c in meta["cases"]:
        snaps = {k: cache.setdefault(k, _snap_from(DATA19, meta, k)) for k in (c["before"], c["after"])}
        stub = SimpleNamespace(calib=cal, snaps=snaps, snap_image=lambda sid, cam, s=snaps: s[sid]["images"][cam], gripper_masks={},
                               gripper_masks_closed={})
        cv_, ob = c["cavity"], c["object"]
        est = {c["arm"]: {"centre": np.array(cv_["centre"]), "axis": np.array(cv_["axis"]), "length": cv_["length"], "width": cv_["width"],
                          "height": cv_["rim_h"] - opening.RIM_MARGIN}}
        om = np.zeros((meta["size"][1], meta["size"][0]), np.uint8)
        cv2.fillPoly(om, [np.asarray(ob["head_contour"], np.int32)], 1)
        st = opening.cavity_state(stub, c["before"], c["after"], est, z_max=0.15, arms=(c["arm"], "right" if c["arm"] == "left" else "left"),
                                  obj_mask=om > 0)
        # 竖直尺寸与是否疑似透明：与 pickplace.run 的 cavity_check 相同的取法
        v_lo = float(ob["vert_min"])
        v_hi = max(v_lo, max(ob["estimate_cm"] + ob["head_fp_cm"]) / 100.0 if ob["upright"] else float(ob["height_upper"]))
        see = max(ob["estimate_cm"]) < opening.SEE_THROUGH * min(ob["head_fp_cm"])
        pr = opening.protrude(st, cv_["rim_h"], v_lo, v_hi, see_through=see)
        print(f"{c['name']}：{pr}，柱体 {st['column']}，物体表面 {st['surface']}")
        assert pr["protrude"] == c["expect"], (c["name"], pr, st["column"])
        if c["expect"] == "no":
            assert pr["basis"] == "image" and st["surface"] is None and st["column"]["support"] == 0 and not see, (c["name"], pr)
        else:                                               # 透明水瓶：先验；只看图像不能判为没有伸出
            assert pr["basis"] == "prior" and abs(pr["top_min"] - v_lo) < 1e-9 and see, pr
            img_only = opening.protrude(st, cv_["rim_h"], 0.0, 0.0, see_through=False)
            assert img_only["protrude"] != "no", img_only


def test_opening_two_view_fallback_on_real_masks():
    """2026-11-19 笔筒（开口约 11.9 × 11.7 cm，沿口 14.2 cm）同一静止场景的 3 次拍摄，腕部分割的输入按当时选中的掩码回放：
      s002 三视角正常：沿口 14.2 cm，与此前的结果相同；
      s003 左腕选中整个左侧塔体（与预测区域的重合度 0.28），三视角平均 0.46 < 0.5：剔除左腕，头部 + 右腕在 14.0 cm 处重合度 0.84；
           右腕被夹爪截断，尺寸取头部足迹（比实际窄，偏保守）；
      s005 头部点提示分到整个塔体、左腕选中同一塔体（两者在 9.8 cm 处 0.66）：回退不成立（采用时沿口低 4 cm），由 run 重新拍摄后重测。"""
    pytest.importorskip("pinocchio")
    meta = json.loads((DATA19 / "cases.json").read_text(encoding="utf-8"))
    cal = _calib19(meta)
    got = {}
    for c in meta["measure"]:
        snaps = {c["snap"]: _snap_from(DATA19, meta, c["snap"])}
        mk = {cam: cv2.imread(str(DATA19 / f), cv2.IMREAD_GRAYSCALE) > 0 for cam, f in c["masks"].items()}
        stub = SimpleNamespace(calib=cal, snaps=snaps, snap_image=lambda sid, cam, s=snaps: s[sid]["images"][cam], gripper_masks={},
                               gripper_masks_closed={},
                               segment=lambda sid, cam, text=None, point=None, m=mk: [{"mask": m[cam], "score": 0.9, "prompt": "text" if text else "point"}])
        m = opening.measure(stub, c["snap"], mk["head"], tuple(c["h_range"]), text=["square holder", "box"])
        got[c["expect"]] = sm = opening.summary(m)
        print(c["name"], sm)
    a, b, f = got["three_view"], got["two_view"], got["fail"]
    assert a["ok"] and a["mode"] == "three_view" and a.get("fallback") is None and abs(a["rim_cm"] - 14.2) <= 0.3, a
    assert all(abs(x - y) <= 0.5 for x, y in zip(a["left"]["size_cm"], (11.9, 11.7))), a["left"]
    assert b["ok"] and b["mode"] == "two_view" and b["pair"] == ["right", "head"] and b["fallback"]["dropped"] == "left_wrist", b
    assert abs(b["rim_cm"] - 14.2) <= 0.6 and b["views"]["left_wrist"].get("dropped") and b["left"]["source"] == "head", b
    for arm in ("left", "right"):                           # 头部足迹：长边与实际相差 ≤ 6 mm，短边不大于实际（偏保守）
        L_, W_ = b[arm]["size_cm"]
        assert abs(L_ - 11.9) <= 0.6 and W_ <= 11.7 + 0.3, (arm, b[arm])
    assert not f["ok"] and f["fallback"] is not None and not f["fallback"]["ok"], f


def test_cavity_head_mask_excludes_the_outer_wall():
    """2026-11-19 笔筒（开口约 11.9 × 11.7 cm、沿口 14.2 cm）同一场景 7 次拍摄的头部点提示，按当时的分割结果回放（cases.json 的 head_select）：
      原做法（5 个点提示中取面积最大者）：s001 / s005 / s008 选中整个左侧塔体（约 2.8 万 ~ 3.3 万 px，含前方外壁）；
      格的规则（rim_lo = 沿口高度下限 11 cm，排除含外壁点的掩码，target._head_mask_src）：7 次都选中开口（面积 < 1 万 px，与 s002 的
      开口掩码重合度 ≥ 0.8）；s008 的 5 个点提示都是塔体，由以外壁点为负点的点提示得到开口。"""
    pytest.importorskip("pinocchio")
    import target as tg
    meta = json.loads((DATA19 / "cases.json").read_text(encoding="utf-8"))
    hs = meta["head_select"]
    cal = _calib19(meta)
    W, H = meta["size"]
    z = np.load(DATA19 / hs["file"])
    mask = lambda k: np.unpackbits(z[k])[:H * W].reshape(H, W) > 0  # noqa: E731
    ref = cv2.imread(str(DATA19 / hs["ref_mask"]), cv2.IMREAD_GRAYSCALE) > 0
    pt, wall = hs["point"], tuple(hs["wall_uv"])
    stub = SimpleNamespace(calib=cal)
    assert tg._wall_uv(stub, pt, hs["rim_lo"]) == wall                       # 外壁点与录制负点提示时相同
    iou = lambda a, b: float((a & b).sum()) / float((a | b).sum())  # noqa: E731
    for s in hs["snaps"]:
        calls = []

        def segment(sid, cam, text=None, point=None, neg=None, s=s):
            if text is not None:                            # 文本实例（整个收纳盒、别处的物体）都不合格，回放中省略
                return []
            d = [round(point[0] - pt[0]), round(point[1] - pt[1])]
            calls.append("neg" if neg else tuple(d))
            if neg:
                assert d == [0, 0] and [list(map(round, q)) for q in neg] == [list(wall)], (point, neg)
                return [{"mask": mask(f"{s}_neg"), "score": 1.0}]
            return [{"mask": mask(f"{s}_p{hs['offsets'].index(d)}"), "score": 1.0}]

        stub.segment = segment
        old, _ = tg._head_mask_src(stub, s, pt, text=["square holder", "box"])
        diag: dict = {}
        new, src = tg._head_mask_src(stub, s, pt, text=["square holder", "box"], diag=diag, rim_lo=hs["rim_lo"])
        cv_ = diag["cavity"]
        print(s, "原做法", int(old.sum()), "新做法", int(new.sum()), cv_["how"], "与 s002 的开口重合度", round(iou(new, ref), 3), "候选", cv_["areas"], cv_["walled"])
        assert src == "point" and not new[wall[1], wall[0]] and new.sum() < 10000 and iou(new, ref) >= 0.8, (s, cv_)
        assert (old.sum() > 25000) == (s in ("s001", "s005", "s008")), (s, int(old.sum()))   # 原做法：这 3 次选中塔体
        assert all(w_ == (a_ > 25000) for a_, w_ in zip(cv_["areas"], cv_["walled"])), cv_     # 塔体都含外壁点，开口都不含
        assert cv_["how"] == ("point_neg" if s == "s008" else "point") and ("neg" in calls) == (s == "s008"), (s, cv_, calls)


# 第 16 次执行（20261118_183001__183024_do）的任务记录：右臂基座系。遥控器平放在桌面上，要立起放进后圆筒；前圆筒里刚放入眼镜盒
ARM = "right"
ORG_AXIS = [-0.92327, -0.38411, 0.00463]
ORG_PARTS = [([-0.29471, -0.22697, -0.01452], 0.10533, 0.29022), ([-0.39519, -0.25967, -0.01402], 0.10533, 0.27092),
             ([-0.49243, -0.30015, -0.01353], 0.10533, 0.27114)]          # 收纳盒占地的三段（opening.footprint）
CUP_BACK = {"centre": [-0.40493, -0.19031, -0.01398], "axis": [-0.71194, -0.70223, 0.00366], "length": 0.08652, "width": 0.08652,
            "height": 0.136, "height_upper": 0.141}
CUP_FRONT_HEAD = {"name": "cup_front", "h_up": 0.125, "soft": False, "foot": [-0.43751, -0.12295, -0.01384], "radius": 0.06,
                  "axis": [0.9687, -0.24819, -0.00471], "length": 0.12, "width": 0.12}        # 当时按头部图像粗定位登记的前圆筒
CUP_FRONT_LEFT = {"centre": [-0.32767, 0.34361, -0.01028], "length": 0.08684, "width": 0.08684, "rim": 0.129}   # 左臂基座系中测得的开口
REMOTE = {"centre": [-0.32148, 0.07589, -0.01445], "axis": [-0.2714, -0.96247, 0.00155], "length": 0.125, "width": 0.036}


def test_remote_next_to_an_occupied_cup(svc):  # noqa: F811
    """实际布局：两个 Ø8.6 cm 的圆筒中心相距约 9.5 cm。
      按头部图像粗定位单独登记前圆筒（当时的做法）：遥控器的下放被拒绝（直线路径上 TCP 经过 cup_front），与实机记录一致；
      格不单独登记、前圆筒里的物体已落到沿口以下（不登记）：可以规划；
      前圆筒里的物体高出沿口 2 cm（按开口登记）：夹爪水平下放时本体从它上方经过，被拒绝——判断物体是否落到沿口以下决定了相邻格放不放得进。"""
    cal, n, a = svc.calib, svc.calib.table_n[ARM], svc.arm(ARM)
    foot = lambda p: np.asarray(p, float) - cal.height_of(ARM, np.asarray(p, float)) * n  # noqa: E731
    e = {"centre": foot(REMOTE["centre"]), "axis": np.asarray(REMOTE["axis"], float), "length": REMOTE["length"], "width": REMOTE["width"],
         "height": 0.02, "height_top": 0.02, "height_upper": 0.04}
    c = e["centre"]
    c_dir = np.cross(n, e["axis"])
    R = cal.approach_R(ARM, c + 0.02 * n, float(np.arctan2(c_dir[1], c_dir[0])), 0.0)       # 从上方夹住，开合方向横跨遥控器的宽度
    h_g = grasp_height(e, R, n)
    base_w = min(float(a.backend.gripper_max_width_m), e["width"] + 2 * OPEN_MARGIN)
    h_below = 0.5 * e["length"] + pp.UPRIGHT_MARGIN
    est_back = dict(CUP_BACK, centre=foot(CUP_BACK["centre"]), axis=np.asarray(CUP_BACK["axis"], float))
    parent = {"name": "organizer", "foot": foot(ORG_PARTS[1][0]), "axis": np.asarray(ORG_AXIS, float), "length": 0.316, "width": 0.29, "h_up": 0.17}
    dest = dst.cavity("cup_back", est_back, parent, n)
    organizer = [{"name": "organizer", "h_up": 0.17, "soft": False, "foot": foot(p), "radius": 0.5 * float(np.hypot(L, W)),
                  "axis": np.asarray(ORG_AXIS, float), "length": L, "width": W} for p, L, W in ORG_PARTS]
    cf = foot(np.asarray(cal.to_arm("left", ARM, [np.asarray(CUP_FRONT_LEFT["centre"], float)]), float)[0])
    est_front = {"centre": cf, "axis": est_back["axis"], "length": CUP_FRONT_LEFT["length"], "width": CUP_FRONT_LEFT["width"]}
    assert 0.085 < float(np.linalg.norm(cf - est_back["centre"])) < 0.105              # 两个圆筒的中心距
    box_obs = {"name": "cup_back", "foot": est_back["centre"], "axis": est_back["axis"], "length": est_back["length"],
               "width": est_back["width"], "h_up": est_back["height_upper"]}
    q_pre = np.asarray(svc.plan(ARM, cal.flange_for_R(ARM, c + (h_g + 0.06) * n, R))["q_to"], float)
    a.move_j(np.append(q_pre, float(np.asarray(a.get_joints(), float)[7])), wait=True)  # 停在预抓取位（闭环接近结束时的位置）

    def plan(extra: list) -> dict:
        obstacles = organizer + extra
        svc.path_obstacles, svc.path_extra = obstacles + [box_obs], [box_obs]
        # 立起后遥控器保持竖直（每侧余量取 TILT_SAFE，不允许倾斜）：与当时的释放姿态（夹爪水平）相同，只比较登记方式的影响。
        # 允许按余量倾斜时，向远离前圆筒一侧倾斜的释放姿态可以避开粗定位登记的大范围，结果随逆解的随机起点而变
        pl = pp.slot_place(svc, ARM, dest, 0, [None], e, R, h_g, upright=True, below=h_below, margins=[pp.TILT_SAFE])
        return carry_seq(svc, ARM, c, R, h_g, dest, 0, obstacles, width=base_w, extent=e["length"], slot=0, place=pl)

    old = plan([dict(CUP_FRONT_HEAD, foot=foot(CUP_FRONT_HEAD["foot"]), axis=np.asarray(CUP_FRONT_HEAD["axis"], float))])
    assert old["err"] and "经过 cup_front（被夹持物体）" in old["err"], old["err"]     # 立起的遥控器（悬挂段）经过前圆筒
    free = plan([])
    assert free["err"] is None and free.get("stand") is not None, free["err"]
    held = plan([dst.held_obstacle("glasses_case", "cup_front", est_front, CUP_FRONT_LEFT["rim"] + 0.02 + 0.01)])
    assert held["err"] and "glasses_case（在 cup_front 内）（夹爪本体）" in held["err"], held["err"]
    print("实际布局：原登记", old["err"][:60], "｜不单独登记：可规划｜格里的物体高出沿口 2 cm：", held["err"][:90])


BOTTLE = Path(__file__).resolve().parent / "testdata" / "20261118_tray_bottle.json"


def test_tray_bottle_release_pose_is_rejected_by_the_tilt_limit():
    """2026-11-18 21:01 水瓶（Ø6.5 cm、高约 20.5 cm，从瓶颈处顶部下抓，TCP 距桌面 15.5 cm）放进 tray7 的圆格（Ø87 mm）：按记录的
    关节角做正运动学，抓取时的竖直轴在释放位、下放位、松开后偏离竖直 32~35°，瓶底相对 TCP 正下方水平偏离 8 cm 以上，与实机现象
    （瓶底没进孔，松开后翻出托盘）一致。按 slot_place 的约束（落定模型与沿口截面：插入约 10.6 cm；每侧余量按当时的估计 19.5 mm、按实物
    11 mm），允许的偏离只有约 7° / 4.8°（此前按“悬挂长度项”为 6.5° / 3.3°），这一释放姿态被拒绝；由抓取姿态导出的释放候选（poses.keep_cands）都在允许范围内，且瓶底对准格的中心。"""
    pytest.importorskip("pinocchio")
    from robot_utils import ArmSide
    from robot_utils.ik.pinocchio_clik import PinocchioCLIK

    import poses as ps

    d = json.loads(BOTTLE.read_text(encoding="utf-8"))
    cal = gg.Calib(str(DATA / "rb_calibration_20261116_grasp.yaml"), json.loads((Path(__file__).resolve().parent / "tcp_override_unified.json").read_text()))
    arm, n = d["arm"], cal.table_n[d["arm"]]
    fk = PinocchioCLIK(ArmSide(arm), table_z=None).fk
    T = {k: fk(np.asarray(f["joints"], float)).homogeneous for k, f in d["frames"].items()}
    Rg = T["夹紧（抓取位）"][:3, :3]
    h_g = float(d["result"]["grasp_height"])
    assert abs(cal.height_of(arm, cal.tcp_of(arm, gg.T_to_pose(T["夹紧（抓取位）"]))) - h_g) < 0.003      # 标定与记录一致
    assert abs(np.degrees(np.arccos(-Rg[:, 0] @ n)) - 4.7) < 0.2                               # 抓取时接近方向偏离竖直 4.7°
    down = Rg.T @ (-n)
    # 当时的约束（实际为 None）与按实物尺寸的约束
    slot = {"length": 0.087, "width": 0.087, "shape": "round", "centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "rim_h": 0.1197,
            "floor_h": 0.0038, "id": 6}
    dest = {"name": "tray", "kind": "container", "release": "lower", "slots": [slot]}
    svc_ = SimpleNamespace(calib=cal)
    e_run = {"centre": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]), "length": d["estimate"]["length"], "width": d["estimate"]["width"],
             "height": d["estimate"]["height"], "height_top": d["estimate"]["height_top"]}
    lim = {}
    for tag, margin in (("估计", d["slot_event"]["margin_mm"] / 1e3), ("实物", 0.5 * (0.087 - d["object"]["diameter_m"]))):
        pl = pp.slot_place(svc_, arm, dest, 0, [None], e_run, Rg, h_g, margins=[margin])
        lim[tag] = float(pl["tilt_max"])
    assert 6.0 < np.degrees(lim["估计"]) < 7.6 and 4.0 < np.degrees(lim["实物"]) < 5.3, {k: np.degrees(v) for k, v in lim.items()}
    for k in ("释放位（下放前）", "下放位（松开前）", "松开后"):
        v = T[k][:3, :3] @ down
        dev = float(np.arccos(np.clip(-v @ n, -1.0, 1.0)))
        off = h_g * float(np.linalg.norm(v - (v @ n) * n))
        print(f"{k}：瓶身偏离竖直 {np.degrees(dev):.1f}°，瓶底相对 TCP 水平偏离 {off * 100:.1f} cm")
        assert 30.0 < np.degrees(dev) < 37.0 and off > 0.075
        assert dev > lim["估计"] + np.radians(20.0)                          # 新约束下不会被采用
    # 由抓取姿态导出的释放候选：瓶身偏离不超过允许值，瓶底在格中心正下方
    t_d = cal.tcp_of(arm, gg.T_to_pose(T["释放位（下放前）"]))
    cands = ps.keep_cands(SimpleNamespace(calib=cal), arm, t_d, pl["hang"], ps.keep_dirs(pl, Rg, n, 0.3), u=pl["hang_u"])
    assert cands
    for _, _, pose in cands:
        Tc = gg.pose_to_T(pose)
        v = Tc[:3, :3] @ down
        assert np.degrees(np.arccos(np.clip(-v @ n, -1.0, 1.0))) <= np.degrees(lim["实物"]) + 1e-6
        bottom = cal.tcp_of(arm, pose) + h_g * v
        d_ = bottom - t_d
        assert float(np.linalg.norm(d_ - (d_ @ n) * n)) < 1e-6


BLOCK = Path(__file__).resolve().parent / "testdata" / "20261119_tray_block.json"


OLD_TO_USER = {0: 1, 1: 2, 2: 5, 3: 3, 4: 4, 5: 6, 6: 7}    # tray7 旧格号 → 用户的编号（2026-12-01 16:03 起）；此前的任务记录为旧格号


def _tray_from_slot(box: dict, n) -> dict:
    """由任务记录中一个格的位姿（臂基座系）与 tray7 模型恢复整个托盘的 dest。记录早于 2026-12-01 16:03，格号按 OLD_TO_USER 换算。"""
    import dest_model
    mdl = dest_model.load("tray7")
    ms = next(s for s in mdl["slots"] if int(s["id"]) == OLD_TO_USER[int(box["id"])])
    a = np.radians(float(ms["angle_deg"]))
    s_ax = np.asarray(box["axis"], float) - (np.asarray(box["axis"], float) @ n) * n
    s_ax /= np.linalg.norm(s_ax)
    x = np.cos(a) * s_ax - np.sin(a) * np.cross(n, s_ax)
    origin = np.asarray(box["centre"], float) - (ms["centre"][0] * x + ms["centre"][1] * np.cross(n, x)) / 1e3
    return dst.from_model("tray", mdl, origin, x, n)


def test_tray_block_release_keeps_off_the_joint_limits(svc):  # noqa: F811
    """2026-11-19 木块（6.6 × 2.9 × 2.5 cm，左臂，倾角 −15° 抓取）放进 tray7 的窄条格（记录中为旧格号 6，用户的编号为 7）：实机的释放位解 j7 = −90°（限位），关节变化 188°，停稳后
    读数略超限位，下放的直线规划被拒绝（JointLimitError），物体在格上方松开。按记录的估计、抓取姿态、格位姿与障碍物离线重算搬运序列：
    采用的释放位、抬起位每个关节距限位不少于 LIMIT_PAD（否则在规划阶段拒绝），释放位到下放位的直线可规划。离线复现中只绕开合方向倾斜的
    10 个释放候选只有 j7 贴限位者可达，可行的释放姿态来自绕物体长边的横滚候选。"""
    from poses import LIMIT_PAD, joint_room
    from motion import line_path
    d = json.loads(BLOCK.read_text(encoding="utf-8"))
    arm = d["arm"]
    cal, n, a = svc.calib, svc.calib.table_n[d["arm"]], svc.arm(d["arm"])
    foot = lambda p: np.asarray(p, float) - cal.height_of(arm, np.asarray(p, float)) * n  # noqa: E731
    e = {k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in d["estimate"].items()}
    e["vlm"] = (0.015, 0.035)
    c = foot(d["final_rect_centre"])
    tilt, psi = d["pose_key"]
    R = cal.approach_R(arm, c + (e["height_upper"] + 0.04) * n, float(psi), float(np.radians(tilt)), about_c=True)
    h_g = float(d["grasp_height"])
    dest = _tray_from_slot(d["slot_box"], n)
    slot = next(i for i, s in enumerate(dest["slots"]) if s["id"] == OLD_TO_USER[int(d["slot_box"]["id"])])
    obstacles = [{k: (np.asarray(v, float) if isinstance(v, list) else v) for k, v in o.items()} for o in d["obstacles"]]
    box_obs = {"name": "tray", "foot": dest["centre"], "axis": dest["axis"], "length": dest["length"], "width": dest["width"], "h_up": dest["rim_max"]}
    svc.path_obstacles, svc.path_extra = obstacles + [box_obs], [box_obs]
    q_pre = np.asarray(svc.plan(arm, cal.flange_for_R(arm, c + (h_g + 0.06) * n, R))["q_to"], float)
    a.move_j(np.append(q_pre, float(np.asarray(a.get_joints(), float)[7])), wait=True)
    f = dst.slot_fits(dict(dest, slots=[dest["slots"][slot]]), e["length"], e["width"], dst.FIT_MARGIN_MIN)[0]
    pl = pp.slot_place(svc, arm, dest, slot, f["alongs"], e, R, h_g, margins=f["margins"])
    cs = carry_seq(svc, arm, c, R, h_g, dest, 0, obstacles, width=e["width"] + 2 * OPEN_MARGIN, extent=e["length"], slot=slot, place=pl)
    print("木块 → 格 7：", cs["err"] or cs["release"])
    if cs["err"] is None:
        assert float(np.min(joint_room(svc, arm, cs["qs"][0]))) >= LIMIT_PAD - 1e-9          # 抬起位
        assert float(np.min(joint_room(svc, arm, cs["qs"][-1]))) >= LIMIT_PAD - 1e-9        # 释放位
        assert cs.get("low") is not None
        assert len(line_path(svc, arm, cs["low"], q_from=cs["qs"][-1], obstacles=[], below=cs["hang"])) > 5
    else:
        assert "不通过" in cs["err"]


def test_line_path_plans_from_a_seed_on_the_joint_limit(svc):  # noqa: F811
    """直线规划的起点关节角在限位上或因读数误差略超限位（2026-11-19 木块：j7 = −1.5708，限位 −1.570797）：夹回限位以内再规划，不再因
    robot_utils plan_l 的 seed 检查直接放弃下放；move_line 先以关节运动移到夹回后的起点，再下发直线路径。"""
    from motion import LIMIT_INSET, line_path, move_line
    arm = "left"
    cal, n, a = svc.calib, svc.calib.table_n[arm], svc.arm(arm)
    lim = np.asarray(a.backend.joint_limits, float)
    q_edge = np.radians([-1.0, 77.0, 51.0, -43.0, 81.0, -35.0, -90.0])     # 离线复现木块释放位时求得的解（j7 在限位上）
    q_edge[6] = lim[6, 0] - 3e-5                                # 略超下限（读数误差）
    pose0 = np.asarray(a.fk_pose(np.append(q_edge[:6], lim[6, 0])), float)
    assert 0.1 < cal.height_of(arm, cal.tcp_of(arm, pose0)) < 0.45
    t0, R0 = cal.tcp_of(arm, pose0), gg.pose_to_T(pose0)[:3, :3]
    pose1 = cal.flange_for_R(arm, t0 - 0.05 * n, R0)
    path = line_path(svc, arm, pose1, q_from=q_edge, obstacles=[])
    assert len(path) > 5 and float(np.min(path[:, 6] - lim[6, 0])) >= -1e-9
    a.backend._q = q_edge.copy()                                # Mock：当前读数略超限位
    a.backend._q_target = q_edge.copy()
    svc.path_obstacles = []
    r = move_line(svc, arm, pose1, 0.2)
    assert r["points"] > 5 and float(np.linalg.norm(cal.tcp_of(arm, a.get_pose()) - (t0 - 0.05 * n))) < 0.003
    assert np.asarray(a.get_joints(), float)[6] >= lim[6, 0] - 1e-9 and LIMIT_INSET > 0


DATA_LEN = Path(__file__).resolve().parent / "testdata" / "20261120_length"


def test_length_estimate_on_real_tracking_frames():
    """2026-11-19 / 20 实机任务中闭环接近的跟踪掩码与位姿，离线重放估计器（estimate.CuboidEstimator）与选格尺寸（pickplace.fit_size）。

    当时的结果：20.0 cm 的电视遥控器被估计为 24.5、27.7 cm（“没有放得进的空放置位”），16.0 cm 的浅蓝眼镜盒为 19.3 cm；另有两例
    偏小（14.5 cm 的细长遥控器 12.0 cm、眼镜盒 11.8 cm）。偏大的三例中物体的一端在腕部图像边界以外或夹爪本体之下：沿该方向加长
    模型不改变重合度，坐标搜索把这一端越推越远（estimate.py「不可观测的方向」）。
    对照两例（名称以 _ok 结尾）是同一只电视遥控器当时估计正确的任务：四例的尺寸都只由最初两个视角（初始化帧与第 1 个跟踪帧）决定，
    之后各帧因截断只更新位置；正确的两例中这两个视角至少有一个看到整件物体（跟踪在机械臂还在高处时开始，或初始化帧中物体完整），
    偏大的两例跟踪开始时机械臂已到预抓取位，20 cm 的遥控器占图像高度的八成，一端贴着图像边界或在夹爪本体之下。
    断言：估计的长度不超过卷尺真值 1.5 cm；选格尺寸（与头部粗略占地合并后）与真值之差在 −2.0 ~ +1.5 cm 之内；B 例（初始化帧被图像
    边界截断、之后近端在夹爪之下）的长度须标为没有被约束（length_open）。纸巾包没有卷尺真值（长约 16 cm），只检查上界。"""
    pytest.importorskip("pinocchio")
    from estimate import CuboidEstimator
    from target import gripper_ignore

    meta = json.loads((DATA_LEN / "cases.json").read_text(encoding="utf-8"))
    cal = gg.Calib(str((DATA_LEN / meta["calib"]).resolve()), json.loads((Path(__file__).resolve().parent / "tcp_override_unified.json").read_text()))
    stub = SimpleNamespace(gripper_masks={}, gripper_masks_closed={})
    for c in meta["cases"]:
        arm, fp = c["arm"], c["fp"]
        est = CuboidEstimator(cal, arm, fp["centre"], fp["length"], fp["width"], fp["axis"], c["h0"], ignore=gripper_ignore(stub, arm, 0.0, 0.1))
        r = None
        for f in c["frames"]:
            mask = cv2.imread(str(DATA_LEN / f["mask"]), cv2.IMREAD_GRAYSCALE) > 0
            w = f["width_mm"] / 1e3
            r = est.add(np.array(f["pose"]), mask, ignore=gripper_ignore(stub, arm, w, w))
        L, W, info = pp.fit_size(r, fp)
        truth = c["truth_cm"][0] / 100.0
        print(f"{c['name']}：真值 {c['truth_cm'][0]:.1f} cm，当时 {c['recorded']['servo_cm'][0]:.1f} cm，估计 {r['length'] * 100:.1f} × {r['width'] * 100:.1f} cm"
              f"（长度{'未' if r['length_open'] else '已'}约束，{r['n_views']} 个视角），头部 {fp['length'] * 100:.1f} cm，选格 {L * 100:.1f} × {W * 100:.1f} cm（{info['src']}）")
        assert r["length"] <= truth + 0.015, (c["name"], r["length"])
        assert L <= truth + 0.015, (c["name"], L)
        if c["truth_exact"]:
            assert L >= truth - 0.02, (c["name"], L)
        if c["name"] == "tv_remote_right_1120":
            assert r["length_open"] and info["open"] == ["length"], (r["length_open"], info)
