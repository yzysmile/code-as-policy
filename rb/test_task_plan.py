"""任务序列（plan）格式校验与能力检查的离线测试，不依赖机械臂与 numpy。

    cd rb && uv run --no-project --python 3.11 --with pytest python -m pytest test_task_plan.py -q
"""

from __future__ import annotations

import copy
import json

import pytest

import task_plan as tp

PLAN = {
    "instruction": "把水瓶和毛绒玩具放进篓子",
    "objects": [{"name": "basket", "text": "white basket", "point": [230, 636], "height_cm": [10, 14]},
                {"name": "bottle", "text": ["water bottle", "bottle"], "point": [280, 820], "height_cm": [14, 22], "force_n": 3},
                {"name": "plush", "text": "plush toy", "point": [461, 700], "soft": True}],
    "tasks": [{"pick": "bottle", "place_in": "basket"}, {"pick": "plush", "place_in": "basket"}],
    "before": [["bottle", "plush"]],
}


def errors(**changes):
    plan = copy.deepcopy(PLAN)
    plan.update(changes)
    return tp.validate(plan)


def obj(**fields):
    """在 bottle 上改动或增加字段后的 objects。"""
    objs = copy.deepcopy(PLAN["objects"])
    objs[1].update(fields)
    return objs


def test_valid_plan_and_conversion():
    assert tp.validate(PLAN) == [] and tp.unsupported(PLAN) == []
    objects, tasks, before = tp.to_run(PLAN)
    assert objects == PLAN["objects"]                      # 字段名与 pickplace.run 一致，原样传递
    assert tasks == [{"pick": "bottle", "place_in": "basket"}, {"pick": "plush", "place_in": "basket"}]
    assert before == [["bottle", "plush"]]
    minimal = {"objects": [{"name": "a", "point": [10, 10]}, {"name": "b", "point": [50, 50]}], "tasks": [{"pick": "a", "place_in": "b"}]}
    assert tp.validate(minimal) == [] and tp.to_run(minimal)[2] == []


def test_structure_errors():
    assert tp.validate([]) and tp.validate({"objects": [], "tasks": []})
    assert any("未定义的字段" in e for e in errors(extra=1))
    assert any("重复" in e for e in errors(objects=PLAN["objects"] + [{"name": "plush", "point": [10, 10]}]))
    assert any("point 必须给出" in e for e in errors(objects=obj(point=None)))
    assert any("point 必须给出" in e for e in errors(objects=obj(point=[1300, 10])))
    assert any("instruction" in e for e in errors(instruction=3))
    assert any("未定义的字段 'grasp'" in e for e in errors(tasks=[{"pick": "bottle", "place_in": "basket", "grasp": "top"}]))


def test_object_hints():
    assert errors(objects=obj(grasp="pinch", pinch_width_cm=5, pinch_depth_cm=1.5, grasp_part=["handle", "grip"], soft=False)) == []
    assert errors(objects=obj(text="bottle", grasp_part="cap")) == []
    for field, bad in (("text", ""), ("text", []), ("text", ["bottle", ""]), ("soft", "yes"), ("grasp_part", []), ("force_n", 0.5),
                       ("force_n", 6), ("force_n", "3"), ("grasp", "edge"), ("pinch_width_cm", 0), ("pinch_depth_cm", "1")):
        assert any(field in e for e in errors(objects=obj(**{field: bad}))), (field, bad)


def test_rim_grasp_hint():
    """夹沿口（grasp = "rim"，2026-12-05：口径超出夹爪量程的碗）：合法取值；张开宽度与深度由程序确定，不与 pinch_width_cm / pinch_depth_cm 一起给出。"""
    assert errors(objects=obj(grasp="rim", round=True, force_n=4)) == []
    for k in ("pinch_width_cm", "pinch_depth_cm"):
        assert any(k in e and "rim" in e for e in errors(objects=obj(grasp="rim", **{k: 3}))), k


def test_reference_errors():
    assert any("不在 objects" in e for e in errors(tasks=[{"pick": "spoon", "place_in": "basket"}]))
    assert any("不在 objects" in e for e in errors(tasks=[{"pick": "bottle", "place_in": "box"}]))
    assert any("必须且只能" in e for e in errors(tasks=[{"pick": "bottle"}]))
    assert any("必须且只能" in e for e in errors(tasks=[{"pick": "bottle", "place_in": "basket", "place_on": "plush"}]))
    assert any("相同" in e for e in errors(tasks=[{"pick": "bottle", "place_in": "bottle"}]))
    assert any("图像范围内" in e for e in errors(tasks=[{"pick": "bottle", "place_at": [2000, 5]}]))


def test_before_relations():
    for bad in ("bottle", [["bottle"]], [["bottle", "bottle"]], [["bottle", "basket"]], [["bottle", "spoon"]], [[1, 2]]):
        assert any("before" in e for e in errors(before=bad)), bad
    assert errors(before=[]) == [] and errors(before=[["plush", "bottle"]]) == []


def test_cannot_pick_object_that_carries_another():
    bad = [{"pick": "plush", "place_in": "basket"}, {"pick": "basket", "place_at": [300, 700]}]
    assert any("需要先移走" in e for e in errors(tasks=bad, before=[]))
    ok = [{"pick": "plush", "place_in": "basket"}, {"pick": "plush", "place_on": "bottle"}, {"pick": "basket", "place_at": [300, 700]}]
    assert errors(tasks=ok, before=[]) == []               # 毛绒玩具被移走后，篓子可以再被抓取


def test_height_prior():
    for bad in ([5, 3], [0, 4], [3], [3, 80], "4", [3, "5"]):
        assert any("height_cm" in e for e in errors(objects=obj(height_cm=bad))), bad


def test_unsupported_parts_are_reported_separately():
    """格式合法、但闭环流程尚未实现的部分由 unsupported 报告（do 的 capability 阶段），不算格式错误。"""
    def plan(tasks):
        p = copy.deepcopy(PLAN)
        p.update(tasks=tasks, before=[])
        assert tp.validate(p) == [], tp.validate(p)
        return p

    assert any("place_on 尚未实现" in e for e in tp.unsupported(plan([{"pick": "bottle", "place_on": "basket"}])))
    assert any("place_at 尚未实现" in e for e in tp.unsupported(plan([{"pick": "bottle", "place_at": [300, 700]}])))
    twice = plan([{"pick": "bottle", "place_in": "basket"}, {"pick": "bottle", "place_in": "basket"}])
    assert any("只能被搬运一次" in e for e in tp.unsupported(twice))
    nested = plan([{"pick": "bottle", "place_in": "basket"}, {"pick": "plush", "place_in": "bottle"}])
    assert any("既被搬运又作为放置目标" in e for e in tp.unsupported(nested))


def test_schema_lists_the_same_fields_as_validate():
    props = tp.PLAN_SCHEMA["properties"]
    assert set(props) == tp.PLAN_KEYS
    assert set(props["objects"]["items"]["properties"]) == tp.OBJECT_KEYS
    assert set(props["tasks"]["items"]["properties"]) == tp.TASK_KEYS


def test_model_containers_and_slot_hints():
    """带格位的容器：model 须已登记，slot 须是该模型的放置位 id，且只用于 place_in 到带 model 的容器。"""
    p = copy.deepcopy(PLAN)
    p["objects"].append({"name": "tray", "text": "organizer tray", "point": [660, 910], "height_cm": [8, 13], "model": "tray7"})
    p.update(tasks=[{"pick": "bottle", "place_in": "tray", "slot": 6}, {"pick": "plush", "place_in": "tray"}], before=[])
    assert tp.validate(p) == [] and tp.unsupported(p) == []
    assert tp.to_run(p)[1] == [{"pick": "bottle", "place_in": "tray", "slot": 6}, {"pick": "plush", "place_in": "tray"}]
    bad = copy.deepcopy(p)
    bad["tasks"][0]["slot"] = 9
    assert any("slot 9 不在" in e for e in tp.unsupported(bad))
    bad = copy.deepcopy(p)
    bad["tasks"][0] = {"pick": "bottle", "place_in": "basket", "slot": 0}
    assert any("没有 model" in e for e in tp.unsupported(bad))
    bad = copy.deepcopy(p)
    bad["objects"][-1]["model"] = "no_such_model"
    assert any("没有登记" in e for e in tp.unsupported(bad))
    for slot in (-1, 1.5, "3", True):
        bad = copy.deepcopy(p)
        bad["tasks"][0]["slot"] = slot
        assert any("slot" in e for e in tp.validate(bad)), slot
    bad = copy.deepcopy(p)
    bad["objects"][-1]["model"] = ""
    assert any("model" in e for e in tp.validate(bad))


def test_cavity_containers_name_their_organizer():
    """没有模型的收纳盒中的格：格作为容器（part_of 指向收纳盒），收纳盒本身列在 objects 中、不参与任务。"""
    base = {"objects": [{"name": "organizer", "text": "white organizer", "point": [600, 820], "height_cm": [10, 16]},
                        {"name": "cup", "text": "round cup", "point": [790, 640], "height_cm": [9, 15], "part_of": "organizer"},
                        {"name": "block", "text": "wooden block", "point": [935, 672], "height_cm": [1.5, 4]}],
            "tasks": [{"pick": "block", "place_in": "cup"}]}
    assert tp.validate(base) == [] and tp.unsupported(base) == []
    objects, tasks, _ = tp.to_run(base)
    assert objects[1]["part_of"] == "organizer" and tasks == [{"pick": "block", "place_in": "cup"}]

    def plan_with(cup=None, tasks=None):
        p = copy.deepcopy(base)
        if cup is not None:
            p["objects"][1] = dict(p["objects"][1], **cup)
        if tasks is not None:
            p["tasks"] = tasks
        return p

    assert any("不在 objects" in e for e in tp.validate(plan_with(cup={"part_of": "shelf"})))
    assert any("不能指向自身" in e for e in tp.validate(plan_with(cup={"part_of": "cup"})))
    assert any("不能同时给出 model 与 part_of" in e for e in tp.validate(plan_with(cup={"model": "tray7"})))
    chain = plan_with()
    chain["objects"][0]["part_of"] = "block"
    assert any("只能有一层" in e for e in tp.validate(chain))
    assert any("不能被搬运" in e for e in tp.unsupported(plan_with(tasks=[{"pick": "organizer", "place_in": "cup"}])))
    assert any("把该格单独列为容器" in e for e in tp.unsupported(plan_with(tasks=[{"pick": "block", "place_in": "organizer"}])))
    assert "part_of" in tp.PLAN_SCHEMA["properties"]["objects"]["items"]["properties"]


def test_round_hint_is_boolean():
    """round：俯视为圆形的物体（选格时占地按圆计），须为 true / false。"""
    assert errors(objects=obj(round=True)) == []
    assert any("round 必须是 true / false" in e for e in errors(objects=obj(round="yes")))


def test_objects_already_inside_a_plain_basket():
    """普通容器（篓子：不带 model / part_of，也不是格所属的收纳盒）里已有的物体：inside 直接写篓子的 name，可以多件，不限再放入的件数。
    2026-12-05 15:43 L0：篓子里已有三件物体，此前 inside 只能指向格，模型自造一个格后被“一个格只放一件”拒绝，plan 生成失败。"""
    plan = {"objects": [{"name": "basket", "text": "white basket", "point": [614, 778], "height_cm": [10, 14]},
                        {"name": "tissue", "text": "tissue pack", "point": [576, 672], "height_cm": [0, 2], "inside": "basket"},
                        {"name": "bottle", "text": "water bottle", "point": [666, 691], "height_cm": [0, 0], "inside": "basket"},
                        {"name": "case", "text": "glasses case", "point": [525, 701], "height_cm": [0, 0], "inside": "basket"},
                        {"name": "remote", "text": "remote control", "point": [381, 674], "height_cm": [1.3, 2.5]},
                        {"name": "block", "text": "wooden block", "point": [935, 672], "height_cm": [1.5, 4]}],
            "tasks": [{"pick": "remote", "place_in": "basket"}, {"pick": "block", "place_in": "basket"}]}
    assert tp.validate(plan) == [] and tp.unsupported(plan) == []
    assert tp.is_plain_container(plan["objects"][0]) and not tp.is_plain_container(plan["objects"][1])
    p = copy.deepcopy(plan)
    p["objects"][1]["inside_slot"] = 2
    assert any("inside_slot 只用于带模型的托盘" in e for e in tp.validate(p))
    p = copy.deepcopy(plan)
    p["objects"][2]["inside"] = "tissue"                                  # 指向另一件已在篓子里的物体
    assert any("本身也带 inside" in e for e in tp.validate(p))
    p = copy.deepcopy(plan)
    p["tasks"] = [{"pick": "tissue", "place_in": "basket"}]
    assert any("从格或容器里取出物体尚未实现" in e for e in tp.unsupported(p))
    p = copy.deepcopy(plan)
    p["objects"].append({"name": "tray", "text": "tray", "point": [300, 500], "height_cm": [9, 13]})
    p["tasks"] = [{"pick": "basket", "place_in": "tray"}]
    assert any("装有物体的容器不能被搬运" in e for e in tp.unsupported(p))


def test_objects_already_inside_a_cavity():
    """已在格里的物体（inside）：指向一个带 part_of 的格，height_cm 为顶端高出该格沿口的高度范围（可以为 0）；
    一个格只放一件：格里已有物体、或两件物体放进同一个格，都在能力检查中拒绝；格里的物体不能被抓取。"""
    base = {"objects": [{"name": "organizer", "text": "white organizer", "point": [600, 820], "height_cm": [10, 16]},
                        {"name": "cup_front", "point": [803, 655], "height_cm": [10, 15], "part_of": "organizer"},
                        {"name": "cup_back", "point": [748, 580], "height_cm": [10, 15], "part_of": "organizer"},
                        {"name": "case", "text": "glasses case", "point": [805, 640], "height_cm": [0, 3], "inside": "cup_front"},
                        {"name": "remote", "text": "tv remote", "point": [1030, 738], "height_cm": [1.5, 3]},
                        {"name": "block", "text": "wooden block", "point": [935, 672], "height_cm": [1.5, 4]}],
            "tasks": [{"pick": "remote", "place_in": "cup_back"}]}
    assert tp.validate(base) == [] and tp.unsupported(base) == []
    objects, _, _ = tp.to_run(base)
    assert objects[3]["inside"] == "cup_front" and objects[1]["part_of"] == "organizer"      # 格不必出现在 tasks 中

    def plan_with(case=None, tasks=None, drop=()):
        p = copy.deepcopy(base)
        p["objects"][3] = {k: v for k, v in dict(p["objects"][3], **(case or {})).items() if k not in drop}
        if tasks is not None:
            p["tasks"] = tasks
        return p

    assert tp.validate(plan_with(case={"height_cm": [0, 0]})) == []                           # 不高出沿口
    assert any("height_cm 必须给出" in e for e in tp.validate(plan_with(drop=("height_cm",))))
    assert any("不在 objects" in e for e in tp.validate(plan_with(case={"inside": "cup_left"})))
    assert any("是格所属的收纳盒" in e for e in tp.validate(plan_with(case={"inside": "organizer"})))   # 收纳盒本身：须写所在格
    assert any("不能指向自身" in e for e in tp.validate(plan_with(case={"inside": "case"})))
    assert any("不能同时给出 inside" in e for e in tp.validate(plan_with(case={"part_of": "organizer"})))
    assert any("从格或容器里取出物体尚未实现" in e for e in tp.unsupported(plan_with(tasks=[{"pick": "case", "place_in": "cup_back"}])))
    assert any("一个格只放一件" in e and "已有" in e for e in tp.unsupported(plan_with(tasks=[{"pick": "remote", "place_in": "cup_front"}])))
    two = plan_with(tasks=[{"pick": "remote", "place_in": "cup_back"}, {"pick": "block", "place_in": "cup_back"}])
    assert any("一个格只放一件" in e and "分到不同的格" in e for e in tp.unsupported(two))
    assert "inside" in tp.PLAN_SCHEMA["properties"]["objects"]["items"]["properties"]
    # 带模型的托盘里已有的物体：inside 写托盘的 name（带 model），由程序按 point 判断格；托盘不必是本次的放置目标
    tray_plan = {"objects": [{"name": "tray", "text": "tray", "point": [600, 500], "height_cm": [9, 13], "model": "tray7"},
                             {"name": "bottle", "text": "bottle", "point": [560, 420], "height_cm": [5, 9], "inside": "tray"},
                             {"name": "block", "text": "block", "point": [300, 700], "height_cm": [1, 3]}],
                 "tasks": [{"pick": "block", "place_in": "tray"}]}
    assert tp.validate(tray_plan) == [] and tp.unsupported(tray_plan) == []
    bad = json.loads(json.dumps(tray_plan))
    bad["tasks"][0]["pick"] = "bottle"
    assert any("从格或容器里取出" in e for e in tp.unsupported(bad))


# ---------------- VLA 任务（vla 字段，rb/vla_tasks.json） ----------------
VPLAN = {
    "instruction": "把平板和纸巾收进收纳盒，遥控器也放进去",
    "objects": [{"name": "tray", "text": "storage tray", "point": [640, 520], "height_cm": [11, 13], "model": "tray7"},
                {"name": "tablet", "text": "tablet", "point": [420, 700], "height_cm": [0.5, 2]},
                {"name": "tissue", "text": "tissue pack", "point": [900, 690], "height_cm": [9, 10], "soft": True},
                {"name": "remote", "text": "remote control", "point": [700, 800], "height_cm": [1.5, 2.5]},
                {"name": "spatula", "text": "spatula", "point": [300, 820], "height_cm": [1, 4]}],
    "tasks": [{"pick": "tablet", "place_in": "tray", "vla": "tablet"},
              {"pick": "remote", "place_in": "tray"},
              {"pick": "tissue", "place_in": "tray", "vla": "tissue"}],
}


def vplan(**changes):
    p = copy.deepcopy(VPLAN)
    p.update(changes)
    return p


def test_vla_plan_valid_and_segments():
    assert tp.validate(VPLAN) == [] and tp.unsupported(VPLAN) == []
    assert tp.has_vla(VPLAN) and not tp.has_vla(PLAN)
    segs = tp.segments(VPLAN)
    assert [s["kind"] for s in segs] == ["vla", "run", "vla"]
    assert segs[0]["task"]["vla"] == "tablet" and segs[2]["task"]["vla"] == "tissue"
    assert segs[1]["tasks"] == [{"pick": "remote", "place_in": "tray"}] and segs[1]["before"] == []
    try:
        tp.to_run(VPLAN)
        raise AssertionError("含 vla 任务时 to_run 应拒绝")
    except ValueError:
        pass
    assert "vla" in tp.PLAN_SCHEMA["properties"]["tasks"]["items"]["properties"]


@pytest.mark.real_vla_registry
def test_vla_registry_entries():
    """生产登记表：平板 7 号格、充电宝 2 号格；纸巾包 2026-12-04 起停用 VLA（条目保留在 _disabled_tasks，不被读取）。"""
    reg = tp.vla_registry()
    assert set(reg) == {"tablet", "power_bank"}
    assert reg["tablet"]["slot"] == 7 and reg["power_bank"]["slot"] == 2
    assert reg["tablet"]["prompt"] == "The tablet needs to be put away; place it into the storage box."
    assert reg["power_bank"]["prompt"] == "Use the spatula to put the power bank into the storage box."
    disabled = json.loads(tp.VLA_TASKS.read_text(encoding="utf-8"))["_disabled_tasks"]
    assert disabled["tissue"]["prompt"] == "Put this pack of tissues into the storage box." and disabled["tissue"]["slot"] == 5


def test_vla_monitor_notes_join_the_scene_and_each_task():
    """Agent 周期监测的说明按 VLA prompt 取：登记表的 monitor_scene（铲子、收纳盒、夹爪部件的外观）+ 该任务的 monitor。"""
    notes = tp.vla_monitor_notes()
    reg = tp.vla_registry()
    assert set(notes) == {spec["prompt"] for spec in reg.values()}
    pb = notes[reg["power_bank"]["prompt"]]
    assert "红色撮箕" in pb and "橙色板件" in pb and "充电宝" in pb and "平板" not in pb


def test_vla_errors():
    t = copy.deepcopy(VPLAN["tasks"])
    t[0]["vla"] = "cup"
    assert any("不是登记的 VLA 任务" in e for e in tp.validate(vplan(tasks=t)))
    t = copy.deepcopy(VPLAN["tasks"])
    t[0]["slot"] = 3
    assert any("目标格 7 不同" in e for e in tp.validate(vplan(tasks=t)))
    t = copy.deepcopy(VPLAN["tasks"])
    t[0]["slot"] = 7                                       # 与登记表一致时允许写出
    assert tp.validate(vplan(tasks=t)) == []
    t = copy.deepcopy(VPLAN["tasks"])
    t[1]["slot"] = 5                                       # 普通任务指定 VLA 预留的格
    assert any("预留给 VLA 任务 tissue" in e for e in tp.validate(vplan(tasks=t)))
    t = copy.deepcopy(VPLAN["tasks"])
    t[2]["vla"] = "tablet"                                 # 两项 VLA 任务目标格相同（且同一任务 id 用两次）
    assert any("目标格相同" in e for e in tp.validate(vplan(tasks=t)))
    objs = copy.deepcopy(VPLAN["objects"])
    objs[0]["model"] = None
    objs[0].pop("model")
    assert any("只能放进 model 为 'tray7' 的容器" in e for e in tp.validate(vplan(objects=objs)))
    t = copy.deepcopy(VPLAN["tasks"])
    t[0] = {"pick": "tablet", "place_on": "tray", "vla": "tablet"}
    assert any("必须与 place_in 一起给出" in e for e in tp.validate(vplan(tasks=t)))


def test_vla_before_must_follow_segment_order():
    assert tp.validate(vplan(before=[["tablet", "remote"]])) == []
    errs = tp.validate(vplan(before=[["remote", "tablet"]]))
    assert any("与 tasks 的顺序矛盾" in e for e in errs)
    two = vplan(tasks=[{"pick": "remote", "place_in": "tray"}, {"pick": "spatula", "place_in": "tray"},
                       {"pick": "tissue", "place_in": "tray", "vla": "tissue"}], before=[["spatula", "remote"]])
    assert tp.validate(two) == []                          # 同一段内的先后关系照常交给程序
    assert tp.segments(two)[0]["before"] == [["spatula", "remote"]]


def test_vla_target_slot_already_occupied():
    objs = copy.deepcopy(VPLAN["objects"]) + [{"name": "cup", "point": [650, 470], "inside": "tray", "inside_slot": 7, "height_cm": [0, 2]}]
    assert any("是 VLA 任务 tablet 的目标格" in e for e in tp.validate(vplan(objects=objs)))


def test_task_slots_and_upright_are_validated():
    """任务的硬约束 slots / upright：格式由 validate 检查；只能与带 model 的容器一起用、slots 须是该托盘的格号、slot 须在 slots 之内
    由 unsupported 检查（与 slot 相同）。"""
    base = {"objects": [{"name": "tray", "point": [600, 700], "height_cm": [10, 13], "model": "tray7"},
                        {"name": "remote", "point": [240, 812], "height_cm": [2, 4]},
                        {"name": "basket", "point": [900, 700], "height_cm": [10, 13]}]}
    ok = dict(base, tasks=[{"pick": "remote", "place_in": "tray", "slots": [1, 2, 3, 4], "upright": True}])
    assert tp.validate(ok) == [] and tp.unsupported(ok) == []
    assert tp.to_run(ok)[1] == [{"pick": "remote", "place_in": "tray", "slots": [1, 2, 3, 4], "upright": True}]
    for task, word in (({"pick": "remote", "place_in": "tray", "slots": [1, 9]}, "slots"),
                       ({"pick": "remote", "place_in": "tray", "slots": [1, 3], "slot": 2}, "不在它自己的 slots"),
                       ({"pick": "remote", "place_in": "tray", "slots": []}, "slots"),
                       ({"pick": "remote", "place_in": "tray", "upright": "yes"}, "upright"),
                       ({"pick": "remote", "place_in": "basket", "upright": True}, "没有 model")):
        errs = tp.validate(dict(base, tasks=[task])) + tp.unsupported(dict(base, tasks=[task]))
        assert errs and any(word in e for e in errs), (task, errs)
