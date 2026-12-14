"""fit_size 对按圆形计的物体的直径取值（2026-11-30 实机：侧向抓取立着的水瓶，闭环估计 25.8 × 3.1 cm）。"""
import pickplace as pp


def _e(length, width):
    return {"length": length, "width": width, "axis": [1.0, 0.0, 0.0]}


def _fp(length, width):
    return {"length": length, "width": width, "axis": [1.0, 0.0, 0.0]}


def test_round_plausible_estimate_keeps_long_side():
    # 闭环估计接近圆形（5.5 × 5.1，长宽比 1.08）：仍取闭环长边与头部短边的较大者（行为不变）
    L, W, info = pp.fit_size(_e(0.055, 0.051), _fp(0.076, 0.046), round_obj=True)
    assert abs(L - 0.055) < 1e-9 and L == W


def test_round_elongated_estimate_uses_short_side_and_warns():
    # 闭环估计明显不圆（25.8 × 3.1）：长边是瓶高方向，不作直径；取 max(短边, 头部短边)
    L, W, info = pp.fit_size(_e(0.258, 0.031), _fp(0.072, 0.072), round_obj=True)
    assert abs(L - 0.072) < 1e-9 and L == W
    assert info["warning"] and "不像圆形" in info["warning"]


def test_round_elongated_estimate_short_side_larger_than_head():
    L, W, info = pp.fit_size(_e(0.20, 0.068), _fp(0.070, 0.060), round_obj=True)
    assert abs(L - 0.068) < 1e-9 and "直径取其短边" in info["src"]


def test_non_round_unchanged():
    L, W, info = pp.fit_size(_e(0.145, 0.045), _fp(0.150, 0.040), round_obj=False)
    assert abs(L - 0.150) < 1e-9 and abs(W - 0.045) < 1e-9
