"""
===============================================================================
 시각화 — 삼체 궤도 예측 결과를 눈으로 확인
-------------------------------------------------------------------------------
 experiment.py 로 학습한 Adam / Sophia-G 모델이
 *한 번도 본 적 없는* 궤도의 미래 상태를 얼마나 맞추는지 그림으로 보여준다.

   패널 A: 천체별 궤도 (Ground truth 실선 vs Adam 점선 vs Sophia-G 파선)
   패널 B: 시간에 따른 상태 오차 (로그 스케일)
   패널 C: 천체별 위치 RMSE 막대 + 요약 수치

 PIL(Pillow) 만 사용한다. matplotlib 불필요.

 실행:
   python visualize.py                         # 기본 설정
   python visualize.py --iters 3000 --lr 0.05
   python visualize.py --preset random --seed 9 # 보고 싶은 궤도 지정
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import three_body as tb
from experiment import (FEATURE_DIM, PARAM_DIM, STATE_DIM, build_datasets,
                        features, make_traj_configs, params_to_matrix,
                        run_optimizer)

from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------ 색/폰트 ------------------------------------------------------------------ #
C_BG = (255, 255, 255)
C_PANEL = (248, 249, 251)
C_GRID = (225, 228, 233)
C_AXIS = (90, 95, 105)
C_TEXT = (35, 38, 45)
C_TRUE = (30, 32, 38)
C_ADAM = (214, 48, 49)
C_SOPH = (37, 99, 235)
C_ACCENT = (16, 163, 127)
C_WARN = (245, 158, 11)


def _find_font(size: int) -> ImageFont.ImageFont:
    """한글+영문 모두 나오는 폰트를 찾는다 (없으면 기본 폰트)."""
    cands = [
        "C:/Windows/Fonts/malgun.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/arial.ttf",
    ]
    for p in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _dot(row: Sequence[float], phi: Sequence[float]) -> float:
    s = 0.0
    for j in range(FEATURE_DIM):
        s += row[j] * phi[j]
    return s


def predict_dstate(w: Sequence[float], s0: Sequence[float],
                   tau: float) -> List[float]:
    """모델 예측: d_state = W . phi(s0, tau)  (12차원 변화량)."""
    phi = features(s0, tau)
    W = params_to_matrix(w)
    return [_dot(W[k], phi) for k in range(STATE_DIM)]


def predict_trajectory(w: Sequence[float], s0: Sequence[float], dt: float,
                       horizon: float,
                       record_every: int = 1) -> List[List[float]]:
    """
    s0 에서 출발해 매 step 의 상태를 예측한다.
    예측은 항상 '초기 상태 s0 + 모델이 예측한 변화량' (autoregressive 아님,
    학습 설정과 동일하게 오직 (s0, tau) 만 쓴다).
    """
    n_steps = int(round(horizon / dt))
    out: List[List[float]] = [list(s0)]
    for step in range(1, n_steps + 1, record_every):
        t = step * dt
        tau = min(1.0, t / horizon)
        d = predict_dstate(w, s0, tau)
        out.append([s0[k] + d[k] for k in range(STATE_DIM)])
    return out


# ------------------------------------------------------------------ 그리기 유틸 ------------------------------------------------------------------ #
def _dashed_line(d: ImageDraw.ImageDraw, pts: Sequence[Tuple[int, int]],
                 fill: Tuple[int, int, int], width: int = 2,
                 dash: int = 7, gap: int = 5) -> None:
    """PIL 에 파선이 없어 수동으로 그린다."""
    if len(pts) < 2:
        return
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg = math.hypot(x1 - x0, y1 - y0)
        if seg < 1e-9:
            continue
        ux, uy = (x1 - x0) / seg, (y1 - y0) / seg
        t = 0.0
        while t < seg:
            t2 = min(seg, t + dash)
            d.line([(x0 + ux * t, y0 + uy * t), (x0 + ux * t2, y0 + uy * t2)],
                   fill=fill, width=width)
            t = t2 + gap


def _fit_transform(series: Sequence[Sequence[float]], key: str,
                    box: Tuple[float, float, float, float], pad: float = 0.08
                    ) -> Tuple[float, float, float, float]:
    """
    모든 series 의 (x, y) 를 box 안에 담기 위한 (sx, ox, sy, oy) 를 반환.
    float 좌표 그대로 사용 (PIL 은 float 좌표 허용).
    """
    xs: List[float] = []
    ys: List[float] = []
    for s in series:
        for st in s:
            if key == "xy":
                xs.append(st[0]); ys.append(st[1])
            else:
                xs.append(st[0]); ys.append(st[1])
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    dx = max(1e-9, x1 - x0)
    dy = max(1e-9, y1 - y0)
    bx0, by0, bx1, by1 = box
    w, h = bx1 - bx0, by1 - by0
    # 여백
    x0 -= dx * pad; x1 += dx * pad
    y0 -= dy * pad; y1 += dy * pad
    dx = x1 - x0; dy = y1 - y0
    sx = w / dx
    sy = h / dy
    return sx, bx0 - x0 * sx, sy, by0 - y0 * sy


def _to_px(pt: Tuple[float, float], tf: Tuple[float, float, float, float]
           ) -> Tuple[float, float]:
    sx, ox, sy, oy = tf
    return (pt[0] * sx + ox, pt[1] * sy + oy)


def _panel(d: ImageDraw.ImageDraw, box: Tuple[int, int, int, int],
           title: str, font_t: ImageFont.ImageFont,
           font_a: ImageFont.ImageFont) -> None:
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=C_PANEL, outline=C_GRID, width=1)
    d.text((x0 + 14, y0 + 10), title, fill=C_TEXT, font=font_t)


def _legend(d: ImageDraw.ImageDraw, x: int, y: int,
            items: Sequence[Tuple[str, Tuple[int, int, int], str]],
            font: ImageFont.ImageFont, swatch_w: int = 26) -> int:
    """items = [(label, color, style)] ; style in {solid, dashed}"""
    cy = y
    for label, col, style in items:
        if style == "solid":
            d.line([(x, cy + 8), (x + swatch_w, cy + 8)], fill=col, width=3)
        else:
            _dashed_line(d, [(x, cy + 8), (x + swatch_w, cy + 8)], col, width=3)
        d.text((x + swatch_w + 8, cy), label, fill=C_TEXT, font=font)
        cy += 24
    return cy


# ------------------------------------------------------------------ 패널 A: 궤도 ------------------------------------------------------------------ #
def draw_orbit_panel(d: ImageDraw.ImageDraw, box: Tuple[int, int, int, int],
                     names: Sequence[str], true_st: Sequence[Sequence[float]],
                     adam_st: Sequence[Sequence[float]],
                     soph_st: Sequence[Sequence[float]],
                     fonts: Dict[str, ImageDraw.Font]) -> None:
    x0, y0, x1, y1 = box
    _panel(d, box, "A. Orbit prediction  (solid = ground truth, dashed = model)",
           fonts["title"], fonts["axis"])

    inner_l, inner_r = x0 + 22, x1 - 22
    inner_t, inner_b = y0 + 48, y1 - 22
    n = len(names)
    gap = 18
    w = (inner_r - inner_l - gap * (n - 1)) / n
    for k in range(n):
        sx0 = int(inner_l + k * (w + gap))
        sub = (sx0, int(inner_t), int(sx0 + w), int(inner_b))
        a, b_, c_, e_ = sub

        def xy(series: Sequence[Sequence[float]], kk: int = k
               ) -> List[Tuple[float, float]]:
            return [(st[4 * kk], st[4 * kk + 1]) for st in series]

        s_true, s_adam, s_soph = xy(true_st), xy(adam_st), xy(soph_st)
        tf = _fit_transform([s_true, s_adam, s_soph], "xy",
                            (sx0 + 30, inner_t + 26, sx0 + w - 12, e_ - 30))
        d.rectangle(sub, fill=(255, 255, 255), outline=C_GRID, width=1)
        mx, my = _to_px((0.0, 0.0), tf)
        d.line([(mx, inner_t + 26), (mx, e_ - 30)], fill=C_GRID, width=1)
        d.line([(sx0 + 30, my), (sx0 + w - 12, my)], fill=C_GRID, width=1)
        d.line([_to_px(p, tf) for p in s_true], fill=C_TRUE, width=3)
        _dashed_line(d, [_to_px(p, tf) for p in s_adam], C_ADAM, width=2,
                     dash=6, gap=4)
        _dashed_line(d, [_to_px(p, tf) for p in s_soph], C_SOPH, width=2,
                     dash=6, gap=4)
        sp = _to_px(s_true[0], tf)
        d.ellipse([sp[0] - 5, sp[1] - 5, sp[0] + 5, sp[1] + 5], fill=C_ACCENT,
                  outline=(255, 255, 255), width=1)
        ep = _to_px(s_true[-1], tf)
        d.ellipse([ep[0] - 5, ep[1] - 5, ep[0] + 5, ep[1] + 5], fill=C_WARN,
                  outline=(255, 255, 255), width=1)
        d.text((sx0 + 34, inner_t + 8), names[k], fill=C_TEXT,
               font=fonts["sub"])

    _legend(d, inner_l, y1 - 78,
            [("ground truth", C_TRUE, "solid"),
             ("Adam prediction", C_ADAM, "dashed"),
             ("Sophia-G prediction", C_SOPH, "dashed")], fonts["axis"])


# ------------------------------------------------------------------ 패널 B: 오차 곡선 ------------------------------------------------------------------ #
def draw_error_panel(d: ImageDraw.ImageDraw, box: Tuple[int, int, int, int],
                     err_a: Sequence[float], err_b: Sequence[float],
                     dt: float, fonts: Dict[str, ImageDraw.Font]) -> None:
    x0, y0, x1, y1 = box
    _panel(d, box, "B. State error vs time  (log scale, lower = better)",
           fonts["title"], fonts["axis"])
    l, r = x0 + 52, x1 - 18
    t, b = y0 + 44, y1 - 42
    ts = [i * dt for i in range(len(err_a))]
    tmax = max(ts[-1], 1e-9)
    allv = list(err_a) + list(err_b)
    vmax = max(allv + [1e-12])
    vmin = min([v for v in allv if v > 0] + [1e-12])
    lo, hi = math.log10(vmin), math.log10(vmax)
    span = max(1e-9, hi - lo)

    def px(tt: float, v: float) -> Tuple[float, float]:
        xx = l + (tt / tmax) * (r - l)
        yy = b - ((math.log10(max(v, vmin)) - lo) / span) * (b - t)
        return (xx, yy)

    for i in range(5):
        yy = t + (b - t) * i / 4
        d.line([(l, yy), (r, yy)], fill=C_GRID, width=1)
        d.text((x0 + 10, yy - 7), f"{10 ** (hi - span * i / 4):.0e}",
               fill=C_AXIS, font=fonts["axis"])
    for i in range(5):
        xx = px(tmax * i / 4, vmin)[0]
        d.line([(xx, t), (xx, b)], fill=C_GRID, width=1)
        d.text((xx - 12, b + 6), f"{tmax * i / 4:.1f}", fill=C_AXIS,
               font=fonts["axis"])
    d.line([(l, t), (l, b)], fill=C_AXIS, width=1)
    d.line([(l, b), (r, b)], fill=C_AXIS, width=1)
    d.line([px(ts[i], err_a[i]) for i in range(len(ts))], fill=C_ADAM, width=2)
    d.line([px(ts[i], err_b[i]) for i in range(len(ts))], fill=C_SOPH, width=2)
    d.text((x0 + 10, y1 - 20), "time (sim seconds)", fill=C_AXIS,
           font=fonts["axis"])
    _legend(d, l + 70, t + 6, [("Adam", C_ADAM, "solid"),
                               ("Sophia-G", C_SOPH, "solid")], fonts["axis"])


# ------------------------------------------------------------------ 패널 C: RMSE 막대 + 요약 ------------------------------------------------------------------ #
def draw_rmse_panel(d: ImageDraw.ImageDraw, box: Tuple[int, int, int, int],
                    names: Sequence[str], rmse_a: Sequence[float],
                    rmse_b: Sequence[float], stats: Sequence[str],
                    fonts: Dict[str, ImageDraw.Font]) -> None:
    x0, y0, x1, y1 = box
    _panel(d, box, "C. Per-body position RMSE + summary", fonts["title"],
           fonts["axis"])
    l, r = x0 + 66, x1 - 24
    t, b = y0 + 46, y1 - 150
    vmax = max(list(rmse_a) + list(rmse_b) + [1e-9])
    n = len(names)
    slot = (r - l) / n
    for k in range(n):
        cx = l + slot * (k + 0.5)
        bw = min(52, slot * 0.3)
        for val, col, off in ((rmse_a[k], C_ADAM, -bw / 2 - 4),
                              (rmse_b[k], C_SOPH, bw / 2 + 4)):
            h = (val / vmax) * (b - t)
            d.rectangle([cx + off - bw / 2, b - h, cx + off + bw / 2, b],
                        fill=col)
        d.line([(l + slot * k, b), (l + slot * (k + 1), b)], fill=C_AXIS,
               width=1)
        d.text((cx - 10, b + 6), names[k], fill=C_TEXT, font=fonts["sub"])
    d.line([(l, t), (l, b)], fill=C_AXIS, width=1)
    d.line([(l, b), (r, b)], fill=C_AXIS, width=1)
    d.text((l + 6, t - 2), f"{vmax:.2e}", fill=C_AXIS, font=fonts["axis"])
    _legend(d, l + 8, t + 4, [("Adam", C_ADAM, "solid"),
                              ("Sophia-G", C_SOPH, "solid")], fonts["axis"])
    yy = b + 30
    for line in stats:
        d.text((x0 + 14, yy), line, fill=C_TEXT, font=fonts["small"])
        yy += 21


def _state_err(s1: Sequence[float], s2: Sequence[float]) -> float:
    """12차원 상태 벡터 간 유클리드 거리."""
    return math.sqrt(sum((s1[k] - s2[k]) ** 2 for k in range(STATE_DIM)))


def save_trajectory_csv(path: str, dt: float,
                        true_st: Sequence[Sequence[float]],
                        adam_st: Sequence[Sequence[float]],
                        soph_st: Sequence[Sequence[float]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["t", "true_x", "true_y", "adam_x", "adam_y",
                    "sophia_x", "sophia_y"])
        for i, st in enumerate(true_st):
            w.writerow([f"{i * dt:.6g}", f"{st[0]:.9g}", f"{st[1]:.9g}",
                        f"{adam_st[i][0]:.9g}", f"{adam_st[i][1]:.9g}",
                        f"{soph_st[i][0]:.9g}", f"{soph_st[i][1]:.9g}"])


def pick_display_config(meta: Dict, seed: int) -> Tuple[Dict, str]:
    """학습에 쓰이지 않은 테스트 궤도 설정 하나를 고른다."""
    specs = dict(make_traj_configs("all", seed))
    name = (meta.get("test_specs") or list(specs))[0]
    return specs[name], name


# ------------------------------------------------------------------ 메인 ------------------------------------------------------------------ #
def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Three-body orbit prediction viz")
    p.add_argument("--iters", type=int, default=3000)
    p.add_argument("--lr", type=float, default=0.05)
    p.add_argument("--gamma", type=float, default=0.05)
    p.add_argument("--n-times", type=int, default=12)
    p.add_argument("--horizon", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dt", type=float, default=0.001,
                   help="시각화용 시뮬레이션 dt")
    p.add_argument("--out", default="orbit_prediction.png")
    p.add_argument("--csv", default="orbit_predicted_traj.csv")
    args = p.parse_args(argv)

    print("[1/3] 학습 (Adam vs Sophia-G, 동일 예산) ...")
    tr, te = build_datasets(n_times=args.n_times, horizon=args.horizon,
                            seed=args.seed)
    h_a = run_optimizer("adam", args.lr, args.iters, tr, te, None,
                        eval_every=args.iters, seed=args.seed)
    h_b = run_optimizer("sophia", args.lr, args.iters, tr, te, None,
                        eval_every=args.iters, gamma=args.gamma, seed=args.seed)
    print(f"      train loss: adam={h_a.train[-1]:.4f}  "
          f"sophia={h_b.train[-1]:.4f}  ({args.iters} iters, lr={args.lr})")

    print("[2/3] 미학습 궤도 예측 ...")
    cfg, cfg_name = pick_display_config(tr.meta, args.seed)
    cfg = dict(cfg)
    cfg["dt"] = args.dt
    cfg["steps"] = int(round(args.horizon / args.dt))
    names = [b.get("name", "?") for b in cfg["bodies"]]
    traj = tb.simulate(cfg)
    true_st = traj.states()
    s0 = true_st[0]
    adam_st = predict_trajectory(h_a.params, s0, args.dt, args.horizon)
    soph_st = predict_trajectory(h_b.params, s0, args.dt, args.horizon)
    n = min(len(true_st), len(adam_st), len(soph_st))
    true_st, adam_st, soph_st = true_st[:n], adam_st[:n], soph_st[:n]

    err_a = [_state_err(true_st[i], adam_st[i]) for i in range(n)]
    err_b = [_state_err(true_st[i], soph_st[i]) for i in range(n)]
    rms_a, rms_b = [], []
    for k in range(len(names)):
        ra = math.sqrt(sum((true_st[i][4 * k] - adam_st[i][4 * k]) ** 2
                           + (true_st[i][4 * k + 1] - adam_st[i][4 * k + 1]) ** 2
                           for i in range(n)) / n)
        rb = math.sqrt(sum((true_st[i][4 * k] - soph_st[i][4 * k]) ** 2
                           + (true_st[i][4 * k + 1] - soph_st[i][4 * k + 1]) ** 2
                           for i in range(n)) / n)
        rms_a.append(ra)
        rms_b.append(rb)

    rmse_a = math.sqrt(sum(e * e for e in err_a) / n)
    rmse_b = math.sqrt(sum(e * e for e in err_b) / n)
    print(f"      display case = {cfg_name} (held-out)")
    print(f"      state RMSE  : adam={rmse_a:.4e}  sophia={rmse_b:.4e}"
          f"   ({'Sophia better' if rmse_b < rmse_a else 'Adam better'})")
    print(f"      final error : adam={err_a[-1]:.4e}  sophia={err_b[-1]:.4e}")

    print("[3/3] 그리기 ...")
    W, H = 1440, 1060
    img = Image.new("RGB", (W, H), C_BG)
    d = ImageDraw.Draw(img)
    fonts = {"title": _find_font(20), "sub": _find_font(15),
             "axis": _find_font(13), "small": _find_font(14)}
    d.text((26, 20), "Three-Body Orbit Prediction: Adam vs Sophia-G",
           fill=C_TEXT, font=fonts["title"])
    d.text((26, 48), f"held-out case: {cfg_name}   |   horizon={args.horizon}s"
                     f"   |   lr={args.lr}   |   {args.iters} iters (equal "
                     f"budget)", fill=C_AXIS, font=fonts["axis"])

    draw_orbit_panel(d, (20, 78, W - 20, 640), names, true_st, adam_st,
                     soph_st, fonts)
    draw_error_panel(d, (20, 660, 720, H - 20), err_a, err_b, args.dt, fonts)

    gain = (rmse_a / rmse_b) if rmse_b > 1e-300 else float("inf")
    stats = [f"state RMSE : Adam {rmse_a:.3e}  vs  Sophia-G {rmse_b:.3e}",
             f"final err  : Adam {err_a[-1]:.3e}  vs  Sophia-G {err_b[-1]:.3e}",
             f"train loss : Adam {h_a.train[-1]:.4f} vs "
             f"Sophia {h_b.train[-1]:.4f}",
             f"RMSE ratio : {gain:.2f}x   "
             f"({'Sophia-G more accurate' if rmse_b < rmse_a else 'Adam more accurate'})"]
    draw_rmse_panel(d, (740, 660, W - 20, H - 20), names, rms_a, rms_b,
                    stats, fonts)

    img.save(args.out)
    save_trajectory_csv(args.csv, args.dt, true_st, adam_st, soph_st)
    print(f"      saved image : {args.out}  ({W}x{H})")
    print(f"      saved csv   : {args.csv}")
    print()
    print("  읽는 법: 패널 A 의 실선(ground truth)과 파선(모델 예측)이 겹칠수록")
    print("           예측이 정확하다. 패널 B 가 낮을수록, 패널 C 막대가 작을수록 좋다.")


if __name__ == "__main__":
    main()