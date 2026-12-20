# -*- coding: utf-8 -*-
"""반복 횟수(예산) vs 성능 갭 그래프.

orbit_budget_sweep.csv (experiment_budget.py 산출)를 읽어
4패널 PNG 를 그린다. matplotlib 없이 PIL 만 사용한다 (visualize.py 와 동일 관행).

패널:
  A  train loss   vs budget        (log-log)
  B  gap to floor vs budget        (log y)   <- 성능 갭
  C  gap ratio S/A vs budget       (linear)  <- < 1 이면 Sophia 우세
  D  floor 도달 진행률 vs budget    (%)

사용:
    python plot_budget_gap.py                          # 기본 CSV 사용
    python plot_budget_gap.py --csv orbit_budget_sweep.csv --out gap.png
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image, ImageDraw, ImageFont

# ------------------------------------------------------------------ 색/폰트 ------------------------------------------------------------------ #
C_BG = (255, 255, 255)
C_PANEL = (248, 249, 251)
C_GRID = (225, 228, 233)
C_AXIS = (90, 95, 105)
C_TEXT = (35, 38, 45)
C_ADAM = (214, 48, 49)
C_SOPH = (37, 99, 235)
C_ACCENT = (16, 163, 127)
C_WARN = (245, 158, 11)


def _find_font(size: int) -> ImageFont.ImageFont:
    cands = ["C:/Windows/Fonts/malgun.ttf", "C:/Windows/Fonts/segoeui.ttf",
             "C:/Windows/Fonts/arial.ttf"]
    for p in cands:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ------------------------------------------------------------------ 데이터 ------------------------------------------------------------------ #
def read_sweep(path: str) -> List[Dict[str, float]]:
    if not os.path.exists(path):
        raise SystemExit(
            "[ERR] 파일이 없습니다: %s\n"
            "      먼저 실행하세요: python experiment_budget.py "
            "--budgets 10,20,30,...,3000" % path)
    rows: List[Dict[str, float]] = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            d: Dict[str, float] = {}
            for k, v in r.items():
                try:
                    d[k] = float(v)
                except (TypeError, ValueError):
                    d[k] = float("nan")
            rows.append(d)
    rows.sort(key=lambda r: r["budget_iters"])
    if len(rows) < 2:
        raise SystemExit("[ERR] 그래프를 그리려면 예산이 2개 이상 필요합니다.")
    return rows


# ------------------------------------------------------------------ 좌표 변환 ------------------------------------------------------------------ #
class Scale:
    """선형 또는 로그 축 변환.

    p0 = data_lo 에 대응하는 픽셀, p1 = data_hi 에 대응하는 픽셀.
    (예: x축이면 p0=left, p1=right ; y축이면 p0=bottom, p1=top)
    band 속성은 실제 픽셀 구간 (min, max) 을 돌려준다 -> 사각형/클리핑용.
    """

    def __init__(self, lo: float, hi: float, p0: float, p1: float,
                 log: bool = False, pad: float = 0.08) -> None:
        if log:
            lo, hi = math.log10(max(lo, 1e-12)), math.log10(max(hi, 1e-12))
        else:
            lo, hi = float(lo), float(hi)
        if hi - lo < 1e-12:
            lo -= 1.0
            hi += 1.0
        lo -= (hi - lo) * pad
        hi += (hi - lo) * pad
        self.lo, self.hi, self.p0, self.p1, self.log = lo, hi, p0, p1, log

    @property
    def band(self) -> Tuple[float, float]:
        """픽셀 구간 (작은값, 큰값) -- 순서와 무관하게 안전하게 사용."""
        return (min(self.p0, self.p1), max(self.p0, self.p1))

    def __call__(self, v: float) -> float:
        t = (math.log10(max(v, 1e-12)) if self.log else v) - self.lo
        return self.p0 + t / (self.hi - self.lo) * (self.p1 - self.p0)


def log_ticks(lo: float, hi: float) -> List[float]:
    """10 거듭제곱 tick 목록 (범위 안)."""
    a, b = math.floor(math.log10(max(lo, 1e-12))), math.ceil(math.log10(max(hi, 1e-12)))
    out = []
    for e in range(a, b + 1):
        v = 10.0 ** e
        if lo * 0.999 <= v <= hi * 1.001:
            out.append(v)
    return out or [10.0 ** ((a + b) / 2.0)]


def lin_ticks(lo: float, hi: float, n: int = 5) -> List[float]:
    span = hi - lo
    if span <= 0:
        return [lo]
    raw = span / max(1, n)
    mag = 10.0 ** math.floor(math.log10(raw))
    for m in (1.0, 2.0, 2.5, 5.0, 10.0):
        if raw / mag <= m:
            step = m * mag
            break
    else:
        step = 10.0 * mag
    start = math.ceil(lo / step) * step
    out, v = [], start
    while v <= hi + 1e-9:
        out.append(round(v, 10))
        v += step
    return out or [lo, hi]


def _fmt(v: float) -> str:
    a = abs(v)
    if a == 0:
        return "0"
    if a >= 1000 or a < 0.01:
        return "%.0e" % v
    if a >= 10:
        return "%.0f" % v
    return ("%.2f" % v).rstrip("0").rstrip(".")
# ------------------------------------------------------------------ 축 그리기 ------------------------------------------------------------------ #
def _panel(d: ImageDraw.ImageDraw, box: Tuple[int, int, int, int],
           title: str, font_t: ImageFont.ImageFont) -> None:
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=C_PANEL, outline=C_GRID, width=1)
    d.text((x0 + 16, y0 + 12), title, fill=C_TEXT, font=font_t)


def _draw_axes(d: ImageDraw.ImageDraw, img: Image.Image,
               box: Tuple[int, int, int, int],
               sx: Scale, sy: Scale, xlabel: str, ylabel: str,
               font_a: ImageFont.ImageFont) -> None:
    """격자 + tick 라벨 + 축 이름. (y축 방향이 반전돼도 안전)"""
    x0, y0, x1, y1 = box
    xl, xr = sx.band           # 왼쪽 / 오른쪽 픽셀
    yt, yb = sy.band           # 위 / 아래 픽셀
    # tick 값을 먼저 모아 가장 긴 라벨 폭을 구한다 (y축 이름 배치용)
    x_ticks = [t for t in (log_ticks(10 ** sx.lo, 10 ** sx.hi) if sx.log
                           else lin_ticks(sx.lo, sx.hi))
               if xl - 0.5 <= sx(t) <= xr + 0.5]
    y_ticks = [t for t in (log_ticks(10 ** sy.lo, 10 ** sy.hi) if sy.log
                           else lin_ticks(sy.lo, sy.hi))
               if yt - 0.5 <= sy(t) <= yb + 0.5]
    for t in x_ticks:
        px = sx(t)
        d.line([(px, yt), (px, yb)], fill=C_GRID, width=1)
        d.text((px - 8, yb + 8), _fmt(t), fill=C_AXIS, font=font_a)
    y_lbl_w = max([d.textlength(_fmt(t), font=font_a) for t in y_ticks] or [0])
    for t in y_ticks:
        py = sy(t)
        d.line([(xl, py), (xr, py)], fill=C_GRID, width=1)
        d.text((xl - y_lbl_w - 6, py - 7), _fmt(t), fill=C_AXIS, font=font_a)
    d.rectangle([(xl, yt), (xr, yb)], outline=C_AXIS, width=1)
    d.text(((xl + xr) / 2 - d.textlength(xlabel, font=font_a) / 2,
            yb + 26), xlabel, fill=C_TEXT, font=font_a)
    # y축 이름: 가로로 그린 뒤 90도 회전. 라벨 폭을 텍스트 길이에 맞춘다.
    lw = int(d.textlength(ylabel, font=font_a)) + 6
    lh = 22
    lbl = Image.new("RGBA", (lw, lh), (0, 0, 0, 0))
    ImageDraw.Draw(lbl).text((0, 2), ylabel, fill=C_TEXT, font=font_a)
    lbl = lbl.rotate(90, expand=True)
    img.paste(lbl, (int(xl - y_lbl_w - 14 - lbl.width),
                    int((yt + yb) / 2 - lbl.height / 2)), lbl)


def _legend(d: ImageDraw.ImageDraw, x: int, y: int,
            items: Sequence[Tuple[str, Tuple[int, int, int]]],
            font: ImageFont.ImageFont, swatch_w: int = 26) -> int:
    cy = y
    for label, col in items:
        d.line([(x, cy + 8), (x + swatch_w, cy + 8)], fill=col, width=3)
        d.text((x + swatch_w + 8, cy), label, fill=C_TEXT, font=font)
        cy += 24
    return cy


# ------------------------------------------------------------------ 패널 ------------------------------------------------------------------ #
def _inner(box: Tuple[int, int, int, int]) -> Tuple[float, float, float, float]:
    """패널 내부 좌표 범위 (축/라벨 여백 제외)."""
    x0, y0, x1, y1 = box
    return x0 + 86, y0 + 34, x1 - 18, y1 - 46


def panel_loss(d: ImageDraw.ImageDraw, img: Image.Image,
               box: Tuple[int, int, int, int],
               rows: Sequence[Dict[str, float]], floor: float,
               font_t: ImageFont.ImageFont,
               font_a: ImageFont.ImageFont) -> None:
    _panel(d, box, "A  train loss  vs  iteration budget", font_t)
    ax0, ay0, ax1, ay1 = _inner(box)
    bs = [r["budget_iters"] for r in rows]
    sx = Scale(min(bs), max(bs), ax0, ax1, log=True)
    ys = [r["adam_train_loss"] for r in rows] + \
         [r["sophia_train_loss"] for r in rows] + \
         ([floor] if floor and floor > 0 else [])
    if not ys or min(ys) <= 0:
        return
    sy = Scale(min(ys), max(ys), ay0, ay1, log=True)
    ax = lambda r: sx(r["budget_iters"])

    if floor and floor > 0:
        fy = sy(floor)
        d.line([(ax0, fy), (ax1, fy)], fill=C_ACCENT, width=2)
        d.text((ax1 - 4 - d.textlength("least-squares floor", font=font_a),
                fy - 16), "least-squares floor", fill=C_ACCENT, font=font_a)
    for key, col in (("adam_train_loss", C_ADAM),
                     ("sophia_train_loss", C_SOPH)):
        pts = [(ax(r), sy(r[key])) for r in rows]
        d.line(pts, fill=col, width=3)
        for p in pts:
            d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=col)
    _draw_axes(d, img, box, sx, sy, "iteration budget", "train loss", font_a)
    _legend(d, int(ax0 + 12), int(ay0 + 8),
            [("Adam", C_ADAM), ("Sophia-G", C_SOPH)], font_a)


def panel_gap(d: ImageDraw.ImageDraw, img: Image.Image,
              box: Tuple[int, int, int, int],
              rows: Sequence[Dict[str, float]],
              font_t: ImageFont.ImageFont,
              font_a: ImageFont.ImageFont) -> None:
    _panel(d, box, "B  performance gap (loss - floor)  vs  budget", font_t)
    ax0, ay0, ax1, ay1 = _inner(box)
    bs = [r["budget_iters"] for r in rows]
    sx = Scale(min(bs), max(bs), ax0, ax1, log=True)
    ys = [r["adam_gap"] for r in rows] + [r["sophia_gap"] for r in rows]
    ys = [y for y in ys if y > 0]
    if not ys:
        return
    sy = Scale(min(ys), max(ys), ay0, ay1, log=True)
    for key, col in (("adam_gap", C_ADAM), ("sophia_gap", C_SOPH)):
        pts = [(sx(r["budget_iters"]), sy(r[key])) for r in rows]
        d.line(pts, fill=col, width=3)
        for p in pts:
            d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=col)
    _draw_axes(d, img, box, sx, sy, "iteration budget",
               "gap to ls floor (lower = better)", font_a)
    _legend(d, int(ax0 + 12), int(ay0 + 8),
            [("Adam gap", C_ADAM), ("Sophia-G gap", C_SOPH)], font_a)


def panel_ratio(d: ImageDraw.ImageDraw, img: Image.Image,
                box: Tuple[int, int, int, int],
                rows: Sequence[Dict[str, float]],
                font_t: ImageFont.ImageFont,
                font_a: ImageFont.ImageFont) -> None:
    _panel(d, box, "C  gap ratio  Sophia-G / Adam   (< 1 = Sophia wins)", font_t)
    ax0, ay0, ax1, ay1 = _inner(box)
    bs = [r["budget_iters"] for r in rows]
    sx = Scale(min(bs), max(bs), ax0, ax1, log=True)
    vals = [r["gap_ratio_S_over_A"] for r in rows
            if r["gap_ratio_S_over_A"] == r["gap_ratio_S_over_A"]]
    if not vals:
        return
    sy = Scale(min(min(vals), 1.0), max(max(vals), 1.0), ay1, ay0, log=False)
    # ratio=1 기준선
    y_ref = sy(1.0)
    d.line([(ax0, y_ref), (ax1, y_ref)], fill=C_AXIS, width=2)
    d.text((ax1 - 4 - d.textlength("equal (1.0)", font=font_a), y_ref - 18),
           "equal (1.0)", fill=C_AXIS, font=font_a)
    pts = [(sx(r["budget_iters"]), sy(r["gap_ratio_S_over_A"])) for r in rows]
    d.line(pts, fill=C_SOPH, width=3)
    for p in pts:
        d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], fill=C_SOPH)
    for r, p in zip(rows, pts):
        if r["gap_ratio_S_over_A"] == r["gap_ratio_S_over_A"]:
            txt = "%.3f" % r["gap_ratio_S_over_A"]
            tw = d.textlength(txt, font=font_a)
            # 오른쪽 끝을 넘지 않게 방향 전환
            if p[0] + 8 + tw > ax1:
                d.text((p[0] - 8 - tw, p[1] - 8), txt, fill=C_SOPH, font=font_a)
            else:
                d.text((p[0] + 8, p[1] - 8), txt, fill=C_SOPH, font=font_a)
    _draw_axes(d, img, box, sx, sy, "iteration budget",
               "gap ratio (Sophia/Adam)", font_a)


def panel_progress(d: ImageDraw.ImageDraw, img: Image.Image,
                   box: Tuple[int, int, int, int],
                   rows: Sequence[Dict[str, float]],
                   font_t: ImageFont.ImageFont,
                   font_a: ImageFont.ImageFont) -> None:
    _panel(d, box, "D  progress toward floor  (0-100%)", font_t)
    ax0, ay0, ax1, ay1 = _inner(box)
    bs = [r["budget_iters"] for r in rows]
    sx = Scale(min(bs), max(bs), ax0, ax1, log=True)
    vals = ([r["adam_progress"] for r in rows] +
            [r["sophia_progress"] for r in rows])
    sy = Scale(min(0.0, min(vals)), max(1.0, max(vals)), ay1, ay0, log=False)
    for key, col in (("adam_progress", C_ADAM),
                     ("sophia_progress", C_SOPH)):
        pts = [(sx(r["budget_iters"]), sy(r[key])) for r in rows]
        d.line(pts, fill=col, width=3)
        for p in pts:
            d.ellipse([p[0] - 4, p[1] - 4, p[0] + 4, p[1] + 4], fill=col)
    y100 = sy(1.0)
    d.line([(ax0, y100), (ax1, y100)], fill=C_ACCENT, width=2)
    d.text((ax1 - 4 - d.textlength("floor = 100%", font=font_a), y100 - 18),
           "floor = 100%", fill=C_ACCENT, font=font_a)
    _draw_axes(d, img, box, sx, sy, "iteration budget", "progress (%)", font_a)
    _legend(d, int(ax0 + 12), int(ay0 + 8),
            [("Adam", C_ADAM), ("Sophia-G", C_SOPH)], font_a)


# ------------------------------------------------------------------ main ------------------------------------------------------------------ #
def _infer_floor(rows: Sequence[Dict[str, float]]) -> float:
    """train_loss - gap 으로 floor 를 역산 (일정한지 확인)."""
    vals = [r["adam_train_loss"] - r["adam_gap"] for r in rows]
    v = sum(vals) / len(vals)
    if max(vals) - min(vals) > max(1e-9, abs(v) * 1e-6):
        return 0.0  # 불일치 -> 표시 안 함
    return v


def render(rows: Sequence[Dict[str, float]], out: str,
           W: int = 1640, H: int = 1080) -> str:
    font_title = _find_font(30)
    font_sub = _find_font(16)
    font_t = _find_font(19)
    font_a = _find_font(14)

    img = Image.new("RGB", (W, H), C_BG)
    d = ImageDraw.Draw(img)

    d.text((40, 28), "Adam vs Sophia-G: performance vs iteration budget",
           fill=C_TEXT, font=font_title)
    n_win = sum(1 for r in rows if r["sophia_gap"] < r["adam_gap"])
    d.text((40, 68),
           "budgets: %s ... %s   |   Sophia-G closer to floor on %d / %d budgets"
           % (_fmt(min(r["budget_iters"] for r in rows)),
              _fmt(max(r["budget_iters"] for r in rows)), n_win, len(rows)),
           fill=C_AXIS, font=font_sub)
    best = min((r for r in rows
                if r["gap_ratio_S_over_A"] == r["gap_ratio_S_over_A"]),
               key=lambda r: r["gap_ratio_S_over_A"], default=None)
    if best is not None:
        d.text((40, 92),
               "largest Sophia-G advantage: budget=%d, gap ratio=%.3f "
               "(Sophia gap is %.2fx smaller)"
               % (int(best["budget_iters"]), best["gap_ratio_S_over_A"],
                  1.0 / best["gap_ratio_S_over_A"]
                  if best["gap_ratio_S_over_A"] else float("nan")),
               fill=C_SOPH, font=font_sub)

    gx, gy = 34, 30
    ml, mr, mt, mb = 40, 40, 126, 56
    pw = (W - ml - mr - gx) // 2
    ph = (H - mt - mb - gy) // 2
    boxes = [
        (ml, mt, ml + pw, mt + ph),
        (ml + pw + gx, mt, ml + 2 * pw + gx, mt + ph),
        (ml, mt + ph + gy, ml + pw, mt + 2 * ph + gy),
        (ml + pw + gx, mt + ph + gy, ml + 2 * pw + gx, mt + 2 * ph + gy),
    ]
    floor_val = _infer_floor(rows)
    panel_loss(d, img, boxes[0], rows, floor_val, font_t, font_a)
    panel_gap(d, img, boxes[1], rows, font_t, font_a)
    panel_ratio(d, img, boxes[2], rows, font_t, font_a)
    panel_progress(d, img, boxes[3], rows, font_t, font_a)

    d.text((40, H - 32),
           "data: orbit_budget_sweep.csv  (python experiment_budget.py)   "
           "|   each budget trained fresh from w=0",
           fill=C_AXIS, font=font_a)
    img.save(out)
    return out


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="Plot iteration budget vs performance gap (PIL only)")
    p.add_argument("--csv", default="orbit_budget_sweep.csv")
    p.add_argument("--out", default="budget_vs_gap.png")
    p.add_argument("--width", type=int, default=1640)
    p.add_argument("--height", type=int, default=1080)
    args = p.parse_args(argv)

    rows = read_sweep(args.csv)
    out = render(rows, args.out, args.width, args.height)
    print("rows          : %d budgets (%s ... %s)"
          % (len(rows), _fmt(min(r["budget_iters"] for r in rows)),
             _fmt(max(r["budget_iters"] for r in rows))))
    print("inferred floor: %.6e" % _infer_floor(rows))
    print("sophia wins   : %d / %d budgets"
          % (sum(1 for r in rows if r["sophia_gap"] < r["adam_gap"]),
             len(rows)))
    print("saved: " + out)
    return out


if __name__ == "__main__":
    main(sys.argv[1:])