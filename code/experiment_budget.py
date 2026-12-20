# -*- coding: utf-8 -*-
"""예산(iteration 수)별 반복 학습 + loss 자동 기록 비교.

experiment.py는 한 번에 하나의 iteration 예산만 돌린다.
이 스크립트는 여러 예산(10, 20, 30, ...)을 *각각 처음부터* 학습시켜
optimizer별 loss를 모아 CSV + ASCII 표/곡선으로 출력한다.

기존 시뮬레이터/회귀/옵티마이저 코드는 그대로 import 해서 재사용한다.

사용 예:
    python experiment_budget.py --budgets 10,20,30,40,50,100,200,500
    python experiment_budget.py --budgets 10:3000:10        # 10,20,...,3000
    python experiment_budget.py --budgets 10:2000:10 --lr-sweep

출력:
    orbit_budget_sweep.csv   (예산별 optimizer loss)
"""
import argparse
import csv
import math
import os
import sys
from typing import List, Optional, Sequence

from experiment import (FEATURE_DIM, PARAM_DIM, Dataset, GramModel,
                        History, build_datasets, run_optimizer)


# --------------------------------------------------------------------------- #
# 1. 예산 목록 파싱
# --------------------------------------------------------------------------- #
def parse_budgets(spec: str) -> List[int]:
    """'10,20,50' 또는 '10:3000:10' (start:stop:step) 형태를 받아 정렬된 목록으로."""
    spec = spec.strip()
    try:
        if ":" in spec:
            parts = spec.split(":")
            if len(parts) != 3:
                raise SystemExit(
                    "[ERR] --budgets 범위 형식은 start:stop:step 입니다: " + spec)
            lo, hi, st = (int(float(x)) for x in parts)
            if st <= 0:
                raise SystemExit("[ERR] step 은 양수여야 합니다.")
            vals = list(range(lo, hi + 1, st))
        else:
            vals = [int(float(x)) for x in spec.split(",") if x.strip()]
    except ValueError:
        raise SystemExit(
            "[ERR] --budgets 값이 숫자가 아닙니다: '%s'\n"
            "      예) --budgets 10,20,50   또는   --budgets 10:3000:10" % spec)
    vals = sorted({v for v in vals if v > 0})
    if not vals:
        raise SystemExit(
            "[ERR] 예산 목록이 비어 있습니다: '%s' (start > stop 이거나 "
            "모두 0 이하)" % spec)
    return vals


def ls_floor(train_ds: Dataset) -> float:
    """정규방정식 해로 얻는 '도달 가능한 최저 train loss' (천장)."""
    _, fl = GramModel(train_ds).solve_normal_eq_reference(ridge=1e-6)
    return fl
# --------------------------------------------------------------------------- #
# 2. 예산 스윕
# --------------------------------------------------------------------------- #
def run_budget_sweep(budgets: Sequence[int], lr_a: float, lr_b: float,
                     gamma: float, n_times: int, horizon: float,
                     outdir: str, seed: int, gnb_batch: int = 256,
                     verbose: bool = True) -> dict:
    """각 예산마다 Adam / Sophia-G 를 w=0 에서 처음부터 학습시키고 loss 를 모은다."""
    train_ds, test_ds = build_datasets(n_times=n_times, horizon=horizon,
                                       seed=seed)
    floor = ls_floor(train_ds)
    l0 = GramModel(train_ds).loss([0.0] * PARAM_DIM)
    scale = train_ds.target_scale()
    denom = (l0 - floor) if l0 > floor else 1.0

    rows: List[dict] = []
    for b in budgets:
        ha = run_optimizer("adam", lr_a, b, train_ds, test_ds, None,
                           eval_every=b, seed=seed)
        hb = run_optimizer("sophia", lr_b, b, train_ds, test_ds, None,
                           eval_every=b, gamma=gamma, gnb_batch=gnb_batch,
                           seed=seed)
        ga, gb = ha.train[-1] - floor, hb.train[-1] - floor
        # 천장 도달 진행률(0~1): (초기손실 - 현재) / (초기손실 - 천장)
        pa = (l0 - ha.train[-1]) / denom
        pb = (l0 - hb.train[-1]) / denom
        rows.append({
            "budget_iters": b,
            "adam_train_loss": ha.train[-1],
            "sophia_train_loss": hb.train[-1],
            "adam_test_loss": ha.test[-1],
            "sophia_test_loss": hb.test[-1],
            "adam_gap": ga,
            "sophia_gap": gb,
            "gap_ratio_S_over_A": (gb / ga) if ga > 0 else float("nan"),
            "adam_progress": pa,
            "sophia_progress": pb,
            "adam_rmse_rel": math.sqrt(2 * ha.train[-1]) / scale,
            "sophia_rmse_rel": math.sqrt(2 * hb.train[-1]) / scale,
            "adam_wall_s": ha.total_time,
            "sophia_wall_s": hb.total_time,
        })
        if verbose:
            print("      budget=%-6d adam=%.6e sophia=%.6e | gap a=%.3e s=%.3e "
                  "(s/a=%.3f)" % (b, ha.train[-1], hb.train[-1], ga, gb,
                                  rows[-1]["gap_ratio_S_over_A"]))

    path = os.path.join(outdir, "orbit_budget_sweep.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    if verbose:
        print("      saved: " + path)
        _print_table(rows, floor, l0)
        _print_curves(rows)

    return {"rows": rows, "floor": floor, "init_loss": l0, "path": path,
            "n_train": len(train_ds), "n_test": len(test_ds)}


# --------------------------------------------------------------------------- #
# 3. 출력: 표 + ASCII 곡선
# --------------------------------------------------------------------------- #
def _print_table(rows: Sequence[dict], floor: float, l0: float) -> None:
    print()
    print("      ===== budget sweep: train loss by iteration budget =====")
    print("      ls floor (attainable) = %.6e , initial loss = %.6e"
          % (floor, l0))
    print("      %-8s %14s %14s %10s %10s %8s" % (
        "budget", "adam_train", "sophia_train", "adam_gap", "sophia_gap",
        "s/a"))
    print("      " + "-" * 74)
    for r in rows:
        print("      %-8d %14.6e %14.6e %10.3e %10.3e %8.3f" % (
            r["budget_iters"], r["adam_train_loss"], r["sophia_train_loss"],
            r["adam_gap"], r["sophia_gap"], r["gap_ratio_S_over_A"]))
    print()
    n_a = sum(1 for r in rows if r["sophia_gap"] < r["adam_gap"])
    print("      Sophia-G closer to floor on %d / %d budgets"
          % (n_a, len(rows)))
    if len(rows) > 1:
        f, l = rows[0], rows[-1]
        print("      from %d to %d iters: adam %.4e -> %.4e, sophia %.4e -> %.4e"
              % (f["budget_iters"], l["budget_iters"], f["adam_train_loss"],
                 l["adam_train_loss"], f["sophia_train_loss"],
                 l["sophia_train_loss"]))


def _print_curves(rows: Sequence[dict]) -> None:
    """budget(x, log) vs train loss(y, log) ASCII 곡선. A=adam, s=sophia."""
    print("      train loss vs iteration budget  (A=adam, s=sophia, log-log)")
    W, HN = 60, 14
    xs = [r["budget_iters"] for r in rows]
    ys = [r["adam_train_loss"] for r in rows] + \
         [r["sophia_train_loss"] for r in rows]
    if len(xs) < 2 or min(xs) <= 0:
        return
    x0, x1 = math.log10(min(xs)), math.log10(max(xs))
    y0, y1 = math.log10(max(min(ys), 1e-12)), math.log10(max(ys))
    if y1 - y0 < 1e-9:
        return

    def sx(v):
        return 0 if x1 == x0 else int(round(
            (math.log10(v) - x0) / (x1 - x0) * (W - 1)))

    def sy(v):
        t = (math.log10(max(v, 1e-12)) - y0) / (y1 - y0)
        return int(round((1.0 - t) * (HN - 1)))

    grid = [[" "] * W for _ in range(HN)]

    def put(cx, cy, ch):
        # 두 곡선이 같은 칸에 겹치면 '*' 로 표시 (덮어쓰기 방지)
        if grid[cy][cx] == "A" and ch == "s":
            grid[cy][cx] = "*"
        else:
            grid[cy][cx] = ch

    for key, ch in (("adam_train_loss", "A"), ("sophia_train_loss", "s")):
        prev = None
        for r in rows:
            cx, cy = sx(r["budget_iters"]), sy(r[key])
            if prev:
                px, py = prev
                if cx == px:
                    for yy in range(min(py, cy), max(py, cy) + 1):
                        put(cx, yy, ch)
                else:
                    put(cx, cy, ch)
            put(cx, cy, ch)
            prev = (cx, cy)
    print("      %9s +%s+" % ("", "-" * W))
    for i, line in enumerate(grid):
        lbl = ""
        if i == 0:
            lbl = "%.2e" % (10 ** y1)
        elif i == HN - 1:
            lbl = "%.2e" % (10 ** y0)
        print("      %9s |%s|" % (lbl[:9], "".join(line)))
    print("      %9s +%s+" % ("", "-" * W))
    print("      legend: A=adam  s=sophia  *=overlap (near-identical)")
    print("      %*s%d%s%d%s" % (11, "", min(xs),
                                " " * max(1, W - 22), max(xs), " (iters)"))
# --------------------------------------------------------------------------- #
# 4. main
# --------------------------------------------------------------------------- #
def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="Budget sweep: Adam vs Sophia-G at several iteration budgets")
    p.add_argument("--budgets", default="10:3000:10",
                   help="예산 목록: '10,20,50' 또는 'start:stop:step' "
                        "(기본 10:3000:10)")
    p.add_argument("--adam-lr", type=float, default=3e-4)
    p.add_argument("--sophia-lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.05)
    p.add_argument("--lr-sweep", action="store_true",
                   help="먼저 lr 스윕으로 각 optimizer 의 최적 lr 을 찾는다")
    p.add_argument("--sweep-iters", type=int, default=150)
    p.add_argument("--n-times", type=int, default=12)
    p.add_argument("--horizon", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gnb-batch", type=int, default=256)
    p.add_argument("--outdir", default=".")
    p.add_argument("--quiet", action="store_true", help="진행 출력 생략")
    args = p.parse_args(argv)

    budgets = parse_budgets(args.budgets)

    print("=" * 78)
    print(" Budget Sweep: Adam vs Sophia-G across iteration budgets")
    print("=" * 78)
    print(" budgets      : " + str(budgets))
    print(" model        : linear regression, %d features, %d params"
          % (FEATURE_DIM, PARAM_DIM))
    print(" data         : n_times=%d, horizon=%g, seed=%d"
          % (args.n_times, args.horizon, args.seed))

    # lr 스윕 (옵션): 각 optimizer 에게 자기 최적 lr 을 준다.
    if args.lr_sweep:
        tr_probe, _ = build_datasets(n_times=args.n_times,
                                     horizon=args.horizon, seed=args.seed)
        print("[lr sweep] 각 optimizer 의 최적 lr 탐색 ...")
        for kind in ("adam", "sophia"):
            best_lr, best_v = None, float("inf")
            for cand in [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]:
                h = run_optimizer(kind, cand, args.sweep_iters, tr_probe,
                                  tr_probe, None, eval_every=args.sweep_iters,
                                  gamma=args.gamma, gnb_batch=args.gnb_batch,
                                  seed=args.seed)
                v = h.train[-1]
                print("      %-7s lr=%.0e -> %.4e" % (kind, cand, v))
                if v < best_v:
                    best_lr, best_v = cand, v
            if kind == "adam":
                args.adam_lr = best_lr
            else:
                args.sophia_lr = best_lr
        print("      chosen lr: adam=%g, sophia=%g" % (args.adam_lr,
                                                       args.sophia_lr))

    os.makedirs(args.outdir, exist_ok=True)
    print("[run] lr_adam=%g, lr_sophia=%g, gamma=%g"
          % (args.adam_lr, args.sophia_lr, args.gamma))
    print("[run] 각 예산마다 w=0 에서 처음부터 학습 (fresh training per budget)")

    res = run_budget_sweep(budgets, args.adam_lr, args.sophia_lr, args.gamma,
                           args.n_times, args.horizon, args.outdir, args.seed,
                           gnb_batch=args.gnb_batch, verbose=not args.quiet)
    print("      train samples=%d, test samples=%d" % (res["n_train"],
                                                       res["n_test"]))
    print("[done]")


if __name__ == "__main__":
    main(sys.argv[1:])