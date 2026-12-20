"""
===============================================================================
 2-D Three-Body (삼체) 시뮬레이션 — 바닥라 Python 구현 (표준 라이브러리만 사용)
-------------------------------------------------------------------------------
 뉴턴 중력 하에서 3개 천체의 운동을 적분한다.

    m_i · a_i = G · Σ_{j≠i} m_j · (r_j − r_i) / |r_j − r_i|³      (i = A, B, C)

 적분기: velocity Verlet (심플렉틱 — 에너지 드리프트가 매우 작음)

 매 step 기록되는 천체별 파생량:
   speed   = |v_i|
   ang_mom = 궤도 각운동량(단위질량)  L = x·v_y − y·v_x   (질량중심 기준)
   theta   = 위상각 arg(x + i y)                        (질량중심 기준)
   omega   = 각속도  ω = dθ/dt = (x·a_y − y·a_x)/(x²+y²)
             (질점 천체엔 자체 spin이 없어 궤도 운동의 각속도를 제공)
   system  : 총운동에너지, 총각운동량, 총에너지(보존 체크)

 세팅은 dict / JSON / 프리셋 모두 지원:
   python three_body.py --preset figure8 --steps 6300
   python three_body.py --config my_setup.json --out out.csv
   python three_body.py --preset random --seed 7 --steps 20000 --dt 0.0005
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "Body",
    "ThreeBodySim",
    "PRESETS",
    "make_config",
    "preset_config",
    "simulate",
]

# ============================================================================ #
# 0. 설정(Config) 구조 — dict 그대로, JSON 파일로 주고받을 수 있다
# ============================================================================ #
# {
#   "G": 1.0,          # 중력상수
#   "dt": 0.001,       # 시간 간격
#   "steps": 3000,     # 적분할 step 수
#   "softening": 0.0,  # 충돌 방지용 Plummer softening (0이면 순수 뉴턴 중력)
#   "bodies": [
#       {"name": "A", "mass": 1.0, "x": .., "y": .., "vx": .., "vy": ..},
#       ... (정확히 3개)
#   ],
# }


@dataclass
class Body:
    """2D 질점 천체."""

    name: str
    mass: float
    x: float
    y: float
    vx: float
    vy: float
    radius: float = 0.05  # 시각화/정보용. 물리에는 영향 없음.

    @classmethod
    def from_dict(cls, d: Dict) -> "Body":
        return cls(
            name=str(d.get("name", "?")),
            mass=float(d["mass"]),
            x=float(d.get("x", 0.0)),
            y=float(d.get("y", 0.0)),
            vx=float(d.get("vx", 0.0)),
            vy=float(d.get("vy", 0.0)),
            radius=float(d.get("radius", 0.05)),
        )


# ============================================================================ #
# 1. 프리셋 — 원하는 출발점에서 출발해 dict/JSON으로 덮어쓰면 된다
# ============================================================================ #
PRESETS: Dict[str, Dict] = {
    # --- (a) 팔자 운동: 3등질량의 유일한 닫힌 궤도 (Chenciner–Montgomery) ---
    #     G = 1, m = 1, 주기 ≈ 6.32591398
    "figure8": {
        "G": 1.0,
        "dt": 0.001,
        "steps": 6300,          # 한 주기
        "softening": 0.0,
        "bodies": [
            {"name": "A", "mass": 1.0, "x": 0.97000436,
             "y": -0.24308753, "vx": -0.4662036850, "vy": -0.4323657300},
            {"name": "B", "mass": 1.0, "x": -0.97000436,
             "y": 0.24308753, "vx": -0.4662036850, "vy": -0.4323657300},
            {"name": "C", "mass": 1.0, "x": 0.0,
             "y": 0.0, "vx": 0.93240737, "vy": 0.86473146},
        ],
    },
    # --- (b) 태양–지구–목성 형 (단위: AU, 년, 태양질량 → G = 4π²) ---
    "solar": {
        "G": 4.0 * math.pi ** 2,
        "dt": 0.002,
        "steps": 12000,         # ≈ 24 년
        "softening": 0.0,
        "bodies": [
            {"name": "Sun", "mass": 1.0, "x": 0.0, "y": 0.0, "vx": 0.0, "vy": 0.0},
            {"name": "Earth", "mass": 3.003e-6, "x": 1.0, "y": 0.0, "vx": 0.0,
             "vy": 2.0 * math.pi},
            {"name": "Jupiter", "mass": 9.5458e-4, "x": 5.2026, "y": 0.0, "vx": 0.0,
             "vy": 2.0 * math.pi / math.sqrt(5.2026)},
        ],
    },
    # --- (c) 쌍성 + 멀리 떨어진 제3체 (준안정 구조) ---
    "binary_plus_third": {
        "G": 1.0,
        "dt": 0.001,
        "steps": 10000,
        "softening": 0.0,
        "bodies": [
            {"name": "A", "mass": 1.0, "x": -0.5, "y": 0.0, "vx": 0.0, "vy": -0.7},
            {"name": "B", "mass": 1.0, "x": 0.5, "y": 0.0, "vx": 0.0, "vy": 0.7},
            {"name": "C", "mass": 0.3, "x": 0.0, "y": 3.0, "vx": -1.6, "vy": 0.0},
        ],
    },
}


def preset_config(preset: str) -> Dict:
    """프리셋 이름 → 설정 dict (깊은 복사)."""
    if preset not in PRESETS:
        raise KeyError(f"알 수 없는 프리셋: {preset!r}. 사용 가능: {sorted(PRESETS)}")
    return json.loads(json.dumps(PRESETS[preset]))  # deep copy


def _zero_total_momentum(bodies: List[Dict]) -> None:
    """총 운동량을 0으로 보정 → 질량중심이 원점에 정지해 있는 채로 시작."""
    M = sum(b["mass"] for b in bodies)
    px = sum(b["mass"] * b["vx"] for b in bodies) / M
    py = sum(b["mass"] * b["vy"] for b in bodies) / M
    for b in bodies:
        b["vx"] -= px
        b["vy"] -= py


def _random_config(rng: random.Random) -> Dict:
    """카오스적인 랜덤 초기조건 (에너지이 크지 않게)."""
    bodies = []
    for name in "ABC":
        r = rng.uniform(1.0, 2.0)
        ang = rng.uniform(0.0, 2.0 * math.pi)
        v = rng.uniform(0.30, 0.65)
        ang_v = ang + math.pi / 2 + rng.uniform(-0.4, 0.4)
        bodies.append({
            "name": name,
            "mass": rng.uniform(0.5, 1.5),
            "x": r * math.cos(ang), "y": r * math.sin(ang),
            "vx": v * math.cos(ang_v), "vy": v * math.sin(ang_v),
        })
    return {"G": 1.0, "dt": 0.0005, "steps": 6000, "softening": 0.02, "bodies": bodies}


def make_config(
    preset: Optional[str] = None,
    seed: Optional[int] = None,
    steps: Optional[int] = None,
    dt: Optional[float] = None,
    G: Optional[float] = None,
    softening: Optional[float] = None,
    bodies: Optional[Sequence[Dict]] = None,
) -> Dict:
    """
    최종 설정 dict를 만든다.
      bodies 가 주어지면 그 물리 세팅을 그대로 쓰고,
      preset / seed 로 프리셋(또는 random)을 고른 뒤,
      steps/dt/G/softening 은 값이 주어지면 덮어쓴다.
    """
    if bodies is not None:
        if len(bodies) != 3:
            raise ValueError(
                f"삼체 시뮬레이션에는 천체가 정확히 3개여야 합니다 (입력 {len(bodies)}개)."
            )
        cfg: Dict = {
            "G": 1.0, "dt": 0.001, "steps": 3000, "softening": 0.0,
            "bodies": [dict(b) for b in bodies],
        }
    elif preset == "random" or (preset is None and seed is not None):
        cfg = _random_config(random.Random(seed))
    elif preset is not None:
        cfg = preset_config(preset)
    else:
        cfg = preset_config("figure8")

    if steps is not None:
        cfg["steps"] = int(steps)
    if dt is not None:
        cfg["dt"] = float(dt)
    if G is not None:
        cfg["G"] = float(G)
    if softening is not None:
        cfg["softening"] = float(softening)

    for i, b in enumerate(cfg["bodies"]):
        b.setdefault("name", "ABC"[i])
        b.setdefault("mass", 1.0)
        b.setdefault("x", 0.0)
        b.setdefault("y", 0.0)
        b.setdefault("vx", 0.0)
        b.setdefault("vy", 0.0)
    # 총 운동량을 0으로 맞춰 질량중심이 정지하게 한다(권장)
    _zero_total_momentum(cfg["bodies"])
    cfg.setdefault("record_every", 1)
    return cfg


# ============================================================================ #
# 2. 시뮬레이터
# ============================================================================ #
@dataclass
class Frame:
    """한 시점의 스냅샷."""

    t: float
    bodies: List[Dict]           # 천체별 x,y,vx,vy,speed,ang_mom,theta,omega
    kinetic: float               # 시스템 총운동에너지
    potential: float             # 시스템 총퍼텐셜에너지
    ang_mom_total: float         # 시스템 총각운동량 (z 성분)

    @property
    def energy(self) -> float:
        """총에너지 (운동 + 퍼텐셜). 시간이 지나도 거의 일정해야 한다."""
        return self.kinetic + self.potential


class ThreeBodySim:
    """velocity Verlet 으로 2D 삼체 문제를 적분한다."""

    def __init__(self, config: Dict) -> None:
        self.config = config
        self.G: float = float(config["G"])
        self.dt: float = float(config["dt"])
        self.steps: int = int(config["steps"])
        self.softening: float = float(config.get("softening", 0.0))
        self.record_every: int = max(1, int(config.get("record_every", 1)))

        bodies = [Body.from_dict(b) for b in config["bodies"]]
        if len(bodies) != 3:
            raise ValueError("천체는 정확히 3개여야 합니다.")
        self.bodies: List[Body] = bodies

        self.t: float = 0.0
        self.acc: List[Tuple[float, float]] = self._accelerations()

    # ---------------------------- 물리 ---------------------------- #
    def _accelerations(self) -> List[Tuple[float, float]]:
        """뉴턴 중력(소프트닝 포함)으로 각 천체의 가속도를 구한다."""
        B = self.bodies
        eps2 = self.softening ** 2
        acc = [(0.0, 0.0)] * len(B)
        for i in range(len(B)):
            ax = ay = 0.0
            for j in range(len(B)):
                if i == j:
                    continue
                dx = B[j].x - B[i].x
                dy = B[j].y - B[i].y
                r2 = dx * dx + dy * dy + eps2
                inv_r3 = 1.0 / (r2 * math.sqrt(r2))
                s = self.G * B[j].mass * inv_r3
                ax += s * dx
                ay += s * dy
            acc[i] = (ax, ay)
        return acc

    def _energies(self) -> Tuple[float, float]:
        """(총운동에너지, 총퍼텐셜에너지)"""
        ke = 0.0
        pe = 0.0
        eps2 = self.softening ** 2
        for i, b in enumerate(self.bodies):
            ke += 0.5 * b.mass * (b.vx * b.vx + b.vy * b.vy)
            for j in range(i + 1, len(self.bodies)):
                o = self.bodies[j]
                dx, dy = o.x - b.x, o.y - b.y
                r = math.sqrt(dx * dx + dy * dy + eps2)
                pe -= self.G * b.mass * o.mass / r
        return ke, pe

    def _com_frame(self) -> Tuple[float, float, float, float]:
        """(cx, cy, cvx, cvy) 질량중심의 위치·속도."""
        M = sum(b.mass for b in self.bodies)
        cx = sum(b.mass * b.x for b in self.bodies) / M
        cy = sum(b.mass * b.y for b in self.bodies) / M
        cvx = sum(b.mass * b.vx for b in self.bodies) / M
        cvy = sum(b.mass * b.vy for b in self.bodies) / M
        return cx, cy, cvx, cvy

    # ---------------------------- 적분 ---------------------------- #
    def advance(self) -> None:
        """한 time step 전진 (velocity Verlet)."""
        dt = self.dt
        half = 0.5 * dt
        B = self.bodies
        for i, b in enumerate(B):
            ax, ay = self.acc[i]
            b.vx += ax * half
            b.vy += ay * half
            b.x += b.vx * dt
            b.y += b.vy * dt
        self.acc = self._accelerations()
        for i, b in enumerate(B):
            ax, ay = self.acc[i]
            b.vx += ax * half
            b.vy += ay * half
        self.t += dt

    # ---------------------------- 기록 ---------------------------- #
    def snapshot(self) -> Frame:
        cx, cy, cvx, cvy = self._com_frame()
        ke, pe = self._energies()
        rows: List[Dict] = []
        ang_total = 0.0
        for i, b in enumerate(self.bodies):
            # 질량중심 기준 상대 위치/속도
            x, y = b.x - cx, b.y - cy
            vx, vy = b.vx - cvx, b.vy - cvy
            ax, ay = self.acc[i]
            r2 = x * x + y * y
            speed = math.hypot(vx, vy)
            ang_mom = x * vy - y * vx          # 단위질량 궤도 각운동량
            theta = math.atan2(y, x)           # 위상각
            omega = (x * ay - y * ax) / r2 if r2 > 0.0 else 0.0  # 각속도 dθ/dt
            ang_total += b.mass * ang_mom
            rows.append({
                "name": b.name, "mass": b.mass,
                "x": x, "y": y, "vx": vx, "vy": vy,
                "speed": speed, "ang_mom": ang_mom,
                "theta": theta, "omega": omega,
            })
        return Frame(t=self.t, bodies=rows, kinetic=ke, potential=pe,
                     ang_mom_total=ang_total)

    def run(self, record: bool = True) -> "Trajectory":
        """steps 만큼 적분하고 (필요 시) 매 step 기록한 Trajectory 를 반환."""
        frames: List[Frame] = [self.snapshot()] if record else []
        for step in range(1, self.steps + 1):
            self.advance()
            if record and step % self.record_every == 0:
                frames.append(self.snapshot())
        return Trajectory(
            t0=0.0, dt=self.dt, G=self.G, config=self.config,
            frames=frames, names=[b.name for b in self.bodies],
        )


# ============================================================================ #
# 3. Trajectory — 기록 조회 / CSV 내보내기
# ============================================================================ #
CSV_COLUMNS = [
    "step", "t", "body", "mass",
    "x", "y", "vx", "vy",          # 위치·속도 (질량중심 기준)
    "speed", "ang_mom", "theta", "omega",   # 속력·각운동량·위상각·각속도
    "kinetic", "potential", "energy", "ang_mom_total",  # 시스템 보존량
]


@dataclass
class Trajectory:
    """시뮬레이션 기록."""

    t0: float
    dt: float
    G: float
    config: Dict
    frames: List[Frame]
    names: List[str]

    # ------------------------- 조회 헬퍼 ------------------------- #
    def times(self) -> List[float]:
        return [f.t for f in self.frames]

    def series(self, body: str, key: str) -> List[float]:
        """천체 이름 + 키 → 시계열. (예: series("A", "omega"))"""
        return [f_b[key] for f in self.frames for f_b in f.bodies
                if f_b["name"] == body]

    def states(self) -> List[List[float]]:
        """
        매 step의 12차원 상태 벡터 [x,y,vx,vy] × 3천체 (질량중심 기준).
        회귀/학습에서의 '미래 상태' 지도값으로 쓴다.
        """
        out: List[List[float]] = []
        for f in self.frames:
            row: List[float] = []
            for b in f.bodies:
                row.extend([b["x"], b["y"], b["vx"], b["vy"]])
            out.append(row)
        return out

    def energy_drift(self) -> Tuple[float, float]:
        """(상대 에너지 드리프트, 절대 각운동량 변화) — 적분 품질 체크."""
        if not self.frames:
            return 0.0, 0.0
        e0 = self.frames[0].energy
        emax = max(abs(f.energy - e0) for f in self.frames)
        l0 = self.frames[0].ang_mom_total
        dl = abs(self.frames[-1].ang_mom_total - l0)
        return emax / max(abs(e0), 1e-30), dl

    # ------------------------- CSV 내보내기 ------------------------- #
    def to_csv(self, path: str) -> None:
        with open(path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(CSV_COLUMNS)
            for step, f in enumerate(self.frames):
                for b in f.bodies:
                    w.writerow([
                        step, f"{f.t:.9g}", b["name"], f"{b['mass']:.9g}",
                        f"{b['x']:.9g}", f"{b['y']:.9g}",
                        f"{b['vx']:.9g}", f"{b['vy']:.9g}",
                        f"{b['speed']:.9g}", f"{b['ang_mom']:.9g}",
                        f"{b['theta']:.9g}", f"{b['omega']:.9g}",
                        f"{f.kinetic:.9g}", f"{f.potential:.9g}",
                        f"{f.energy:.9g}", f"{f.ang_mom_total:.9g}",
                    ])

    def summary(self) -> str:
        drift, dl = self.energy_drift()
        names = ", ".join(self.names)
        return (
            f"steps={len(self.frames) - 1}  dt={self.dt}  T={(len(self.frames) - 1) * self.dt}\n"
            f"bodies: {names}\n"
            f"energy drift (rel): {drift:.3e}   |dL_total|: {dl:.3e}"
        )


def simulate(config: Dict) -> Trajectory:
    """설정 dict로 시뮬레이션을 돌리고 기록을 반환한다."""
    return ThreeBodySim(config).run(record=True)


# ============================================================================ #
# 4. CLI
# ============================================================================ #
def _print_frame(frame: Frame, step: int) -> None:
    print(f"  [step {step:>6}]  t = {frame.t:.5f}")
    for b in frame.bodies:
        print(
            f"     {b['name']:>8}:  pos=({b['x']:+.5f}, {b['y']:+.5f})"
            f"  vel=({b['vx']:+.5f}, {b['vy']:+.5f})"
            f"  speed={b['speed']:.5f}"
            f"  omega={b['omega']:+.5f}"
            f"  L={b['ang_mom']:+.5f}"
        )
    print(f"     system:  E={frame.energy:+.6f}   L_total={frame.ang_mom_total:+.6f}")


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="2D 삼체(three-body) 시뮬레이션 — 설정/기록/CSV 내보내기"
    )
    p.add_argument("--preset", choices=sorted(PRESETS) + ["random"], default=None,
                   help="물리 세팅 프리셋 (기본: figure8)")
    p.add_argument("--config", default=None, help="사용자 설정 JSON 파일 경로")
    p.add_argument("--seed", type=int, default=None, help="random 프리셋 시드")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--dt", type=float, default=None)
    p.add_argument("-G", "--G", type=float, default=None, dest="G")
    p.add_argument("--softening", type=float, default=None)
    p.add_argument("--out", default=None, help="결과 CSV 저장 경로")
    args = p.parse_args(argv)

    if args.config:
        with open(args.config, "r", encoding="utf-8") as fh:
            cfg = json.load(fh)
    else:
        cfg = make_config(preset=args.preset, seed=args.seed, steps=args.steps,
                          dt=args.dt, G=args.G, softening=args.softening)

    print("=" * 78)
    print(" 2D 삼체 시뮬레이션")
    print("=" * 78)
    print(f"  G = {cfg['G']}   dt = {cfg['dt']}   steps = {cfg['steps']}   "
          f"softening = {cfg.get('softening', 0.0)}")
    for b in cfg["bodies"]:
        print(f"  {b.get('name', '?'):>8}: m={b['mass']:<10.6g} "
              f"pos=({b.get('x', 0):+.5f}, {b.get('y', 0):+.5f}) "
              f"vel=({b.get('vx', 0):+.5f}, {b.get('vy', 0):+.5f})")

    traj = simulate(cfg)
    drift, dl = traj.energy_drift()
    print("-" * 78)
    print(" " + traj.summary().replace("\n", "\n "))
    if drift > 1e-6:
        print(f"  [WARN] energy drift = {drift:.2e} (too large) -> use smaller dt")
    print("-" * 78)
    n = len(traj.frames) - 1
    for step in (0, n // 4, n // 2, 3 * n // 4, n):
        _print_frame(traj.frames[step], step)

    if args.out:
        traj.to_csv(args.out)
        print(f"\n  CSV 저장: {args.out}  (컬럼: {', '.join(CSV_COLUMNS)})")


if __name__ == "__main__":
    main()