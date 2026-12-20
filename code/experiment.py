"""
===============================================================================
 Three-Body Orbit Prediction: Adam vs Sophia (동일 예산 비교 실험)
-------------------------------------------------------------------------------
 three_body.py 로 만든 물리 시뮬레이션 데이터로
   초기 상태 s0 (12차원) + 시점 tau  ->  시점의 상태 변화량  d_state
 를 예측하는 회귀 문제를 풀고,
 같은 예산(같은 iteration, 같은 mini-batch)에서
   * Adam      (adam.py)
   * Sophia-G  (sophia.py, GNB 헤시안 추정기)
 의 수렴 속도/최종 성능을 비교한다.

 모델:  hat(d_state) = W . phi(s0, tau)          (W: 12 x 96, 선형 회귀)
   phi = [1, s0(12), 2차 교차항(78), tau, tau^2, tau^3, sin(pi*tau), cos(pi*tau)]
 손실:  L(W) = (1/M) * sum || W.phi - d_state ||^2
 그라디언트: 해석적(유한차분 아님). Sophia용 헤시안 대각선은
        GNB(Algorithm 2: 라벨/출력 리샘플링)으로 추정한다.

 실행:
   python experiment.py                       # 기본 설정으로 전체 비교
   python experiment.py --iters 600 --lr-sweep
   python experiment.py --help
===============================================================================
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from copy import deepcopy
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import three_body as tb
from adam import Adam
from adam import cosine_lr_with_warmup as adam_cosine_lr
from sophia import Sophia, gnb_hessian_diag_from_sample_grads
from sophia import cosine_lr_with_warmup as sophia_cosine_lr

STATE_DIM = 12          # 3천체 x (x, y, vx, vy)
# 1(편향) + 12(1차) + 78(2차 교차) = 91
BASE_FEATURES = 1 + STATE_DIM + STATE_DIM * (STATE_DIM + 1) // 2
TIME_FEATURES = ["tau", "tau2", "tau3", "sin", "cos"]   # 5개 시간 기저
# 상태 x 시간 교차항:  d_x ~= v_x*t + 0.5*a_x*t^2  ->  s0_i * {tau, tau^2} (24개)
# (삼체 궤도의 1차 테일러 전개에 해당하는 물리적으로 필수적인 항)
CROSS_FEATURES = 2 * STATE_DIM
# 쌍별 중력 기하항: 뉴턴 법칙의 핵심인 (dx, dy)/r^3 과 1/r^2 (3쌍 x 3 = 9개)
# 가속도는 1/r^2 유리함수라 다항 기저만으로는 표현이 안 된다. 이 항을 넣으면
# 속도(vx, vy) 예측 정확도가 크게 오른다.
GRAV_FEATURES = 9
FEATURE_DIM = (BASE_FEATURES + len(TIME_FEATURES) + CROSS_FEATURES
               + GRAV_FEATURES)                                        # 129
PARAM_DIM = STATE_DIM * FEATURE_DIM                               # 1152


# ============================================================================ #
# 1. 특징 맵
# ============================================================================ #
def features(s0: Sequence[float], tau: float) -> List[float]:
    """
    (s0, tau) -> 특징 벡터 phi (길이 FEATURE_DIM).
      - 상수 1 + s0 12개: 현재 상태
      - 2차 교차항 78개: 천체 쌍별 상호작용 (중력은 거리의 제곱에 반비례하므로
        위치의 곱이 핵심 비선형 기저가 된다)
      - 시간 기저 5개: tau, tau^2, tau^3, sin(pi*tau), cos(pi*tau)
    """
    phi: List[float] = [1.0]
    phi.extend(s0)
    for i in range(STATE_DIM):
        si = s0[i]
        for j in range(i, STATE_DIM):
            phi.append(si * s0[j])
    tau2 = tau * tau
    phi.append(tau)
    phi.append(tau2)
    phi.append(tau2 * tau)
    phi.append(math.sin(math.pi * tau))
    phi.append(math.cos(math.pi * tau))
    # 상태 x 시간 교차항 (위치/속도의 시간 전개를 표현)
    for i in range(STATE_DIM):
        phi.append(s0[i] * tau)
    for i in range(STATE_DIM):
        phi.append(s0[i] * tau2)
    # 쌍별 중력 기하항: a_i = G * sum_j m_j * (r_j - r_i)/|r_j-r_i|^3
    for (bi, bj) in ((0, 1), (0, 2), (1, 2)):
        dx = s0[4 * bj] - s0[4 * bi]
        dy = s0[4 * bj + 1] - s0[4 * bi + 1]
        r2 = dx * dx + dy * dy
        r = math.sqrt(max(r2, 1e-18))
        r3 = r2 * r
        phi.append(dx / r3)      # 수평 방향 가속도 기하
        phi.append(dy / r3)      # 수직 방향 가속도 기하
        phi.append(1.0 / r2)     # 강도
    return phi


# ============================================================================ #
# 2. 데이터셋 — three_body.py 시뮬레이션으로부터 (s0, tau) -> d_state 샘플 생성
# ============================================================================ #
class Sample:
    """회귀 샘플 하나: (phi(s0,tau), d_state = s(t) - s0)."""

    __slots__ = ("phi", "target")

    def __init__(self, phi: List[float], target: List[float]) -> None:
        self.phi = phi
        self.target = target


class Dataset:
    """트레인/테스트 샘플 묶음."""

    def __init__(self, samples: List[Sample], meta: Optional[Dict] = None) -> None:
        self.samples = samples
        self.meta = meta or {}

    def __len__(self) -> int:
        return len(self.samples)

    def target_scale(self) -> float:
        """지도값(d_state)의 RMS — 손실/수렴 기준 정규화에 쓴다."""
        n = len(self.samples)
        if n == 0:
            return 1.0
        s = 0.0
        for smp in self.samples:
            for v in smp.target:
                s += v * v
        return math.sqrt(s / (n * STATE_DIM))


def perturb_config(cfg: Dict, rng: random.Random, pos_scale: float = 0.15,
                   vel_scale: float = 0.05) -> Dict:
    """초기조건에 작은 노이즈를 주어 같은 프리셋에서도 다양한 궤도를 만든다."""
    c = deepcopy(cfg)
    for b in c["bodies"]:
        b["x"] += rng.gauss(0.0, pos_scale)
        b["y"] += rng.gauss(0.0, pos_scale)
        b["vx"] += rng.gauss(0.0, vel_scale)
        b["vy"] += rng.gauss(0.0, vel_scale)
    return c


def trajectory_to_samples(cfg: Dict, n_times: int, horizon: float,
                          stride: int = 1) -> List[Sample]:
    """
    한 설정으로 시뮬레이션을 돌려 (s0, tau) -> d_state 샘플 n_times 개를 만든다.
      horizon = 사용할 총 시간(초). tau = (m+1)/(n_times+1) 로 균등 분할.
    horizon/steps 비율로 시뮬 길이를 자동 조절해 비용을 줄인다.
    """
    need_steps = max(2, int(round(horizon / cfg["dt"])))
    cfg = dict(cfg)
    cfg["steps"] = min(int(cfg["steps"]), need_steps)
    traj = tb.simulate(cfg)
    states = traj.states()
    s0 = states[0]
    n_avail = len(states) - 1
    samples: List[Sample] = []
    for m in range(1, n_times + 1):
        tau = m / (n_times + 1.0)
        idx = min(n_avail, int(round(tau * n_avail)))
        st = states[idx]
        d_state = [st[k] - s0[k] for k in range(STATE_DIM)]
        samples.append(Sample(features(s0, tau), d_state))
    return samples


def make_traj_configs(split: str, seed: int) -> List[Tuple[str, Dict]]:
    """
    split = "train" | "test" 에 따라 궤도 설정 목록을 만든다.
    프리셋별로 서로 다른 seed를 써서 트레인/테스트가 겹치지 않게 한다.
    """
    rng = random.Random(seed)
    specs: List[Tuple[str, Dict]] = []
    base_specs: List[Tuple[str, Dict]] = []

    # (a) figure-8: 등질량 3체의 주기운동
    f8 = tb.preset_config("figure8")
    f8["softening"] = 0.01
    base_specs.append(("figure8", f8))

    # (b) 태양-지구-목성: 질량/거리 스케일이 매우 이질적
    base_specs.append(("solar", tb.preset_config("solar")))

    # (c) 쌍성 + 제3체
    base_specs.append(("binary", tb.preset_config("binary_plus_third")))

    # (d) 랜덤 카오스 궤도 (질량도 랜덤)
    for k in range(6):
        base_specs.append(
            ("random", tb.make_config(preset="random", seed=1000 + k))
        )

    for name, cfg in base_specs:
        for rep in range(3):
            specs.append((f"{name}#{rep}", perturb_config(cfg, rng)))
    return specs


def build_datasets(n_times: int, horizon: float, seed: int,
                   train_frac: float = 0.7) -> Tuple[Dataset, Dataset]:
    """전체 궤도 설정을 트레인/테스트로 나누어 Dataset 을 만든다."""
    specs = make_traj_configs("all", seed)
    rng = random.Random(seed + 777)
    rng.shuffle(specs)
    n_train = int(len(specs) * train_frac)

    train_specs, test_specs = specs[:n_train], specs[n_train:]
    train_samples: List[Sample] = []
    for _, cfg in train_specs:
        train_samples.extend(trajectory_to_samples(cfg, n_times, horizon))
    test_samples: List[Sample] = []
    for _, cfg in test_specs:
        test_samples.extend(trajectory_to_samples(cfg, n_times, horizon))

    meta = {
        "n_train_traj": len(train_specs),
        "n_test_traj": len(test_specs),
        "n_times": n_times,
        "horizon": horizon,
        "train_specs": [n for n, _ in train_specs],
        "test_specs": [n for n, _ in test_specs],
    }
    return Dataset(train_samples, meta), Dataset(test_samples, meta)


# ============================================================================ #
# 3. 모델 — 선형 회귀  hat(d_state) = W . phi     (W: 12 x 96)
# ============================================================================ #
def params_to_matrix(w: Sequence[float]) -> List[List[float]]:
    """flat 파라미터(길이 12*96) -> 12 x 96 행렬. (호출마다 1회만 쓸 것)"""
    return [list(w[k * FEATURE_DIM:(k + 1) * FEATURE_DIM])
            for k in range(STATE_DIM)]


def _dot(row: Sequence[float], phi: Sequence[float]) -> float:
    s = 0.0
    for j in range(FEATURE_DIM):
        s += row[j] * phi[j]
    return s


def predict_from(W: Sequence[Sequence[float]], phi: Sequence[float],
                 ) -> List[float]:
    """이미 펼쳐둔 W 에서 12차원 예측."""
    return [_dot(W[k], phi) for k in range(STATE_DIM)]


def predict(w: Sequence[float], phi: Sequence[float]) -> List[float]:
    """12차원 예측 벡터 (편의용 — 내부 루프에서는 W 를 재사용한다)."""
    return predict_from(params_to_matrix(w), phi)


def loss_and_grad(w: Sequence[float], samples: Sequence[Sample],
                  ) -> Tuple[float, List[float]]:
    """
    (MSE/2, gradient) — mini-batch 지원, 해석적 그라디언트.
      L = (1/B) * sum || r ||^2 / 2 ,   r = W.phi - target
      dL/dW[k][j] = (1/B) * sum r_k * phi_j
    """
    B = len(samples)
    if B == 0:
        raise ValueError("빈 배치입니다.")
    W = params_to_matrix(w)
    grad_rows: List[List[float]] = [[0.0] * FEATURE_DIM for _ in range(STATE_DIM)]
    total = 0.0
    for smp in samples:
        phi = smp.phi
        tgt = smp.target
        r: List[float] = []
        for k in range(STATE_DIM):
            rk = _dot(W[k], phi) - tgt[k]
            r.append(rk)
            total += rk * rk
        for k in range(STATE_DIM):
            rk = r[k]
            if rk == 0.0:
                continue
            grow = grad_rows[k]
            for j in range(FEATURE_DIM):
                grow[j] += rk * phi[j]
    inv = 1.0 / B
    loss = 0.5 * total * inv
    grad: List[float] = []
    for k in range(STATE_DIM):
        grow = grad_rows[k]
        grad.extend([g * inv for g in grow])
    return loss, grad


def full_loss(w: Sequence[float], ds: Dataset) -> float:
    """전체 데이터셋 MSE/2."""
    loss, _ = loss_and_grad(w, ds.samples)
    return loss


class GramModel:
    """
    선형회귀의 full-batch 손실/그래디언트를 Gram 행렬로 빠르게 계산한다.

      G[j][l] = (1/M) * sum_b phi_bj * phi_bl            (96 x 96, 상삼각만 채움)
      c[k][j] = (1/M) * sum_b phi_bj * y_bk              (출력 좌표별 정규방정식 RHS)

      L = (1/2M) sum_{b,k} (w_k.phi_b - y_bk)^2
        = sum_k [ 0.5 * w_k^T G w_k  -  w_k^T c_k ]  +  0.5 * (1/M) sum y^2
      grad W[k][:] = G w_k - c_k

    장점: 손실/그래디언트가 순수하게 파라미터만의 함수가 되어
    mini-batch 샘플링/루프 없이 iteration 당 12번의 96x96 matvec 로 끝난다.
    (표본 루프 대비 약 10~30배 빠르고, 통계량이 정확해진다.)
    """

    def __init__(self, ds: Dataset) -> None:
        self.n = len(ds.samples)
        D = FEATURE_DIM
        G = [[0.0] * D for _ in range(D)]
        c = [[0.0] * D for _ in range(STATE_DIM)]
        yy = 0.0
        for smp in ds.samples:
            phi = smp.phi
            tgt = smp.target
            for j in range(D):
                pj = phi[j]
                if pj == 0.0:
                    continue
                Gj = G[j]
                for l in range(j, D):
                    Gj[l] += pj * phi[l]
                for k in range(STATE_DIM):
                    c[k][j] += pj * tgt[k]
            for v in tgt:
                yy += v * v
        # 대칭 완성
        for j in range(D):
            for l in range(j):
                G[j][l] = G[l][j]
        inv = 1.0 / self.n
        self.G = [[v * inv for v in row] for row in G]
        self.G_diag = [self.G[j][j] for j in range(D)]   # (1/M) sum phi_j^2
        self.c = [[v * inv for v in row] for row in c]
        self.const = 0.5 * yy * inv
        self._phis = [s.phi for s in ds.samples]
        self._rng = random.Random(0xC0FFEE)

    # ------------------------------------------------------------------ #
    def loss_grad(self, w: Sequence[float]) -> Tuple[float, List[float]]:
        """(손실, flat gradient). 출력 좌표 k 마다 grad = G w_k - c_k."""
        G, c = self.G, self.c
        D = FEATURE_DIM
        loss = 0.0
        grad: List[float] = []
        for k in range(STATE_DIM):
            wk = w[k * D:(k + 1) * D]
            ck = c[k]
            row: List[float] = [0.0] * D
            wGw = 0.0
            for j in range(D):
                Gj = G[j]
                s = 0.0
                for l in range(D):
                    s += Gj[l] * wk[l]
                row[j] = s
                wGw += wk[j] * s
            grad.extend([row[j] - ck[j] for j in range(D)])
            loss += 0.5 * wGw
            for j in range(D):
                loss -= wk[j] * ck[j]
        return loss + self.const, grad

    def loss(self, w: Sequence[float]) -> float:
        return self.loss_grad(w)[0]

    def hessian_diag_exact(self) -> List[float]:
        """
        정확한 Gauss-Newton 헤시안의 **파라미터별** 대각선 (길이 PARAM_DIM).

        선형회귀에서 손실은 W 에 대해 2차이고 교차항은 phi 에만 의존하므로
            H[(k,j), (k,j)] = G[j][j] = (1/M) sum_b phi_bj^2
        즉 출력 좌표 k 가 바뀌어도 같은 값 -> G_diag 을 12번 반복한 1152 벡터.
        """
        out: List[float] = []
        for _ in range(STATE_DIM):
            out.extend(self.G_diag)
        return out

    def hessian_diag_gnb(self, sigma: float, batch_size: int = 128,
                         rng: Optional[random.Random] = None) -> List[float]:
        """
        [Algorithm 2] GNB 헤시안 대각선 (파라미터별, 길이 PARAM_DIM).

        분류의 Algorithm 2는 라벨을 모델 출력 분포에서 리샘플링한다.
        회귀에서 정확한 대응은 *타겟*이 아니라 **모델 예측(출력)을 리샘플링**:

            y_b = f(theta, x_b) + sigma * eps_b ,  eps_b ~ N(0, I_K)
            g_b = grad ell(f(theta,x_b), y_b) = (f - y_b) * phi_b
                = -sigma * eps_b (outer) phi_b        (길이 PARAM_DIM)

        그러면 E[g_b] = 0 이고, 샘플 배치 B 개에 대해 좌표 (k,j) 마다
            E[B * mean(g)_kj^2] = sigma^2 * (1/M) sum_b phi_bj^2 = sigma^2 * G[j][j]
        즉 **Gauss-Newton 헤시안의 대각선** (출력좌표 k 에 공통, 공통 인수 sigma^2
        배는 gamma 가 흡수한다).

        rng=None 이면 이 기대값의 닫힌 형태(빠름),
        rng 를 주면 배치 B 개의 몬테카를로 버전(추정기의 무작위성 재현).
        """
        s2 = sigma * sigma
        if rng is None:
            out: List[float] = []
            for _ in range(STATE_DIM):
                out.extend([v * s2 for v in self.G_diag])
            return out

        B = min(batch_size, self.n)
        if B <= 0:
            return self.hessian_diag_exact()
        idxs = rng.sample(range(self.n), B)
        invB = 1.0 / B
        D = FEATURE_DIM
        acc = [[0.0] * D for _ in range(STATE_DIM)]
        for k in range(STATE_DIM):
            row = acc[k]
            for i in idxs:
                phi = self._phis[i]
                rk = -sigma * rng.gauss(0.0, 1.0)   # = f(theta,x_b) - y_b
                for j in range(D):
                    row[j] += rk * phi[j]           # (1/B) scaling 은 마지막에
        out = []
        for k in range(STATE_DIM):
            row = acc[k]
            out.extend([B * (v * invB) * (v * invB) for v in row])  # B * mean^2
        return out

    def hessian_diag_feature(self, sigma: float = 1.0) -> List[float]:
        """진단용: 출력좌표를 합치기 전의 96차원 헤시안 대각선."""
        return [sigma * sigma * v for v in self.G_diag]


    def solve_normal_eq_reference(self, ridge: float = 0.0
                                  ) -> Tuple[List[float], float]:
        """
        (선택) 정규방정식의 해를 구한다 — 옵티마이저 없이 도달 가능한
        최저 손실(천장)을 확인하는 참고값.
        Gauss-Jordan 소거로 G w = c_k 를 푼다 (96x96, 1회 비용).
        """
        D = FEATURE_DIM
        A = [row[:] for row in self.G]
        for j in range(D):
            A[j][j] += ridge
        # 12개 RHS 를 한 번에
        rhs = [self.c[k][:] for k in range(STATE_DIM)]
        for col in range(D):
            piv = max(range(col, D), key=lambda r: abs(A[r][col]))
            A[col], A[piv] = A[piv], A[col]
            for k in range(STATE_DIM):
                rhs[k][col], rhs[k][piv] = rhs[k][piv], rhs[k][col]
            pv = A[col][col]
            if abs(pv) < 1e-300:
                continue
            inv = 1.0 / pv
            for j in range(D):
                if j != col:
                    f = A[j][col] * inv
                    if f == 0.0:
                        continue
                    Aj = A[j]
                    Acol = A[col]
                    for l in range(D):
                        Aj[l] -= f * Acol[l]
                    for k in range(STATE_DIM):
                        rhs[k][j] -= f * rhs[k][col]
        w: List[float] = []
        for k in range(STATE_DIM):
            for j in range(D):
                w.append(rhs[k][j] / A[j][j] if abs(A[j][j]) > 1e-300 else 0.0)
        return w, self.loss(w)


def per_sample_grad(w: Sequence[float], smp: Sample,
                    rng: Optional[random.Random] = None,
                    resample_scale: float = 0.0,
                    W: Optional[Sequence[Sequence[float]]] = None,
                    ) -> List[float]:
    """
    [Algorithm 2, line 5] per-sample gradient  ĝ_b = nabla ℓ(f(θ, x_b), ŷ_b).

    분류에서 Algorithm 2 는 라벨을 모델 출력 분포에서 다시 뽑는다(ŷ ~ softmax).
    회귀에서의 정확한 대응은 *타겟*이 아니라 **모델 예측(출력)을 리샘플링**:

        ŷ_b = f(θ, x_b) + sigma * eps ,   eps ~ N(0, I_K)
        ĝ_b = ∇ ℓ(f(θ, x_b), ŷ_b) = (f(θ, x_b) − ŷ_b) ⊗ phi_b = −sigma·eps ⊗ phi_b

    이렇게 하면 E[ĝ_b] = 0 이고
        E[B · ĝ ⊙ ĝ]_j = sigma^2 · E[phi_j^2]
    즉 **Gauss-Newton 헤시안의 대각선** (공통 인수 sigma^2 배 — γ가 흡수).
    (타겟에 노이즈를 넣으면 E[ĝ] = 잔차 != 0 이 되어 헤시안이 아니라 편향이 된다.)
    """
    if W is None:
        W = params_to_matrix(w)
    phi = smp.phi
    r = predict_from(W, phi)
    tgt = smp.target
    if rng is None or resample_scale <= 0.0:
        # 일반(비추정용) per-sample gradient: 잔차 기반
        for k in range(STATE_DIM):
            r[k] -= tgt[k]
    else:
        # GNB: 출력(예측)을 리샘플링 → 잔차는 순수 노이즈가 된다
        for k in range(STATE_DIM):
            r[k] = -resample_scale * rng.gauss(0.0, 1.0)
    g: List[float] = []
    for k in range(STATE_DIM):
        rk = r[k]
        for j in range(FEATURE_DIM):
            g.append(rk * phi[j])
    return g


def make_gnb_estimator(ds: Dataset, batch_size: int, seed: int,
                       noise_source: Callable[[], float]) -> Callable:
    """
    Sophia 에 주입할 diagonal Hessian 추정기 (Algorithm 2 = GNB).
      * gradient용 배치와 별개로 B개 샘플을 뽑고,
      * 모델 출력을 리샘플링한 per-sample gradient를 모아
        B · ĝ ⊙ ĝ  (sophia.gnb_hessian_diag_from_sample_grads)을 반환.
      * noise_source(): 현재 잔차 RMS(EMA) → sigma. 잔차가 줄면 헤시안 스케일도
        함께 줄어, clip 비율이 학습 전 과정에 걸쳐 의미 있게 유지된다.
    """
    rng = random.Random(seed)
    idxs = list(range(len(ds.samples)))

    def estimator(theta: List[float]) -> List[float]:
        B = min(batch_size, len(idxs))
        batch = rng.sample(idxs, B)
        scale = noise_source()
        W = params_to_matrix(theta)          # 배치 1회 펼치기
        sample_grads = [
            per_sample_grad(theta, ds.samples[i], rng, scale, W=W)
            for i in batch
        ]
        return gnb_hessian_diag_from_sample_grads(sample_grads)

    return estimator


# ============================================================================ #
# 4. 학습 루프 — Adam / Sophia-G 를 같은 배치·같은 예산으로 돌린다
# ============================================================================ #
class History:
    """한 옵티마이저의 학습 기록."""

    def __init__(self, name: str, lr: float) -> None:
        self.name = name
        self.lr = lr
        self.iters: List[int] = []
        self.train: List[float] = []
        self.test: List[float] = []
        self.wall: List[float] = []
        self.grad_evals = 0
        self.total_time = 0.0
        self.unclipped: List[float] = []
        self.params: List[float] = []

    def record(self, it: int, train: float, test: float, wall: float) -> None:
        self.iters.append(it)
        self.train.append(train)
        self.test.append(test)
        self.wall.append(wall)


def make_batches(n_samples: int, batch_size: int, iters: int,
                 seed: int) -> List[List[int]]:
    """두 옵티마이저가 *동일한* mini-batch 순서를 보도록 미리 생성한다."""
    rng = random.Random(seed)
    return [rng.sample(range(n_samples), min(batch_size, n_samples))
            for _ in range(iters)]


def run_optimizer(kind: str, lr: float, iters: int, train_ds: Dataset,
                  test_ds: Dataset, batches: Optional[Sequence[Sequence[int]]] = None,
                  eval_every: int = 10, gamma: float = 0.05,
                  gnb_batch: int = 256, seed: int = 0,
                  full_batch: bool = True,
                  hessian_mode: str = "gnb") -> History:
    """
    kind = "adam" | "sophia". GramModel 로 손실/그래디언트를 정확히 계산한다.

    full_batch=True (기본): 매 iteration 전체 train 데이터의 정확한 gradient.
      -> mini-batch 노이즈가 없어 두 옵티마이저의 차이가 순수하게
         알고리즘(적응법 vs 곡률 클리핑)에서만 난다. 공정 비교에 유리.
    full_batch=False: batches 로 mini-batch gradient (논문 설정 재현).

    헤시안은 10 iteration 마다 추정(GNB). 비용은 gradient 대비 작다.
    """
    hist = History(kind, lr)
    w0 = [0.0] * PARAM_DIM
    cosine = adam_cosine_lr if kind == "adam" else sophia_cosine_lr
    schedule = cosine(lr, iters, warmup_steps=max(5, iters // 50))

    tr_gm = GramModel(train_ds)
    te_gm = GramModel(test_ds)

    if kind == "adam":
        opt = Adam(w0, lr=schedule, betas=(0.9, 0.999), eps=1e-8)
    elif kind == "sophia":
        # sigma: 현재 잔차 RMS의 EMA. W=0 초기에는 예측 0 -> 잔차 = target RMS.
        init_sigma = train_ds.target_scale()
        resid_state = {"ema": None}
        h_rng = random.Random(seed + 991)

        def noise_source() -> float:
            return resid_state["ema"] if resid_state["ema"] else init_sigma

        def hess_estimator(theta: List[float]) -> List[float]:
            if hessian_mode == "gnb":
                sigma = noise_source()
                return tr_gm.hessian_diag_gnb(sigma, batch_size=gnb_batch,
                                              rng=h_rng)
            if hessian_mode == "exact":
                return tr_gm.hessian_diag_exact()
            raise ValueError(hessian_mode)

        opt = Sophia(w0, lr=schedule, gamma=gamma, betas=(0.96, 0.99),
                     hessian_interval=10, eps=1e-12, estimator=hess_estimator)
    else:
        raise ValueError(f"unknown optimizer: {kind}")

    t_start = time.perf_counter()
    for it in range(iters):
        if full_batch or not batches:
            _, g = tr_gm.loss_grad(opt.params)
        else:
            batch = batches[it % len(batches)]
            samples = [train_ds.samples[i] for i in batch]
            _, g = loss_and_grad(opt.params, samples)
        opt.step(g)
        hist.grad_evals += 1

        if (it + 1) % eval_every == 0 or it == iters - 1:
            tr_l = tr_gm.loss(opt.params)
            te_l = te_gm.loss(opt.params)
            hist.record(it + 1, tr_l, te_l, time.perf_counter() - t_start)
            if kind == "sophia":
                hist.unclipped.append(opt.unclipped_fraction)
                # 잔차 RMS 를 EMA 로 갱신 -> 다음 헤시안 추정의 sigma
                r_rms = math.sqrt(max(0.0, 2.0 * tr_l)) / math.sqrt(STATE_DIM)
                if resid_state["ema"] is None:
                    resid_state["ema"] = r_rms
                else:
                    resid_state["ema"] = 0.9 * resid_state["ema"] + 0.1 * r_rms
    hist.total_time = time.perf_counter() - t_start
    hist.params = list(opt.params)
    return hist


# ============================================================================ #
# 5. 비교 분석 / 리포팅
# ============================================================================ #
def steps_to_reach(hist: History, threshold: float) -> Optional[int]:
    """train 손실이 threshold 아래로 처음 내려가는 iteration."""
    for it, v in zip(hist.iters, hist.train):
        if v < threshold:
            return it
    return None


def sweep_lr(kind: str, lrs: Sequence[float], iters: int, train_ds: Dataset,
             test_ds: Dataset, batch_size: int, seed: int, gamma: float,
             gnb_batch: int) -> Dict[float, float]:
    """짧게 돌려서 lr 별 최종 train 손실을 비교한다. (공정한 최적 lr 선택용)"""
    out: Dict[float, float] = {}
    for lr in lrs:
        h = run_optimizer(kind, lr, iters, train_ds, test_ds, None,
                          eval_every=max(5, iters), gamma=gamma,
                          gnb_batch=gnb_batch, seed=seed)
        out[lr] = h.train[-1] if h.train else float("inf")
    return out


def sweep_gamma(gammas: Sequence[float], lr: float, iters: int,
                train_ds: Dataset, test_ds: Dataset, batch_size: int,
                seed: int, gnb_batch: int) -> Dict[float, Tuple[float, float]]:
    """
    Sophia-G 전용: gamma 별 (최종 train 손실, 평균 unclipped 비율).
    논문 §3.1 가이드대로 unclipped 10~50% 가 되도록 gamma 를 고른다.
    """
    out: Dict[float, Tuple[float, float]] = {}
    for gm in gammas:
        h = run_optimizer("sophia", lr, iters, train_ds, test_ds, None,
                          eval_every=max(5, iters // 5), gamma=gm,
                          gnb_batch=gnb_batch, seed=seed)
        mean_u = (sum(h.unclipped) / len(h.unclipped)) if h.unclipped else 0.0
        out[gm] = (h.train[-1] if h.train else float("inf"), mean_u)
    return out


def ascii_plot(hist_a: History, hist_b: History, width: int = 72,
               height: int = 14, title: str = "") -> str:
    """두 학습 곡선을 ASCII 로 겹쳐 그린다 (로그 스케일)."""
    if not hist_a.train or not hist_b.train:
        return "(no data)"
    all_v = hist_a.train + hist_b.train + hist_a.test + hist_b.test
    vmax = max(all_v)
    vmin = min(min(all_v), vmax * 1e-6)
    if vmax <= 0:
        vmax = 1.0
    logmax = math.log10(vmax)
    logmin = math.log10(vmin)
    span = max(1e-9, logmax - logmin)

    def scale(v: float) -> int:
        t = (math.log10(max(v, vmin)) - logmin) / span  # 0(상단)..1(하단)
        return min(height - 1, int(round((1.0 - t) * (height - 1))))

    grid = [[" "] * width for _ in range(height)]
    # 두 곡선을 함께 찍어 겹치는 지점은 "*" (Adam 먼저, Sophia 나중)
    for h, mark in ((hist_a, "A"), (hist_b, "S")):
        pts = h.train
        n = len(pts)
        for i, v in enumerate(pts):
            x = int(round(i * (width - 1) / max(1, n - 1)))
            y = scale(v)
            if grid[y][x] == " ":
                grid[y][x] = mark
            elif grid[y][x] != mark:
                grid[y][x] = "*"
    lines = [title]
    for row_i in range(height):
        v_at = 10 ** (logmin + (1.0 - row_i / (height - 1)) * span)
        label = f"{v_at:9.2e}"
        lines.append(f"{label} |" + "".join(grid[row_i]) + "|")
    lines.append(" " * 10 + "+" + "-" * width + "+")
    lines.append(" " * 11 + "0" + " " * (width // 2 - 1) + "iter"
                 + " " * max(0, width - width // 2 - 4) + "|")
    lines.append("  A = Adam     S = Sophia-G     (y: train loss, log scale)")
    return "\n".join(lines)


def format_report(h_a: History, h_b: History, scale: float,
                  thresholds: Sequence[float], floor: float) -> str:
    """두 옵티마이저의 핵심 지표를 표로 정리한다."""
    rows: List[str] = []
    header = (f"{'metric':<28}{'Adam':>16}{'Sophia-G':>16}{'ratio(S/A)':>14}")
    rows.append(header)
    rows.append("-" * len(header))

    def add(label: str, va: float, vb: float, fmt: str = "{:.4e}") -> None:
        ratio = vb / va if va not in (0.0,) and abs(va) > 1e-300 else float("nan")
        rows.append(f"{label:<28}{fmt.format(va):>16}{fmt.format(vb):>16}"
                    f"{ratio:>14.3f}")

    add("final train loss", h_a.train[-1], h_b.train[-1])
    add("final test  loss", h_a.test[-1], h_b.test[-1])
    add("train RMSE (rel)", math.sqrt(2 * h_a.train[-1]) / scale,
        math.sqrt(2 * h_b.train[-1]) / scale)
    add("wall-clock (s)", h_a.total_time, h_b.total_time, "{:.2f}")
    add("gradient evals", float(h_a.grad_evals), float(h_b.grad_evals), "{:.0f}")

    # 천장 대비 진행률: 얼마나 빨리 '도달 가능한 최저점'에 접근했는가
    fa, fb = h_a.train[-1] - floor, h_b.train[-1] - floor
    add("gap to floor (train)", fa, fb)

    for th in thresholds:
        sa = steps_to_reach(h_a, th)
        sb = steps_to_reach(h_b, th)
        rows.append(f"{'steps to loss<=' + f'{th:.3e}':<28}"
                    f"{str(sa):>16}{str(sb):>16}")

    # 직관적 요약
    lines = "\n".join(rows)
    return lines


def optimize_summary(h_a: History, h_b: History,
                     floor: Optional[float] = None) -> str:
    """
    누가 더 빠른지 한 줄 요약.
    초기 손실과 천장(floor) 사이의 '갭'을 5등분해서
    gap 90% / 50% / 10% 지점에 먼저 도달한 쪽을 이긴 쪽으로 판정한다.
    """
    l0 = h_a.train[0]
    if floor is None:
        floor = min(h_a.train[-1], h_b.train[-1])
    span = max(1e-30, l0 - floor)

    def frac_done(h: History, f: float) -> Optional[int]:
        """손실이 l0 - f*span 아래로 내려간 첫 iteration."""
        target = l0 - f * span
        for it, v in zip(h.iters, h.train):
            if v <= target:
                return it
        return None

    parts: List[str] = []
    wins_s = 0
    wins_a = 0
    for frac, label in ((0.9, "90%"), (0.5, "50%"), (0.1, "10%")):
        ia, ib = frac_done(h_a, frac), frac_done(h_b, frac)
        if ia is not None and ib is not None:
            if ib < ia:
                wins_s += 1
                note = f"Sophia-G {ia / max(1, ib):.2f}x faster"
            elif ia < ib:
                wins_a += 1
                note = f"Adam {ib / max(1, ia):.2f}x faster"
            else:
                note = "tie"
            parts.append(f"{label} gap closed: Adam {ia} it, Sophia-G {ib} it"
                         f" ({note})")
        elif ib is not None:
            wins_s += 1
            parts.append(f"{label} gap closed: Adam never, "
                         f"Sophia-G {ib} it (Sophia-G wins)")
        elif ia is not None:
            wins_a += 1
            parts.append(f"{label} gap closed: Adam {ia} it, "
                         f"Sophia-G never (Adam wins)")

    if not parts:
        return "no comparison data"
    if wins_s > wins_a:
        head = "SOPHIA-G WINS"
    elif wins_a > wins_s:
        head = "ADAM WINS"
    else:
        head = "TIE"
    return f"{head}  |  " + "  ;  ".join(parts)


# ============================================================================ #
# 6. CSV 저장
# ============================================================================ #
def save_histories(hists: Sequence[History], path: str) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["optimizer", "lr", "iter", "train_loss", "test_loss",
                    "wall_s", "unclipped_frac"])
        for h in hists:
            for i, it in enumerate(h.iters):
                u = h.unclipped[i] if (h.name == "sophia"
                                       and i < len(h.unclipped)) else ""
                w.writerow([h.name, h.lr, it, f"{h.train[i]:.9g}",
                            f"{h.test[i]:.9g}", f"{h.wall[i]:.6g}", u])


def save_summary(h_a: History, h_b: History, scale: float,
                 path: str, floor: Optional[float] = None,
                 thresholds: Sequence[float] = ()) -> None:
    rows = [
        ["metric", "adam", "sophia_g"],
        ["lr", h_a.lr, h_b.lr],
        ["final_train_loss", h_a.train[-1], h_b.train[-1]],
        ["final_test_loss", h_a.test[-1], h_b.test[-1]],
        ["train_rmse_rel", math.sqrt(2 * h_a.train[-1]) / scale,
         math.sqrt(2 * h_b.train[-1]) / scale],
        ["iters", h_a.iters[-1], h_b.iters[-1]],
        ["wall_clock_s", round(h_a.total_time, 4), round(h_b.total_time, 4)],
        ["grad_evals", h_a.grad_evals, h_b.grad_evals],
        ["unclipped_frac_final", "",
         h_b.unclipped[-1] if h_b.unclipped else ""],
    ]
    if floor is not None:
        rows.append(["ls_floor_train_loss", floor, floor])
        rows.append(["gap_to_floor", h_a.train[-1] - floor, h_b.train[-1] - floor])
    for i, th in enumerate(thresholds):
        rows.append([f"steps_to_loss_le_{th:.4e}",
                     steps_to_reach(h_a, th), steps_to_reach(h_b, th)])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerows(rows)


def run_multi_seed(seeds: Sequence[int], iters: int, lr_a: float,
                    lr_b: float, gamma: float, n_times: int, horizon: float,
                    outdir: str, verbose: bool = True) -> Dict[str, List[float]]:
    """
    여러 시드(서로 다른 궤도 분할)로 같은 비교를 반복하고 요약 통계를 낸다.
    단일 실행의 우연한 차이를 걸러내기 위해 반드시 함께 써야 한다.
    """
    agg: Dict[str, List[float]] = {
        "adam_train": [], "sophia_train": [], "adam_test": [], "sophia_test": [],
        "adam_wall": [], "sophia_wall": [],
        "adam_gap": [], "sophia_gap": [],
    }
    for sd in seeds:
        tr, te = build_datasets(n_times=n_times, horizon=horizon, seed=sd)
        gm = GramModel(tr)
        _, floor = gm.solve_normal_eq_reference(ridge=1e-6)
        ha = run_optimizer("adam", lr_a, iters, tr, te, None,
                           eval_every=iters, seed=sd)
        hb = run_optimizer("sophia", lr_b, iters, tr, te, None,
                           eval_every=iters, gamma=gamma, seed=sd)
        agg["adam_train"].append(ha.train[-1])
        agg["sophia_train"].append(hb.train[-1])
        agg["adam_test"].append(ha.test[-1])
        agg["sophia_test"].append(hb.test[-1])
        agg["adam_wall"].append(ha.total_time)
        agg["sophia_wall"].append(hb.total_time)
        agg["adam_gap"].append(ha.train[-1] - floor)
        agg["sophia_gap"].append(hb.train[-1] - floor)
        if verbose:
            print(f"      seed={sd}: train {ha.train[-1]:.4f} vs "
                  f"{hb.train[-1]:.4f} | test {ha.test[-1]:.4f} vs "
                  f"{hb.test[-1]:.4f}")

    def mean_std(xs: Sequence[float]) -> Tuple[float, float]:
        n = len(xs)
        if n == 0:
            return float("nan"), float("nan")
        m = sum(xs) / n
        v = sum((x - m) ** 2 for x in xs) / max(1, n - 1)
        return m, math.sqrt(v)

    print()
    print("      ===== multi-seed summary (mean +/- std) =====")
    for key in ("adam_train", "sophia_train", "adam_test", "sophia_test",
                "adam_gap", "sophia_gap"):
        m, sd_ = mean_std(agg[key])
        print(f"      {key:<14} {m:.5f} +/- {sd_:.5f}")
    # paired 비교: 같은 seed 에서 누가 이겼는지
    dt = [a - b for a, b in zip(agg["adam_train"], agg["sophia_train"])]
    ms, sd_ = mean_std(dt)
    print(f"      paired(train adam-sophia): {ms:+.6f} +/- {sd_:.6f}"
          f"  ({sum(1 for d in dt if d < 0)}/{len(dt)} seeds where Adam lower)")
    dte = [a - b for a, b in zip(agg["adam_test"], agg["sophia_test"])]
    ms2, sd2 = mean_std(dte)
    print(f"      paired(test  adam-sophia): {ms2:+.6f} +/- {sd2:.6f}"
          f"  ({sum(1 for d in dte if d < 0)}/{len(dte)} seeds where Adam lower)")

    path = f"{outdir}/orbit_multiseed.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["seed"] + list(agg.keys()))
        for i, sd in enumerate(seeds):
            w.writerow([sd] + [f"{agg[k][i]:.9g}" for k in agg])
    print(f"      saved: {path}")
    return agg


# ============================================================================ #
# 7. main
# ============================================================================ #
def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(
        description="Three-body orbit regression: Adam vs Sophia (equal budget)")
    p.add_argument("--iters", type=int, default=600)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--n-times", type=int, default=12,
                   help="궤도당 표본 시점 수")
    p.add_argument("--horizon", type=float, default=1.5,
                   help="예측할 총 시간(초)")
    p.add_argument("--gamma", type=float, default=0.05,
                   help="Sophia clipping 스케일 (논문 Sophia-G 기본 0.05)")
    p.add_argument("--gamma-sweep", action="store_true",
                   help="gamma 스윕으로 unclipped 10~50%% 가 되는 gamma 를 고른다")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr-sweep", action="store_true",
                   help="lr 스윕으로 각 방법의 최적 lr 을 먼저 찾는다")
    p.add_argument("--sweep-iters", type=int, default=150)
    p.add_argument("--adam-lr", type=float, default=3e-4)
    p.add_argument("--sophia-lr", type=float, default=3e-4)
    p.add_argument("--outdir", default=".")
    p.add_argument("--seeds", type=int, default=1,
                   help="1이면 단일 실행, N>1 이면 N개 시드 반복(통계 검증)")
    args = p.parse_args(argv)

    print("=" * 78)
    print(" Three-Body Orbit Prediction: Adam vs Sophia-G")
    print(" data: three_body.py | optimizers: adam.py, sophia.py")
    print("=" * 78)

    if args.seeds > 1:
        print(f"[multi-seed] {args.seeds} seeds x {args.iters} iters, "
              f"lr={args.adam_lr:g}/{args.sophia_lr:g}, gamma={args.gamma:g}")
        run_multi_seed(list(range(args.seeds)), args.iters, args.adam_lr,
                       args.sophia_lr, args.gamma, args.n_times,
                       args.horizon, args.outdir)
        return

    print("[1/4] 시뮬레이션 데이터 생성 ...")
    train_ds, test_ds = build_datasets(
        n_times=args.n_times, horizon=args.horizon, seed=args.seed)
    scale = train_ds.target_scale()
    print(f"      train traj = {train_ds.meta['n_train_traj']}, "
          f"test traj = {test_ds.meta['n_test_traj']}")
    print(f"      train samples = {len(train_ds)}, test samples = {len(test_ds)}")
    print(f"      target RMS (d_state) = {scale:.4f}")
    print(f"      model = linear regression on {FEATURE_DIM} features, "
          f"{PARAM_DIM} params")

    n = len(train_ds.samples)
    tr_gm_check = GramModel(train_ds)
    # 정규방정식의 해로 '도달 가능한 최저 손실' 을 얻는다.
    # 주의: 3체 상태는 고차원 특징 공간의 저차원 다양체 위에 있어 G 가 거의
    # 특이행렬에 가깝다(수치적 rank-deficiency). 그래서 ridge=1e-6 같은 아주 작은
    # 정규화를 줘서 수치적으로 안정한 해를 구하고, 이를 사실상의 천장으로 쓴다.
    FLOOR_RIDGE = 1e-6
    floor_w, floor_loss = tr_gm_check.solve_normal_eq_reference(
        ridge=FLOOR_RIDGE)
    print(f"      least-squares floor (ridge={FLOOR_RIDGE:g}, for numerics)"
          f" = {floor_loss:.6e}")
    print(f"      initial train loss = "
          f"{GramModel(train_ds).loss([0.0] * PARAM_DIM):.6e}"
          f"   ->  두 옵티마이저 모두 floor 아래로는 내려갈 수 없다.")

    if args.lr_sweep:
        print("[2/4] lr sweep (공정 비교를 위한 최적 lr 탐색) ...")
        cand = [3e-3, 1e-2, 3e-2, 1e-1, 3e-1]
        res_a = sweep_lr("adam", cand, args.sweep_iters, train_ds, test_ds,
                         args.batch, args.seed, args.gamma, 256)
        res_b = sweep_lr("sophia", cand, args.sweep_iters, train_ds, test_ds,
                         args.batch, args.seed, args.gamma, 256)
        for kind, res in (("adam", res_a), ("sophia", res_b)):
            best = min(res, key=lambda k: res[k])
            print(f"      {kind:<7} " + "  ".join(
                f"lr={k:.0e}:{v:.3e}" for k, v in sorted(res.items()))
                + f"   -> best lr={best:.0e}")
        lr_a = min(res_a, key=lambda k: res_a[k]) if res_a else args.adam_lr
        lr_b = min(res_b, key=lambda k: res_b[k]) if res_b else args.sophia_lr
    else:
        print("[2/4] lr sweep 생략 (--lr-sweep 옵션으로 활성화)")
        lr_a, lr_b = args.adam_lr, args.sophia_lr

    # gamma 튜닝 (논문 §3.1: clip되지 않은 좌표 비율 10~50%)
    if args.gamma_sweep:
        print("      gamma sweep (clip되지 않은 좌표 비율 10~50% 목표) ...")
        gcand = [1e-2, 5e-2, 2e-1, 1.0, 5.0, 2e1]
        gres = sweep_gamma(gcand, lr_b, args.sweep_iters, train_ds, test_ds,
                           args.batch, args.seed, 256)
        for gm, (lv, u) in sorted(gres.items()):
            print(f"      gamma={gm:<8g} final={lv:.3e}  unclipped={u * 100:5.1f}%")
        # unclipped 30% 에 가장 가까운 gamma 선택 (논문 가이드 10~50% 중간)
        best_g = min(gres, key=lambda g: abs(gres[g][1] - 0.30))
        print(f"      -> 선택 gamma={best_g:g} (unclipped {gres[best_g][1] * 100:.1f}%)")
        args.gamma = best_g
    else:
        print(f"      gamma 고정: {args.gamma:g}")

    print(f"[3/4] 동일 예산 학습: iters={args.iters} (full-batch gradient), "
          f"lr_adam={lr_a:.0e}, lr_sophia={lr_b:.0e}, gamma={args.gamma}")
    h_a = run_optimizer("adam", lr_a, args.iters, train_ds, test_ds,
                        None, eval_every=10, seed=args.seed)
    h_b = run_optimizer("sophia", lr_b, args.iters, train_ds, test_ds,
                        None, eval_every=10, gamma=args.gamma,
                        gnb_batch=256, seed=args.seed)
    print("      done.")

    print("[4/4] 결과 비교")
    print()
    print("  " + ascii_plot(h_a, h_b, title="  train loss (log scale)").replace(
        "\n", "\n  "))
    print()
    # 임계값: 천장에서 위로 25%, 10% 지점 (둘 다 도달 가능한 현실적 기준)
    ths = [floor_loss + 0.25 * (h_a.train[0] - floor_loss),
           floor_loss + 0.10 * (h_a.train[0] - floor_loss)]
    print(format_report(h_a, h_b, scale, thresholds=ths, floor=floor_loss))
    if h_b.unclipped:
        print(f"  Sophia-G final unclipped fraction: "
              f"{h_b.unclipped[-1] * 100:.1f}%   (paper guide: 10~50%)")
    print()
    print("  CONCLUSION: " + optimize_summary(h_a, h_b, floor=floor_loss))

    hp = f"{args.outdir}/orbit_history.csv"
    sp = f"{args.outdir}/orbit_summary.csv"
    save_histories([h_a, h_b], hp)
    save_summary(h_a, h_b, scale, sp, floor=floor_loss, thresholds=ths)
    print(f"\n  saved: {hp}\n  saved: {sp}")


if __name__ == "__main__":
    main()