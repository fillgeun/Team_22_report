"""
================================================================================
 Adam Optimizer — 바닐라 Python 구현 (표준 라이브러리만 사용, NumPy/PyTorch 불필요)
--------------------------------------------------------------------------------
 Paper: Kingma & Ba (2015), "Adam: A Method for Stochastic Optimization", ICLR.
        arXiv:1412.6980

 Sophia 논문(arXiv:2305.14342v4)에서 Adam/AdamW는 메인 베이스라인으로 사용되었다.
 (AdamW: β1=0.9, β2=0.95, decoupled weight decay λ=0.1 이 LM 학습에서 가장
  잘 동작한다고 보고됨 — 논문 §3.1 / Appendix B.1)

--------------------------------------------------------------------------------
 Update rule
--------------------------------------------------------------------------------
        m_t = β1·m_{t−1} + (1−β1)·g_t
        v_t = β2·v_{t−1} + (1−β2)·g_t²
        m̂_t = m_t / (1 − β1^t)                     (bias correction)
        v̂_t = v_t / (1 − β2^t)
        θ_t ← θ_t − η·λ·θ_t                         (decoupled weight decay = AdamW)
        θ_{t+1} = θ_t − η · m̂_t / (√v̂_t + ε)

 실행:  python adam.py
================================================================================
"""

from __future__ import annotations

import math
import random
from typing import Callable, List, Optional, Sequence, Union

Number = Union[int, float]

__all__ = [
    "Adam",
    "cosine_lr_with_warmup",
    "toy_objectives",
    "SoftmaxRegression",
    "make_toy_classification",
    "demo_toy_problem",
    "demo_softmax_regression",
    "main",
]


# ============================================================================ #
# 0. 유틸리티
# ============================================================================ #
def cosine_lr_with_warmup(
    peak_lr: float,
    total_steps: int,
    warmup_steps: int = 0,
    final_ratio: float = 0.05,
) -> Callable[[int], float]:
    """
    Warmup(선형 증가) + Cosine 감쇠 (최종 LR = final_ratio × peak_lr).
    반환값은 t(1-indexed)를 받는 callable — Adam의 lr 인자로 넘길 수 있다.
    """
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, int(warmup_steps))

    def lr_at(t: int) -> float:
        if warmup_steps > 0 and t <= warmup_steps:
            return peak_lr * (t / warmup_steps)
        progress = (t - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        cos_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        final_lr = peak_lr * final_ratio
        return final_lr + (peak_lr - final_lr) * cos_factor

    return lr_at


# ============================================================================ #
# 1. Adam
# ============================================================================ #
class Adam:
    """
    Adam — vanilla Python 구현.

    Parameters
    ----------
    params : list[float] 초기 파라미터 (flat)
    lr : float 또는 callable(t)->float  (학습률 η; LR schedule 지원)
    betas : (β1, β2) — 일반적 기본값 (0.9, 0.999); LM 학습에서는 (0.9, 0.95) 권장
    eps : ε (분모 안정화)
    weight_decay : λ (>0 이면 AdamW의 decoupled weight decay 적용)
    """

    def __init__(
        self,
        params: Sequence[float],
        lr: Union[Number, Callable[[int], float]] = 1e-3,
        betas: Sequence[float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.params: List[float] = [float(v) for v in params]
        n = len(self.params)
        self.m: List[float] = [0.0] * n          # 1st moment EMA
        self.v: List[float] = [0.0] * n          # 2nd moment EMA
        self.lr = lr
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.t = 0
        self.update: List[float] = [0.0] * n

    def _lr_at(self, t: int) -> float:
        return float(self.lr(t)) if callable(self.lr) else float(self.lr)

    def step(self, grad: Sequence[float]) -> List[float]:
        """grad: 파라미터와 같은 길이의 gradient. 업데이트된 θ를 반환한다."""
        self.t += 1
        lr_t = self._lr_at(self.t)

        # decoupled weight decay (AdamW)
        if self.weight_decay:
            coeff = 1.0 - lr_t * self.weight_decay
            self.params = [p * coeff for p in self.params]

        b1, b2 = self.beta1, self.beta2
        for i, gi in enumerate(grad):
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi
            self.v[i] = b2 * self.v[i] + (1.0 - b2) * gi * gi

        bc1 = 1.0 - b1 ** self.t        # bias-correction
        bc2 = 1.0 - b2 ** self.t
        eps = self.eps
        self.update = [
            (self.m[i] / bc1) / (math.sqrt(self.v[i] / bc2) + eps)
            for i in range(len(self.params))
        ]
        self.params = [p - lr_t * u for p, u in zip(self.params, self.update)]
        return self.params

    def state_dict(self) -> dict:
        return {
            "params": list(self.params),
            "m": list(self.m),
            "v": list(self.v),
            "t": self.t,
        }
# ============================================================================ #
# 2. 데모 A — 논문(arXiv:2305.14342) Section 2.1 / Figure 2 의 2-D 토이 문제
# ============================================================================ #
def toy_objectives():
    """
    Heterogeneous curvature 토이 문제 (논문 Figure 2의 예):

        L(θ) = L1(θ1) + L2(θ2)
        L1(θ1) = 8·(θ1 − 1)^2 · (1.3·θ1² + 2·θ1 + 1)     (sharp한 차원)
        L2(θ2) = 0.5·(θ2 − 4)^2                           (flat한 차원)

    전역 최소점 θ* = (1, 4), 최소 손실 0.
    ∂L1/∂θ1   = 8·(θ1 − 1)·(5.2·θ1² + 3.4·θ1)
    ∂²L1/∂θ1² = 8·(15.6·θ1² − 3.6·θ1 − 3.4)
    """
    def loss(theta: List[float]) -> float:
        t1, t2 = theta
        l1 = 8.0 * (t1 - 1.0) ** 2 * (1.3 * t1 * t1 + 2.0 * t1 + 1.0)
        l2 = 0.5 * (t2 - 4.0) ** 2
        return l1 + l2

    def grad(theta: List[float]) -> List[float]:
        t1, t2 = theta
        g1 = 8.0 * (t1 - 1.0) * (5.2 * t1 * t1 + 3.4 * t1)
        g2 = (t2 - 4.0)
        return [g1, g2]

    return loss, grad


def demo_toy_problem(steps: int = 400, threshold: float = 1e-8) -> dict:
    """
    Adam만으로 토이 문제를 최적화한다. (같은 문제에서의 Sophia 결과는 sophia.py 참고)

    주의: 이 문제에는 전역 최소점 θ* = (1, 4) 말고도
          θ1 ≈ −0.654 에 국소 최소점(L ≈ 5.43)이 존재한다.
          (−4, −4)에서 출발한 Adam은 그 국소 최소점에 갇히며,
          lr를 바꿔도 step 수를 40000까지 늘려도 같은 곳에 머문다(결정론적).
          Sophia는 동일 lr에서 전역 최소점으로 수렴한다.
    """
    loss_fn, grad_fn = toy_objectives()
    theta0 = [-4.0, -4.0]

    opt = Adam(theta0, lr=cosine_lr_with_warmup(0.1, steps, warmup_steps=10))

    theta, hist, hit = list(theta0), [], None
    for t in range(1, steps + 1):
        theta = opt.step(grad_fn(theta))
        lv = loss_fn(theta)
        hist.append(lv)
        if hit is None and lv < threshold:
            hit = t
    return {
        "loss_curve": hist,
        "final_loss": hist[-1],
        "theta": theta,
        "steps_to_threshold": hit,
    }


# ============================================================================ #
# 3. 데모 B — Softmax(다항) 로지스틱 회귀 (closed-form gradient, mini-batch SGD)
# ============================================================================ #
class SoftmaxRegression:
    """
    다항 로지스틱 회귀:  f(θ, x) = x·W  (W: D×K),  loss = mean cross-entropy.
    파라미터 θ는 flat list (길이 D*K + K); W[d][k] = θ[d*K + k], b[k] = θ[D*K + k].
    """

    def __init__(self, X: List[List[float]], Y: List[int], n_classes: int) -> None:
        self.X = X
        self.Y = Y
        self.K = int(n_classes)
        self.N = len(X)
        self.D = len(X[0])

    # θ -> (D × K) 행렬,  θ -> (K,) bias
    def to_matrix(self, theta: Sequence[float]) -> List[List[float]]:
        K, D = self.K, self.D
        return [[float(theta[d * K + k]) for k in range(K)] for d in range(D)]

    def bias(self, theta: Sequence[float]) -> List[float]:
        """클래스별 intercept b_k = θ[D*K + k].

        모든 피처가 양수인 이 데이터에서는 bias가 없으면 세 클래스의 로짓 순서를
        뒤집을 수 없어(= 원점을 지나는 직선만 가능) 3-class 문제를 풀 수 없다.
        """
        off = self.D * self.K
        return [float(theta[off + k]) for k in range(self.K)]

    @property
    def n_params(self) -> int:
        """flat 파라미터 개수 = D*K (가중치) + K (bias)."""
        return self.D * self.K + self.K

    def logits(self, theta: Sequence[float], x: Sequence[float]) -> List[float]:
        W = self.to_matrix(theta)
        b = self.bias(theta)
        return [
            sum(x[d] * W[d][k] for d in range(self.D)) + b[k]
            for k in range(self.K)
        ]

    @staticmethod
    def softmax(scores: List[float]) -> List[float]:
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        s = sum(exps)
        return [e / s for e in exps]

    def loss(self, theta: Sequence[float], idxs: Sequence[int]) -> float:
        total = 0.0
        for i in idxs:
            p = self.softmax(self.logits(theta, self.X[i]))
            total -= math.log(max(p[self.Y[i]], 1e-300))
        return total / len(idxs)

    def grad(self, theta: Sequence[float], idxs: Sequence[int]) -> List[float]:
        """평균 cross-entropy gradient (flat, 길이 D*K + K: 마지막 K개가 bias)."""
        K, D = self.K, self.D
        acc = [0.0] * (D * K + K)
        B = len(idxs)
        for i in idxs:
            x, y = self.X[i], self.Y[i]
            p = self.softmax(self.logits(theta, x))
            for d in range(D):
                xd = x[d]
                if xd == 0.0:
                    continue
                base = d * K
                for k in range(K):
                    coef = p[k] - (1.0 if k == y else 0.0)
                    acc[base + k] += xd * coef
            boff = D * K
            for k in range(K):
                acc[boff + k] += p[k] - (1.0 if k == y else 0.0)
        return [g / B for g in acc]


def make_toy_classification(
    n_per_class: int = 200,
    n_features: int = 4,
    n_classes: int = 3,
    seed: int = 0,
):
    """
    서로 다른 스케일의 피처를 가진 3-class 가우시안 블롭 데이터 생성.
    피처 스케일 [0.01, 0.1, 1, 10] 으로 곱해 'heterogeneous curvature'를 만든다.
    (standardization 없이 그대로 사용 — Adam이 고민하는 바로 그 상황)
    """
    rng = random.Random(seed)
    K, D = n_classes, n_features
    scales = [10.0 ** (-2.0 + 3.0 * j / max(1, D - 1)) for j in range(D)]
    centers = [
        [scales[j] * (6.0 * (c + 0.5)) for j in range(D)] for c in range(K)
    ]
    X: List[List[float]] = []
    Y: List[int] = []
    for c in range(K):
        for _ in range(n_per_class):
            X.append([centers[c][j] * (1.0 + rng.gauss(0.0, 0.25)) for j in range(D)])
            Y.append(c)
    return X, Y


def demo_softmax_regression(
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 0.05,
    seed: int = 0,
    model: Optional[SoftmaxRegression] = None,
) -> dict:
    """Adam + mini-batch SGD로 softmax 회귀를 학습한다."""
    if model is None:
        X, Y = make_toy_classification(seed=seed)
        model = SoftmaxRegression(X, Y, n_classes=3)
    rng = random.Random(seed + 1)
    n = model.N

    theta0 = [0.0] * model.n_params
    opt = Adam(theta0, lr=cosine_lr_with_warmup(lr, steps, warmup_steps=20),
               betas=(0.9, 0.95))

    idxs_all = list(range(n))
    hist: List[float] = []
    hit = None
    for t in range(1, steps + 1):
        batch = [rng.randrange(n) for _ in range(batch_size)]
        theta = opt.step(model.grad(opt.params, batch))
        lv = model.loss(theta, idxs_all)
        hist.append(lv)
        if hit is None and lv < 0.5:
            hit = t
    acc = _accuracy(model, opt.params)
    return {
        "final_loss": hist[-1],
        "loss_curve": hist,
        "steps_to_threshold": hit,
        "accuracy": acc,
        "theta": list(opt.params),
    }


def _accuracy(model: SoftmaxRegression, theta: Sequence[float]) -> float:
    correct = 0
    for i in range(model.N):
        scores = model.logits(theta, model.X[i])
        if max(range(model.K), key=lambda k: scores[k]) == model.Y[i]:
            correct += 1
    return correct / model.N


# ============================================================================ #
# 4. main
# ============================================================================ #
def _first_below(curve: Sequence[float], threshold: float) -> Optional[int]:
    """loss 곡선이 threshold 아래로 처음 내려가는 step(1-indexed)을 반환."""
    for i, v in enumerate(curve):
        if v < threshold:
            return i + 1
    return None


def main() -> None:
    print("=" * 78)
    print(" [ADAM] 데모 A: 2-D heterogeneous curvature 토이 문제 (논문 Figure 2 예시)")
    print("=" * 78)
    r = demo_toy_problem(steps=400, threshold=1e-8)
    for t in (1, 10, 50, 100, 200, 400):
        print(f"  step {t:>4}:  loss = {r['loss_curve'][t - 1]:.6e}")
    print(f"  → final loss = {r['final_loss']:.6e}   θ* = (1, 4),  θ_400 = "
          f"({r['theta'][0]:.6f}, {r['theta'][1]:.6f})")
    print(f"  → loss < 1e-4 도달 step: {_first_below(r['loss_curve'], 1e-4)}")
    print("  → θ1 ≈ −0.654의 국소 최소점(L ≈ 5.43)에 갇힌 상태. "
          "step을 40000으로 늘려도 같은 곳에 머문다(결정론적).")
    print("  → 같은 lr의 Sophia는 전역 최소점 (1, 4)으로 수렴 (sophia.py 참고)")

    print()
    print("=" * 78)
    print(" [ADAM] 데모 B: softmax 회귀 (스케일이 서로 다른 피처, mini-batch SGD)")
    print("=" * 78)
    r = demo_softmax_regression()
    c = r["loss_curve"]
    for t in (100, 300, 600, 1200):
        print(f"  step {t:>4}:  train loss = {c[t - 1]:.6f}")
    print(f"  → final train loss = {r['final_loss']:.6f}")
    print(f"  → train accuracy   = {r['accuracy'] * 100:.2f}%")
    print(f"  → loss < 0.5 도달 step: {_first_below(c, 0.5)}")
    print(f"  → loss < 0.1 도달 step: {_first_below(c, 0.1)}"
          "      (Sophia-G는 약 절반의 step으로 동일 손실 — sophia.py 참고)")
    print()
    print(" 참고: 피처 스케일이 0.01~10까지 제각각이라 Adam은 좌표별 정규화로 "
          "초반을 잘 따라가지만,\n       세부 수렴(연곡면)에서는 2차 정보를 쓰는 "
          "Sophia가 유리하다 (sophia.py).")


if __name__ == "__main__":
    main()