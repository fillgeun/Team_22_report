"""
================================================================================
 Sophia Optimizer — 바닐라 Python 구현 (표준 라이브러리만 사용, NumPy/PyTorch 불필요)
--------------------------------------------------------------------------------
 Paper: "Sophia: A Scalable Stochastic Second-order Optimizer for
         Language Model Pre-training"
        Hong Liu, Zhiyuan Li, David Hall, Percy Liang, Tengyu Ma (2024)
        arXiv:2305.14342v4   (https://arxiv.org/abs/2305.14342)

--------------------------------------------------------------------------------
 [Algorithm 3] Sophia  — 논문 원문 그대로
--------------------------------------------------------------------------------
 1: Input: θ1, learning rate {ηt}, hyperparameters λ, γ, β1, β2, ϵ and
           estimator choice Estimator ∈ {Hutchinson, Gauss-Newton-Bartlett}
 2: Set m0 = 0, v0 = 0, h_{1−k} = 0
 3: for t = 1 to T do
 4:   Compute minibatch loss Lt(θt).
 5:   Compute gt = ∇Lt(θt).
 6:   mt = β1·m_{t−1} + (1 − β1)·gt
 7:   if t mod k = 1 then
 8:     Compute ĥt = Estimator(θt)
 9:     ht = β2·h_{t−k} + (1 − β2)·ĥt
10:    else
11:     ht = h_{t−1}
12:   θt = θt − ηt·λ·θt                                  (weight decay)
13:   θt+1 = θt − ηt · clip(mt / max{γ · ht, ϵ}, 1)

  * clip(z,1) = max(min(z,1), −1)  (element-wise)
  * 논문 설정값: β1 = 0.96, β2 = 0.99, ϵ = 1e-12, k = 10,
                 γ = 0.01(Sophia-H) / 0.05(Sophia-G), λ = 0.2,
                 lr ≈ 0.8 × AdamW-lr, cosine LR (final LR = 0.05 × peak LR)
  * γ 튜닝 가이드(논문 §3.1): clip되지 않은 좌표의 비율(|m_t/max{γh_t,ϵ}| < 1)이
    10% ~ 50% 가 되도록 γ를 조절한다.

--------------------------------------------------------------------------------
 [Algorithm 2] Gauss-Newton-Bartlett (GNB): Sophia-G의 diagonal Hessian 추정기
--------------------------------------------------------------------------------
 1: Input: parameter θ.
 2: Draw a mini-batch of input {x_b}_{b=1}^{B}.
 3: Compute logits on the mini-batch: {f(θ, x_b)}.
 4: Sample ŷ_b ~ softmax(f(θ, x_b)), ∀b ∈ [B].
 5: Calculate ĝ = ∇( 1/B · Σ_b ℓ(f(θ, x_b), ŷ_b) ).
 6: return B · ĝ ⊙ ĝ.

--------------------------------------------------------------------------------
 [Algorithm 1] Hutchinson: Sophia-H의 diagonal Hessian 추정기
--------------------------------------------------------------------------------
 1: Input: parameter θ.
 2: Compute mini-batch loss L(θ).
 3: Draw u from N(0, I_d).
 4: return u ⊙ ∇(⟨∇L(θ), u⟩).

 실행:  python sophia.py
================================================================================
"""

from __future__ import annotations

import math
import random
from typing import Callable, List, Optional, Sequence, Union

Number = Union[int, float]

__all__ = [
    "Sophia",
    "clip",
    "cosine_lr_with_warmup",
    "gnb_hessian_diag_from_sample_grads",
    "SoftmaxRegression",
    "make_toy_classification",
    "demo_toy_problem",
    "demo_softmax_regression",
    "main",
]


# ============================================================================ #
# 0. 유틸리티
# ============================================================================ #
def clip(z: float, radius: float = 1.0) -> float:
    """clip(z, ρ) = max{min{z, ρ}, −ρ}  — 논문의 clipping 함수 정의 그대로."""
    return max(min(z, radius), -radius)


def cosine_lr_with_warmup(
    peak_lr: float,
    total_steps: int,
    warmup_steps: int = 0,
    final_ratio: float = 0.05,
) -> Callable[[int], float]:
    """
    Warmup(선형 증가) + Cosine 감쇠 (최종 LR = final_ratio × peak_lr).
    반환값은 t(1-indexed)를 받는 callable — Sophia의 lr 인자로 넘길 수 있다.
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
# 1. Sophia — Second-order Clipped Stochastic Optimization (Algorithm 3)
# ============================================================================ #
class Sophia:
    """
    Sophia — 논문 Algorithm 3 구현.

        m_t = β1·m_{t−1} + (1−β1)·g_t                     (EMA of gradients)
        ĥ_t = Estimator(θ_t)                              (every k steps)
        h_t = β2·h_{t−k} + (1−β2)·ĥ_t                    (EMA of diag Hessian)
        θ_t ← θ_t − η_t·λ·θ_t                             (weight decay)
        θ_{t+1} = θ_t − η_t · clip(m_t / max{γ·h_t, ϵ}, 1)

    Parameters
    ----------
    params : list[float] 초기 파라미터 (flat)
    lr : float 또는 callable(t)->float  (학습률 η; cosine schedule 권장)
    betas : (β1, β2) — 논문 기본값 (0.96, 0.99)
    gamma : γ — update의 element-wise clipping 범위를 조절하는 스케일
             (논문: Sophia-G는 0.05, Sophia-H는 0.01)
    eps : ϵ — 분모 하한 (0 또는 음의 헤시안 방지용, 논문값 1e-12)
    weight_decay : λ — Algorithm 3 line 12의 coupled weight decay
    hessian_interval : k — 헤시안을 추정하는 주기 (논문값 10)
    estimator : callable(θ_list) -> ĥ_list
                Gauss-Newton-Bartlett(Algorithm 2) 또는 Hutchinson(Algorithm 1)
                등 diagonal Hessian 추정기를 주입한다.
    """

    def __init__(
        self,
        params: Sequence[float],
        lr: Union[Number, Callable[[int], float]] = 1e-4,
        betas: Sequence[float] = (0.96, 0.99),
        gamma: float = 0.05,
        eps: float = 1e-12,
        weight_decay: float = 0.0,
        hessian_interval: int = 10,
        estimator: Optional[Callable[[List[float]], List[float]]] = None,
    ) -> None:
        if estimator is None:
            raise ValueError(
                "Sophia에는 diagonal Hessian 추정기(estimator)가 필요합니다. "
                "예) GNB(Algorithm 2) 또는 Hutchinson(Algorithm 1) 구현."
            )
        self.params: List[float] = [float(v) for v in params]
        n = len(self.params)
        self.m: List[float] = [0.0] * n          # gradient EMA
        self.h_ema: List[float] = [0.0] * n      # h_{1−k} = 0
        self.h: List[float] = [0.0] * n          # 현재 h_t
        self.lr = lr
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.gamma = float(gamma)
        self.eps = float(eps)
        self.weight_decay = float(weight_decay)
        self.k = int(hessian_interval)
        self.estimator = estimator
        self.t = 0
        self.update: List[float] = [0.0] * n
        self.clipped_fraction = 0.0   # clip된 좌표 비율 (γ 튜닝 지표)

    # ------------------------------------------------------------------ #
    def _lr_at(self, t: int) -> float:
        return float(self.lr(t)) if callable(self.lr) else float(self.lr)

    @property
    def unclipped_fraction(self) -> float:
        """
        clip되지 않은 좌표 비율 = |m_t / max{γ·h_t, ϵ}| < 1 인 좌표의 비율.
        논문 §3.1의 γ 튜닝 기준: 10%~50% 유지.
        """
        return 1.0 - self.clipped_fraction

    # ------------------------------------------------------------------ #
    def step(self, grad: Sequence[float]) -> List[float]:
        """grad: 파라미터와 같은 길이의 mini-batch gradient. 업데이트된 θ를 반환."""
        self.t += 1
        lr_t = self._lr_at(self.t)

        # --- line 6: m_t = β1·m_{t−1} + (1−β1)·g_t ---
        b1 = self.beta1
        for i, gi in enumerate(grad):
            self.m[i] = b1 * self.m[i] + (1.0 - b1) * gi

        # --- lines 7–11: diagonal Hessian EMA (k step 마다 추정) ---
        if self.t % self.k == 1:                     # t mod k = 1
            h_hat = self.estimator(self.params)      # ĥ_t = Estimator(θ_t)
            b2 = self.beta2
            self.h_ema = [
                b2 * self.h_ema[i] + (1.0 - b2) * h_hat[i]
                for i in range(len(self.params))
            ]
            self.h = list(self.h_ema)
        # else: h_t = h_{t−1} (값 유지)

        # --- line 12: θ_t ← θ_t − η_t·λ·θ_t (weight decay) ---
        if self.weight_decay:
            coeff = 1.0 - lr_t * self.weight_decay
            self.params = [p * coeff for p in self.params]

        # --- line 13: θ_{t+1} = θ_t − η_t · clip(m_t / max{γ·h_t, ϵ}, 1) ---
        gam, eps = self.gamma, self.eps
        new_params: List[float] = []
        n_clipped = 0
        for i, (p, mi, hi) in enumerate(zip(self.params, self.m, self.h)):
            denom = max(gam * hi, eps)               # max{γ·h_t, ϵ}
            ratio = mi / denom                        # m_t / max{γ·h_t, ϵ}
            if ratio > 1.0:
                u = 1.0
                n_clipped += 1
            elif ratio < -1.0:
                u = -1.0
                n_clipped += 1
            else:
                u = ratio
            self.update[i] = u
            new_params.append(p - lr_t * u)           # η_t · clip(·, 1)
        self.params = new_params
        self.clipped_fraction = n_clipped / max(1, len(new_params))
        return self.params

    def state_dict(self) -> dict:
        return {
            "params": list(self.params),
            "m": list(self.m),
            "h": list(self.h),
            "h_ema": list(self.h_ema),
            "t": self.t,
        }


# ============================================================================ #
# 2. Gauss-Newton-Bartlett (Algorithm 2) — 범용 헬퍼
# ============================================================================ #
def gnb_hessian_diag_from_sample_grads(
    sample_grads: Sequence[Sequence[float]],
) -> List[float]:
    """
    [Algorithm 2] 의 line 6:  return B · ĝ ⊙ ĝ

    sample_grads : per-sample gradient 리스트의 리스트, shape = (B, d)
                   각 행은  ĝ_b = ∇ℓ(f(θ, x_b), ŷ_b)  (ŷ_b는 외부에서 샘플링 완료)
    """
    B = len(sample_grads)
    if B == 0:
        raise ValueError("sample_grads가 비어 있습니다.")
    d = len(sample_grads[0])
    ghat = [0.0] * d
    for g in sample_grads:                       # ĝ = (1/B) Σ_b ĝ_b
        for i in range(d):
            ghat[i] += g[i]
    ghat = [x / B for x in ghat]
    return [B * g * g for g in ghat]             # B · ĝ ⊙ ĝ  (element-wise)
# ============================================================================ #
# 3. 데모 A — 논문 Section 2.1 / Figure 2 의 2-D 토이 문제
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

    def hess_diag(theta: List[float]) -> List[float]:
        t1, _ = theta
        h1 = 8.0 * (15.6 * t1 * t1 - 3.6 * t1 - 3.4)
        h2 = 1.0
        return [h1, h2]

    return loss, grad, hess_diag


def demo_toy_problem(
    steps: int = 400,
    threshold: float = 1e-8,
    gamma: float = 0.05,
    lr: float = 0.1,
) -> dict:
    """
    Sophia만으로 토이 문제를 최적화한다.
    (데모에서는 diagonal Hessian을 정확히 알고 있다고 가정하고 estimator로 주입한다.
     실제 학습에서는 이 자리에 GNB/Hutchinson 추정기가 들어간다.)

     Adam(adam.py)과 lr를 맞춰서 비교한다: Adam은 θ1 ≈ −0.654의 국소 최소점에
     갇히지만(loss ≈ 5.43), Sophia는 곡률 정보를 이용한 clipping으로
     전역 최소점 θ* = (1, 4)까지 수렴한다.
    """
    loss_fn, grad_fn, hess_fn = toy_objectives()
    theta0 = [-4.0, -4.0]

    opt = Sophia(
        theta0,
        lr=cosine_lr_with_warmup(lr, steps, warmup_steps=10),
        gamma=gamma,
        betas=(0.96, 0.99),
        hessian_interval=10,
        estimator=lambda th: hess_fn(th),
    )

    theta, hist, hit = list(theta0), [], None
    unclipped_hist: List[float] = []
    for t in range(1, steps + 1):
        theta = opt.step(grad_fn(theta))
        lv = loss_fn(theta)
        hist.append(lv)
        unclipped_hist.append(opt.unclipped_fraction)
        if hit is None and lv < threshold:
            hit = t
    return {
        "loss_curve": hist,
        "unclipped_fraction_curve": unclipped_hist,
        "final_loss": hist[-1],
        "theta": theta,
        "steps_to_threshold": hit,
        }


# ============================================================================ #
# 4. 데모 B — Softmax(다항) 로지스틱 회귀 + GNB 추정기 (Algorithm 2 그대로)
# ============================================================================ #
class SoftmaxRegression:
    """
    다항 로지스틱 회귀:  f(θ, x) = x·W  (W: D×K),  loss = mean cross-entropy.
    파라미터 θ는 flat list (길이 D*K + K); W[d][k] = θ[d*K + k], b[k] = θ[D*K + k].
    GNB(Algorithm 2)에 필요한 per-sample gradient 계산도 함께 제공한다.
    """

    def __init__(self, X: List[List[float]], Y: List[int], n_classes: int) -> None:
        self.X = X
        self.Y = Y
        self.K = int(n_classes)
        self.N = len(X)
        self.D = len(X[0])

    def to_matrix(self, theta: Sequence[float]) -> List[List[float]]:
        K, D = self.K, self.D
        return [[float(theta[d * K + k]) for k in range(K)] for d in range(D)]

    def bias(self, theta: Sequence[float]) -> List[float]:
        """클래스별 intercept b_k = θ[D*K + k] (피처가 모두 양수이므로 필수)."""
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

    # -------------------------------------------------------------- #
    # [Algorithm 2] Gauss-Newton-Bartlett
    # -------------------------------------------------------------- #
    def gnb_sample_grads(
        self,
        theta: Sequence[float],
        idxs: Sequence[int],
        rng: random.Random,
    ) -> List[List[float]]:
        """
        Algorithm 2 의 lines 2–5 에 해당:
          mini-batch {x_b}를 뽑고(미리 주어진 idxs),
          ŷ_b ~ softmax(f(θ, x_b)) 로 **라벨을 리샘플링**한 뒤
          ĝ_b = ∇ℓ(f(θ, x_b), ŷ_b)  (per-sample gradient)를 계산한다.
        """
        K, D = self.K, self.D
        grads: List[List[float]] = []
        for i in idxs:
            x, _ = self.X[i], self.Y[i]          # 원래 라벨은 사용하지 않음
            p = self.softmax(self.logits(theta, x))
            y_hat = _sample_categorical(p, rng)   # line 4: ŷ_b ~ softmax(f)
            g = [0.0] * (D * K + K)               # line 5: ∇ℓ(f(θ,x_b), ŷ_b)
            for d in range(D):
                xd = x[d]
                if xd == 0.0:
                    continue
                base = d * K
                for k in range(K):
                    coef = p[k] - (1.0 if k == y_hat else 0.0)
                    g[base + k] = xd * coef
            boff = D * K
            for k in range(K):                    # bias 좌표
                g[boff + k] = p[k] - (1.0 if k == y_hat else 0.0)
            grads.append(g)
        return grads

    def gnb_hessian_diag(
        self,
        theta: Sequence[float],
        idxs: Sequence[int],
        rng: random.Random,
    ) -> List[float]:
        """Algorithm 2 의 line 6:  return B · ĝ ⊙ ĝ."""
        return gnb_hessian_diag_from_sample_grads(
            self.gnb_sample_grads(theta, idxs, rng)
        )


def _sample_categorical(probs: Sequence[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    for k, p in enumerate(probs):
        acc += p
        if u < acc:
            return k
    return len(probs) - 1


def make_toy_classification(
    n_per_class: int = 200,
    n_features: int = 4,
    n_classes: int = 3,
    seed: int = 0,
):
    """
    서로 다른 스케일의 피처를 가진 3-class 가우시안 블롭 데이터 생성.
    피처 스케일 [0.01, 0.1, 1, 10] 으로 곱해 'heterogeneous curvature'를 만든다.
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


def _accuracy(model: SoftmaxRegression, theta: Sequence[float]) -> float:
    correct = 0
    for i in range(model.N):
        scores = model.logits(theta, model.X[i])
        if max(range(model.K), key=lambda k: scores[k]) == model.Y[i]:
            correct += 1
    return correct / model.N


def _first_below(curve: Sequence[float], threshold: float) -> Optional[int]:
    """loss 곡선이 threshold 아래로 처음 내려가는 step(1-indexed)을 반환."""
    for i, v in enumerate(curve):
        if v < threshold:
            return i + 1
    return None


def demo_softmax_regression(
    steps: int = 1200,
    batch_size: int = 64,
    hessian_batch: int = 240,
    lr: float = 0.05,
    gamma: float = 0.05,
    seed: int = 0,
    model: Optional[SoftmaxRegression] = None,
) -> dict:
    """
    Sophia-G (GNB 추정기) + mini-batch SGD로 softmax 회귀를 학습한다.
    gradient용 mini-batch와 GNB용 mini-batch를 따로 뽑는다(논문과 동일한 방식).
    hessian_batch = GNB 추정에 쓰이는 예시 수 (논문: 240).
    """
    if model is None:
        X, Y = make_toy_classification(seed=seed)
        model = SoftmaxRegression(X, Y, n_classes=3)
    rng = random.Random(seed + 1)
    n = model.N

    theta0 = [0.0] * model.n_params
    hessian_rng = random.Random(seed + 2)
    opt = Sophia(
        theta0,
        lr=cosine_lr_with_warmup(lr, steps, warmup_steps=20),
        gamma=gamma,
        betas=(0.96, 0.99),
        hessian_interval=10,
        estimator=lambda th: model.gnb_hessian_diag(
            th, _sample_idxs(rng, n, hessian_batch), hessian_rng
        ),
    )

    idxs_all = list(range(n))
    hist: List[float] = []
    unclipped_hist: List[float] = []
    hit = None
    for t in range(1, steps + 1):
        batch = _sample_idxs(rng, n, batch_size)
        theta = opt.step(model.grad(opt.params, batch))
        lv = model.loss(theta, idxs_all)
        hist.append(lv)
        unclipped_hist.append(opt.unclipped_fraction)
        if hit is None and lv < 0.5:
            hit = t
    return {
        "final_loss": hist[-1],
        "loss_curve": hist,
        "unclipped_fraction_curve": unclipped_hist,
        "steps_to_threshold": hit,
        "accuracy": _accuracy(model, opt.params),
        "theta": list(opt.params),
    }


def _sample_idxs(rng: random.Random, n: int, size: int) -> List[int]:
    return [rng.randrange(n) for _ in range(size)]


# ============================================================================ #
# 5. main
# ============================================================================ #
def main() -> None:
    print("=" * 78)
    print(" [SOPHIA-G] 데모 A: 2-D heterogeneous curvature 토이 문제 (논문 Figure 2 예시)")
    print("=" * 78)
    r = demo_toy_problem(steps=400, threshold=1e-8)
    for t in (1, 10, 50, 100, 200, 400):
        lv = r["loss_curve"][t - 1]
        print(f"  step {t:>4}:  loss = {lv:.6e}   (unclipped frac = "
              f"{r['unclipped_fraction_curve'][t - 1] * 100:5.1f}%)")
    print(f"  → final loss = {r['final_loss']:.6e}   θ* = (1, 4),  θ_400 = "
          f"({r['theta'][0]:.6f}, {r['theta'][1]:.6f})")
    print(f"  → loss < 1e-4 도달 step: {_first_below(r['loss_curve'], 1e-4)}")
    print("  → 같은 문제에서 Adam(lr 동일)은 θ1 ≈ −0.654의 국소 최소점에 갇힌다"
          " (adam.py 실행 결과 참고)")

    print()
    print("=" * 78)
    print(" [SOPHIA-G] 데모 B: softmax 회귀 (스케일이 서로 다른 피처, mini-batch SGD)")
    print("             diagonal Hessian = GNB 추정기 (Algorithm 2), k=10, γ=0.05")
    print("=" * 78)
    r = demo_softmax_regression()
    c = r["loss_curve"]
    for t in (100, 300, 600, 1200):
        print(f"  step {t:>4}:  train loss = {c[t - 1]:.6f}")
    print(f"  → final train loss = {r['final_loss']:.6f}")
    print(f"  → train accuracy   = {r['accuracy'] * 100:.2f}%")
    print(f"  → loss < 0.5 도달 step: {_first_below(c, 0.5)}")
    print(f"  → loss < 0.1 도달 step: {_first_below(c, 0.1)}"
          "      (Adam은 약 2배의 step이 필요 — adam.py 실행 결과 참고)")
    mean_u = sum(r["unclipped_fraction_curve"]) / len(r["unclipped_fraction_curve"])
    print(f"  → 평균 unclipped fraction = {mean_u * 100:.1f}%"
          "   (논문 §3.1 가이드: 10~50%가 되도록 γ를 튜닝)")
    print()
    print(" 참고: Adam과의 동일 예산 비교는 adam.py 를 함께 실행해볼 것.")


if __name__ == "__main__":
    main()