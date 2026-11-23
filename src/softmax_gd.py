"""
softmax_gd.py — 7주차 PPT(선형회귀 → 경사하강법 → 로지스틱 회귀)를
그대로 확장한 '소프트맥스 회귀' 분류기. numpy 로 직접 구현 (라이브러리 학습 함수 없음).

7주차 PPT 의 흐름:
  Hypothesis  : H(x) = sigmoid(Wx + b)                 (2-class)
  Cost        : C(H(x), y) = -y log H(x) - (1-y) log(1-H(x))
  Optimization: W ← W - learning_rate · ∂cost/∂W       (경사하강법)

이 파일은 클래스가 K 개(QPSK 4, 16QAM 16)라서 sigmoid 를 softmax 로 바꾼 것이다.
  Hypothesis  : H(x) = softmax(xW + b),   H_k = exp(z_k) / Σ_j exp(z_j)
  Cost        : cost = -(1/m) Σ_i Σ_k Y_ik log H_ik        (cross-entropy, PPT 식의 K-class 판)
  Gradient    : ∂cost/∂W = (1/m) Xᵀ (H - Y),   ∂cost/∂b = (1/m) Σ_i (H - Y)_i
               → 선형회귀 PPT 의 2x(xw - y) 와 같은 꼴: (입력) × (예측 - 정답)
  Update      : W ← W - learning_rate · ∂cost/∂W   (PPT 와 동일)

판정 경계: 클래스 k 와 j 의 경계는 z_k = z_j, 즉 (W_k - W_j)·x + (b_k - b_j) = 0 → 직선.
따라서 이 분류기가 만들 수 있는 판정 영역은 '직선으로 둘러싸인 볼록 다각형' 뿐이다.
  → 회전·기울어짐·압축된 성상도(무기억 왜곡)는 표현 가능 (보로노이 영역은 볼록)
  → ISI 처럼 한 클래스가 여러 덩어리로 흩어지는 경우(비볼록)는 표현 불가능
이 한계가 S4 에서 MLP 와 갈리는 지점이다.
"""
import numpy as np


class SoftmaxGD:
    def __init__(self, n_classes, learning_rate=2.0, epochs=800, seed=0):
        # learning_rate 2.0 / 800회: 입력을 RMS=1 로 정규화했을 때 16QAM 까지 수렴하는 값.
        # (0.5 / 600회로는 16QAM 에서 덜 수렴해서 MLP 보다 나쁘게 나왔다 — 실험 중 확인)
        self.K = n_classes
        self.learning_rate = learning_rate      # PPT 변수명 유지
        self.epochs = epochs
        self.rng = np.random.default_rng(seed)
        self.W = None                           # (d, K)
        self.b = None                           # (K,)
        self.scale = 1.0                        # 입력 정규화 상수 (학습 데이터 RMS)
        self.cost_history = []                  # PPT 'cost graph' 용

    # ---- hypothesis ----
    @staticmethod
    def softmax(z):
        z = z - z.max(axis=1, keepdims=True)    # overflow 방지 (값은 변하지 않음)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def hypothesis(self, X):
        """H(x) = softmax(xW + b)  → 각 클래스일 확률, shape (m, K)"""
        return self.softmax(X @ self.W + self.b)

    # ---- cost ----
    @staticmethod
    def cost(H, Y):
        """cross-entropy = -(1/m) Σ Y log H   (PPT 로지스틱 cost 의 K-class 일반화)"""
        m = H.shape[0]
        return float(-np.sum(Y * np.log(H + 1e-12)) / m)

    # ---- training (gradient descent) ----
    def fit(self, X, y):
        """X: (m, d) 입력 (a0', a1', ...),  y: (m,) 정답 심볼 번호"""
        X = np.asarray(X, dtype=float)
        self.scale = float(np.sqrt(np.mean(X ** 2)))     # 입력 크기를 1 근처로 맞춰 GD 안정화
        Xn = X / self.scale
        m, d = Xn.shape

        Y = np.zeros((m, self.K))                        # one-hot 정답
        Y[np.arange(m), y] = 1.0

        self.W = self.rng.normal(0.0, 0.01, size=(d, self.K))
        self.b = np.zeros(self.K)
        self.cost_history = []

        for epoch in range(self.epochs):
            H = self.hypothesis(Xn)                      # 1) 예측
            self.cost_history.append(self.cost(H, Y))    # 2) cost 기록
            dW = Xn.T @ (H - Y) / m                      # 3) 기울기 (입력 × 오차)
            db = (H - Y).sum(axis=0) / m
            self.W -= self.learning_rate * dW            # 4) 경사 반대 방향으로 한 걸음
            self.b -= self.learning_rate * db
        return self

    # ---- inference ----
    def predict(self, X):
        Xn = np.asarray(X, dtype=float) / self.scale
        return np.argmax(Xn @ self.W + self.b, axis=1)   # softmax 는 단조라 argmax 에 불필요


if __name__ == "__main__":
    # 자가검증: 회전된 QPSK 성상도를 학습해서 복조할 수 있는지
    from modulation import QPSK
    from channel import Channel
    m = QPSK(seed=1)
    ch = Channel(phase_deg=30.0)
    m.setData(20_000)
    m.setNoise(8.0)
    m.encode(ch.tx(np.stack([m.a0[m.data], m.a1[m.data]], axis=1)))
    m.noise()
    X = ch.rx(m.project())
    clf = SoftmaxGD(4).fit(X, m.data)
    print("final cost:", round(clf.cost_history[-1], 4))
    print("fixed-threshold BER :", m.countError(m.decide(X)) / m.number_of_bits)
    print("softmax GD BER      :", m.countError(clf.predict(X)) / m.number_of_bits,
          " (theory", float(m.theory_ber(8.0)), ")")
