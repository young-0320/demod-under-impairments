"""
modulation.py — EE370 6주차 PPT "Digital modulation family"의 Python 포팅

PPT의 부모 클래스 Digital_Modulation 과 자식 클래스 QPSK / QAM16 을 그대로 옮겼다.
멤버 이름(co, c1, Nsymbols, Nbits, a0, a1, A, sqrtNo2, s, r, data, decoded_data,
number_of_bits, number_of_error_bits)과 멤버 함수 이름
(setSymbols, encode, noise, decode, countError)은 PPT와 동일하게 유지한다.

PPT와 다른 점 (왜 바꿨는지):
  1) 심볼을 1개씩 for 루프로 처리하지 않고 Nsym 개를 행렬 하나로 한 번에 처리한다.
     BER 1e-5 까지 측정하려면 수백만 심볼이 필요해서 Python 루프로는 느리다.
     s 의 shape = (Nsym, N) : 한 행이 심볼 하나의 파형 s[k], k = 0..N-1
  2) PPT의 decode() 를 project() + decide() 두 단계로 쪼갰다.
       project(): a0' = r·c0, a1' = r·c1   (PPT 4번 "Receiver" 단계)
       decide() : (a0', a1') 에서 가장 가까운 심볼점 선택 (PPT 5번 "Evaluator" 판정)
     학습 기반 복조기(softmax_gd.py, mlp.py)는 project() 의 출력 (a0', a1') 을 입력으로 받고
     decide() 만 자기 방식으로 바꾸기 때문에 이렇게 나눠야 비교가 공정해진다.
     decode() 자체는 PPT와 동일하게 project() → decide() 를 순서대로 호출한다.
"""
import numpy as np


class Digital_Modulation:
    """PPT 'Parent class' 슬라이드의 Digital_Modulation"""

    def __init__(self, A=1.0, N=20, seed=None):
        self.N = N                              # 심볼 하나당 샘플 수 (PPT: N = 20)
        self.A = float(A)                       # 신호 진폭 [V]
        self.rng = np.random.default_rng(seed)  # 난수 발생기 (PPT: default_random_engine)

        # 정규직교 벡터 c0[k], c1[k]  (PPT 'Discrete orthonormal vectors' 슬라이드)
        #   c0[k] = sqrt(2/N) cos(2π f0 k Δt / T),  Δt = T/N, f0 = 1  →  cos(2π k / N)
        #   c1[k] = sqrt(2/N) sin(2π f1 k Δt / T),  f1 = 1            →  sin(2π k / N)
        #   sqrt(2/N) 은 Σ_k c_i[k]^2 = 1 이 되도록 하는 정규화 상수
        k = np.arange(N)
        self.co = np.sqrt(2.0 / N) * np.cos(2.0 * np.pi * k / N)
        self.c1 = np.sqrt(2.0 / N) * np.sin(2.0 * np.pi * k / N)

        # 자식 클래스가 채우는 값들 (PPT: virtual void setSymbols())
        self.Nsymbols = 0                       # 심볼 개수 (QPSK 4, 16QAM 16)
        self.Nbits = 0                          # 심볼당 비트 수 (QPSK 2, 16QAM 4)
        self.a0 = None                          # a0[Nsymbols] : 각 심볼의 c0 방향 진폭
        self.a1 = None                          # a1[Nsymbols] : 각 심볼의 c1 방향 진폭
        self.setSymbols()

        # 송수신 과정에서 채워지는 값들
        self.sqrtNo2 = 0.0                      # 잡음 표준편차 sqrt(No/2)  (PPT: sqrtNo2)
        self.data = None                        # 보낼 심볼 번호 배열, shape (Nsym,)
        self.decoded_data = None                # 복조된 심볼 번호 배열
        self.s = None                           # 송신 파형, shape (Nsym, N)
        self.r = None                           # 수신 파형 r = s + n
        self.number_of_bits = 0
        self.number_of_error_bits = 0

    # ---- 자식이 반드시 구현 ----
    def setSymbols(self):
        raise NotImplementedError

    def theory_ber(self, EbNo_dB):
        raise NotImplementedError

    # ---- 에너지 / 잡음 설정 ----
    def Es(self):
        """평균 심볼 에너지. c0, c1 이 정규직교라서 |s|^2 = a0^2 + a1^2 이다.
        PPT: 'Average of the sum of squares between origin and distance'
        (PPT는 여기에 비트 시간 Tb 를 곱한 연속시간 표현을 쓰지만,
         이산 정규직교 벡터로 구현하면 Tb 가 1로 정규화된 것과 같다.)"""
        return float(np.mean(self.a0 ** 2 + self.a1 ** 2))

    def Eb(self):
        """비트 에너지 Eb = Es / Nbits  (PPT: Eb = Es / 2bits)"""
        return self.Es() / self.Nbits

    def setNoise(self, EbNo_dB):
        """Eb/No [dB] 로부터 잡음 표준편차 sqrtNo2 를 정한다.
        PPT 'SNR' 슬라이드:  10 log10(Eb/No) = SNR_dB  →  No = Eb / 10^(SNR_dB/10)
                            normal_distribution<double> dist(0.0, sqrt(No/2.0));"""
        No = self.Eb() / (10.0 ** (EbNo_dB / 10.0))
        self.sqrtNo2 = np.sqrt(No / 2.0)
        return self.sqrtNo2

    # ---- 송신 ----
    def setData(self, Nsym):
        """임의의 이진 데이터를 Nbits 씩 묶어 심볼 번호로 만든 것 (PPT Sender 1번)"""
        self.data = self.rng.integers(0, self.Nsymbols, size=Nsym)
        return self.data

    def encode(self, a0a1=None):
        """data → s = a0 c0 + a1 c1   (PPT Sender 2번, void encode())
        a0a1 을 주면 (채널 손상이 들어간 심볼 좌표) 그 좌표로 파형을 만든다."""
        if a0a1 is None:
            a0a1 = np.stack([self.a0[self.data], self.a1[self.data]], axis=1)
        # (Nsym,1)*(1,N) + (Nsym,1)*(1,N)  →  s[n, k] = a0[n] c0[k] + a1[n] c1[k]
        self.s = a0a1[:, 0:1] * self.co[None, :] + a0a1[:, 1:2] * self.c1[None, :]
        return self.s

    # ---- 채널 ----
    def noise(self):
        """r = s + n,  n[k] ~ G(0, No/2)   (PPT Sender 3번, void noise())"""
        n = self.rng.normal(0.0, self.sqrtNo2, size=self.s.shape)
        self.r = self.s + n
        return self.r

    # ---- 수신 ----
    def project(self):
        """a'_i = r · c_i = Σ_k r[k] c_i[k]   (PPT Receiver 4번)
        반환 shape (Nsym, 2) : 열 0 = a0', 열 1 = a1'  → 성상도 그래프의 점 좌표"""
        a0p = self.r @ self.co
        a1p = self.r @ self.c1
        return np.stack([a0p, a1p], axis=1)

    def decide(self, a0a1p):
        """(a0', a1') 와 Nsymbols 개 심볼점 사이의 거리를 모두 구해 가장 가까운 것을 고른다.
        = '고정 임계값' 복조기. 심볼점이 정상 위치에 있다는 가정이 깔려 있어서
        채널이 성상도를 회전/압축시키면 이 가정이 깨지고 오류가 난다."""
        points = np.stack([self.a0, self.a1], axis=1)             # (Nsymbols, 2)
        d2 = ((a0a1p[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)   # (Nsym, Nsymbols)
        self.decoded_data = np.argmin(d2, axis=1)
        return self.decoded_data

    def decode(self):
        """PPT의 decode() : 투영 → 판정"""
        return self.decide(self.project())

    # ---- 평가 ----
    def countError(self, decoded=None, data=None):
        """원래 data 와 decoded_data 의 비트가 몇 개 다른지 센다 (PPT Evaluator 5번).
        data ^ decoded 의 1인 비트 수 = 그 심볼에서 틀린 비트 수
        (data 를 따로 주면 그걸 정답으로 쓴다 — 학습용/테스트용 심볼을 번갈아 만들 때 필요)"""
        if decoded is None:
            decoded = self.decoded_data
        if data is None:
            data = self.data
        xor = np.bitwise_xor(data, decoded).astype(np.uint8)
        self.number_of_error_bits = int(np.unpackbits(xor[:, None], axis=1).sum())
        self.number_of_bits = int(data.size * self.Nbits)
        return self.number_of_error_bits

    def ber(self):
        return self.number_of_error_bits / self.number_of_bits


class QPSK(Digital_Modulation):
    """PPT 'QPSK class' : setSymbols 와 decode 만 다르고 나머지는 상속"""

    def setSymbols(self):
        A = self.A
        self.Nsymbols = 4
        self.Nbits = 2
        # PPT: (a0, a1) = (A, A), (A, -A), (-A, -A), (-A, A) for 00, 01, 11, 10
        #      배열 인덱스 = 2비트 값 (00→0, 01→1, 10→2, 11→3) 이 되도록 배치
        #      인접 심볼끼리 1비트만 다른 Gray 배치
        self.a0 = np.array([ A,  A, -A, -A])   # 00:(A,A) 01:(A,-A) 10:(-A,A) 11:(-A,-A)
        self.a1 = np.array([ A, -A,  A, -A])

    def theory_ber(self, EbNo_dB):
        """QPSK 이론 BER = Q( sqrt(2 Eb/No) )  — AWGN 에서의 하한"""
        EbNo = 10.0 ** (np.asarray(EbNo_dB, dtype=float) / 10.0)
        return Q(np.sqrt(2.0 * EbNo))


class QAM16(Digital_Modulation):
    """PPT 'QAM (Example3)' : 16QAM. 각 축에 2비트씩 Gray 배치"""

    def setSymbols(self):
        A = self.A
        self.Nsymbols = 16
        self.Nbits = 4
        # 한 축의 2비트 → 진폭 : 00→-3A, 01→-A, 11→A, 10→3A  (Gray)
        level = np.array([-3 * A, -A, A, 3 * A])
        gray = np.array([0, 1, 3, 2])          # 인덱스 순서대로의 비트 값
        amp_of_bits = np.empty(4)
        amp_of_bits[gray] = level              # amp_of_bits[비트값] = 진폭
        # 심볼 번호 = (상위 2비트 → a0) << 2 | (하위 2비트 → a1)
        idx = np.arange(16)
        self.a0 = amp_of_bits[idx >> 2]
        self.a1 = amp_of_bits[idx & 3]
        # 확인: Es = (2A²·4 + 10A²·8 + 18A²·4)/16 = 10A²,  Eb = 10A²/4  (PPT 16QAM parameters)

    def theory_ber(self, EbNo_dB):
        """16QAM Gray 매핑 근사 BER ≈ (3/4) Q( sqrt(4/5 · Eb/No) )  (첫 항 근사)"""
        EbNo = 10.0 ** (np.asarray(EbNo_dB, dtype=float) / 10.0)
        return 0.75 * Q(np.sqrt(0.8 * EbNo))


def Q(x):
    """Q 함수 = 표준정규분포의 꼬리 확률 P[X > x] = 0.5 erfc(x/√2)"""
    from scipy.special import erfc
    return 0.5 * erfc(np.asarray(x, dtype=float) / np.sqrt(2.0))


def make_modulation(name, **kw):
    if name.upper() == "QPSK":
        return QPSK(**kw)
    if name.upper() in ("16QAM", "QAM16"):
        return QAM16(**kw)
    raise ValueError(name)


if __name__ == "__main__":
    # 간단 자가검증: 정규직교성, AWGN BER 이 이론치와 맞는지
    m = QPSK(seed=0)
    print("c0·c0 =", round(m.co @ m.co, 6), " c1·c1 =", round(m.c1 @ m.c1, 6),
          " c0·c1 =", round(m.co @ m.c1, 6))
    for EbNo_dB in [0, 4, 8]:
        m.setData(200_000)
        m.setNoise(EbNo_dB)
        m.encode()
        m.noise()
        m.decode()
        m.countError()
        print(f"QPSK Eb/No={EbNo_dB} dB  sim BER={m.ber():.3e}  theory={m.theory_ber(EbNo_dB):.3e}")
    q = QAM16(seed=0)
    print("16QAM Es =", q.Es(), "(기대 10A²)  Eb =", q.Eb())
    for EbNo_dB in [4, 8, 12]:
        q.setData(200_000)
        q.setNoise(EbNo_dB)
        q.encode()
        q.noise()
        q.decode()
        q.countError()
        print(f"16QAM Eb/No={EbNo_dB} dB  sim BER={q.ber():.3e}  theory≈{q.theory_ber(EbNo_dB):.3e}")
