"""
channel.py — 채널 손상(impairment) 모델과 4단계 실험 시나리오 정의

6주차 PPT의 채널은 AWGN 하나뿐이다 (r = s + n).
이 프로젝트는 여기에 실제 통신 시스템에서 흔한 손상 4가지를 추가해서
'고정 임계값 복조기가 어디서 깨지고, 학습 기반 복조기가 어디까지 복구하는가'를 본다.

손상은 모두 심볼 좌표 (a0, a1) 수준에서 적용한다.
encode() 가 (a0, a1) 에 대해 선형이고 c0, c1 이 정규직교라서,
파형 s[k] 에 손상을 주는 것과 (a0, a1) 에 손상을 준 뒤 encode 하는 것은 같은 결과다.

적용 순서 (물리적 신호 흐름과 동일):
  송신 심볼 (a0,a1)
    → [PA 비선형 압축]      송신 증폭기 포화 (Rapp 모델)
    → [ISI 2-tap]           다중경로/대역제한으로 이전 심볼이 섞임  y[n] = x[n] + h1·x[n-1]
    → [위상 오프셋]         송수신 국부발진기 위상차 → 성상도 회전
    → encode() → noise() → project()        ← 6주차 PPT 그대로 (AWGN)
    → [IQ 불균형]           수신기 I/Q 경로의 이득·위상 불일치
    → 복조기 입력 (a0', a1')
"""
import numpy as np


class Channel:
    def __init__(self, phase_deg=0.0, iq_gain=1.0, iq_phase_deg=0.0,
                 rapp_Asat=None, rapp_p=2.0, isi_h1=0.0):
        self.phase_deg = phase_deg          # 위상 오프셋 θ [deg]
        self.iq_gain = iq_gain              # Q 경로 이득 / I 경로 이득 (1.0 = 정상)
        self.iq_phase_deg = iq_phase_deg    # Q 경로 위상 오차 φ [deg] (0 = 정확히 90°)
        self.rapp_Asat = rapp_Asat          # PA 포화 진폭 (None = 비선형 없음)
        self.rapp_p = rapp_p                # Rapp 모델 날카로움 (클수록 급격히 포화)
        self.isi_h1 = isi_h1                # 이전 심볼 누설 계수 (0 = ISI 없음)

    # ---------- 개별 손상 ----------
    @staticmethod
    def rapp(xy, Asat, p):
        """Rapp PA 모델: 진폭 ρ → ρ / (1 + (ρ/Asat)^(2p))^(1/(2p)), 위상은 유지.
        작은 신호는 그대로 통과(선형), Asat 근처부터 눌린다 → 16QAM 바깥 심볼만 안쪽으로 압축"""
        rho = np.sqrt((xy ** 2).sum(axis=1, keepdims=True)) + 1e-12
        gain = 1.0 / (1.0 + (rho / Asat) ** (2 * p)) ** (1.0 / (2 * p))
        return xy * gain

    @staticmethod
    def isi(xy, h1):
        """2-tap ISI:  y[n] = x[n] + h1 · x[n-1]   (x[-1] = 0)
        현재 심볼 좌표에 직전 심볼 좌표가 h1 배 섞인다.
        → 같은 심볼이라도 직전 심볼이 뭐였느냐에 따라 Nsymbols 개의 다른 위치에 찍힌다."""
        prev = np.vstack([np.zeros((1, 2)), xy[:-1]])
        return xy + h1 * prev

    @staticmethod
    def rotate(xy, theta_deg):
        """위상 오프셋: (a0, a1) 을 θ 만큼 회전.  s(t)=A cos(ωt+φ+θ) 에서 θ 가 바뀌면
        a0 = A cos(φ+θ), a1 = -A sin(φ+θ) → 성상도 전체가 돌아간다."""
        th = np.deg2rad(theta_deg)
        R = np.array([[np.cos(th), -np.sin(th)],
                      [np.sin(th),  np.cos(th)]])
        return xy @ R.T

    @staticmethod
    def iq_imbalance(xy, gain, phase_deg):
        """수신기 IQ 불균형: I 는 그대로, Q 는 이득 g 와 위상 오차 φ 가 들어간다.
           a0'' = a0'
           a1'' = g · ( a1' cos φ + a0' sin φ )
        → 정사각형 성상도가 기울어진 마름모/직사각형으로 변형"""
        ph = np.deg2rad(phase_deg)
        a0 = xy[:, 0]
        a1 = gain * (xy[:, 1] * np.cos(ph) + a0 * np.sin(ph))
        return np.stack([a0, a1], axis=1)

    # ---------- 송신측 / 수신측 묶음 ----------
    def tx(self, a0a1):
        """encode() 직전에 적용되는 손상들 (PA → ISI → 위상)"""
        xy = a0a1
        if self.rapp_Asat is not None:
            xy = self.rapp(xy, self.rapp_Asat, self.rapp_p)
        if self.isi_h1 != 0.0:
            xy = self.isi(xy, self.isi_h1)
        if self.phase_deg != 0.0:
            xy = self.rotate(xy, self.phase_deg)
        return xy

    def rx(self, a0a1p):
        """project() 직후에 적용되는 손상 (IQ 불균형)"""
        if self.iq_gain != 1.0 or self.iq_phase_deg != 0.0:
            return self.iq_imbalance(a0a1p, self.iq_gain, self.iq_phase_deg)
        return a0a1p

    def is_identity(self):
        return (self.phase_deg == 0 and self.iq_gain == 1 and self.iq_phase_deg == 0
                and self.rapp_Asat is None and self.isi_h1 == 0)

    def __repr__(self):
        parts = []
        if self.phase_deg:
            parts.append(f"phase={self.phase_deg}°")
        if self.iq_gain != 1 or self.iq_phase_deg:
            parts.append(f"IQ(g={self.iq_gain}, φ={self.iq_phase_deg}°)")
        if self.rapp_Asat is not None:
            parts.append(f"Rapp(Asat={self.rapp_Asat}, p={self.rapp_p})")
        if self.isi_h1:
            parts.append(f"ISI(h1={self.isi_h1})")
        return "AWGN only" if not parts else " + ".join(parts)


# ---------- 실험 4단계 (누적) ----------
# 각 단계는 '어떤 복조기가 어디서 깨지는가'를 하나씩 보여주도록 설계했다.
STAGES = [
    dict(key="S1", name="S1: AWGN only (QPSK)",
         mod="QPSK", EbNo_dB=list(range(0, 11)),
         channel=Channel()),
    # 위상 25° + IQ 불균형 → 성상도가 돌아가고 기울어짐. 고정 임계값 깨짐.
    # 선형 분류기(softmax)는 회전·기울어진 경계를 학습할 수 있다.
    dict(key="S2", name="S2: +phase offset +IQ imbalance (QPSK)",
         mod="QPSK", EbNo_dB=list(range(0, 11)),
         channel=Channel(phase_deg=25.0, iq_gain=1.25, iq_phase_deg=15.0)),
    # 16QAM + PA 압축 → 바깥 심볼만 안쪽으로 눌림. 격자 기반 고정 판정 깨짐.
    # 무기억 왜곡은 최적 판정 영역이 여전히 볼록 다각형(보로노이) → 선형 softmax 로 표현 가능.
    dict(key="S3", name="S3: +PA nonlinearity (16QAM)",
         mod="16QAM", EbNo_dB=list(range(0, 15)),
         channel=Channel(phase_deg=10.0, iq_gain=1.1, iq_phase_deg=5.0,
                         rapp_Asat=3.5, rapp_p=2.0)),
    # + ISI(h1=0.6) → 채널에 '기억'이 생김. 한 심볼이 16개 위치로 흩어져 2D 평면에서는 겹침.
    # (a0',a1') 하나만 보는 복조기는 선형이든 비선형이든 실패 → 입력에 이웃 심볼 관측(윈도우)이 필요.
    # 윈도우를 준 선형 softmax = 선형 등화기(FIR equalizer). 잔류 ISI(≈h1^L) 때문에 한계가 있고,
    # 같은 윈도우의 MLP 가 BER 을 20~36% 더 낮춘다 → '기억(윈도우)' 이 1차 요인, '비선형' 이 2차 요인.
    # 다만 채널을 아는 Viterbi 검출(experiments.mlsd_decide)과는 아직 수백 배 차이가 난다 (실험 5).
    # (h1 이 0.35 정도로 약하면 선형 등화기만으로 충분해서 MLP 와 차이가 안 난다 — 실험 과정에서 확인)
    dict(key="S4", name="S4: +ISI 2-tap, h1=0.6 (16QAM)",
         mod="16QAM", EbNo_dB=list(range(0, 17)),
         channel=Channel(phase_deg=10.0, iq_gain=1.1, iq_phase_deg=5.0,
                         rapp_Asat=3.5, rapp_p=2.0, isi_h1=0.6)),
]


def get_stage(key):
    for st in STAGES:
        if st["key"] == key:
            return st
    raise KeyError(key)
