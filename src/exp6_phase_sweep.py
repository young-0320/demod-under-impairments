"""
exp6_phase_sweep.py — 실험 6 (직접 구현하는 실험): 고정 판정은 위상 오프셋 몇 도까지 버티는가?

질문
  실험 1 의 S2 는 위상 오프셋을 25° 한 값으로만 봤다. 그래서 "고정 판정이 깨진다"는 것만 알고,
  몇 도부터 깨지기 시작하는지, 그 곡선이 이론으로 설명되는지는 모른다.
  QPSK, Eb/No = 8 dB 에서 위상 오프셋 θ 를 0° ~ 45° 로 바꿔 가며
    ① 고정 판정(6주차 decode)의 BER   ② 소프트맥스 회귀 복조기의 BER   ③ 고정 판정의 이론 BER
  을 한 그래프에 그린다.

이 파일은 뼈대만 있다. TODO 1~3 을 직접 채워야 돌아간다. 안내: etc/직접_해보기.md
  python src/exp6_phase_sweep.py --check    # TODO 를 채운 뒤 자가 점검
  python src/exp6_phase_sweep.py            # 실험 실행 → results/fig6_phase_sweep.png, phase_sweep.json
"""
import os
import sys
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modulation import QPSK, Q                 # Q(x) = 표준정규분포의 꼬리 확률
from channel import Channel                    # Channel(phase_deg=θ) 로 위상 오프셋만 있는 채널을 만든다
from softmax_gd import SoftmaxGD               # SoftmaxGD(4).fit(X, y) → .predict(X)
from experiments import transmit, setup_matplotlib, SEED, RESULTS
#   transmit(mod, ch, Nsym, EbNo_dB) → (rx, data)
#     rx   : 복조기 입력 (a0', a1'), shape (Nsym, 2)
#     data : 보낸 심볼 번호(정답), shape (Nsym,)
#   mod.decide(rx)                 → 고정 판정이 고른 심볼 번호
#   mod.countError(pred, data=y)   → 틀린 비트 수.  호출 뒤 mod.number_of_bits 에 전체 비트 수가 들어 있다

THETAS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]      # 위상 오프셋 [deg]
EBNO_DB = 8.0
N_TRAIN = 20_000          # 파일럿(학습) 심볼 수
N_TEST = 400_000          # 테스트 심볼 수


# ----------------------------------------------------------------------
# TODO 1. 고정 판정의 이론 BER (위상 오프셋 θ 가 있을 때)
# ----------------------------------------------------------------------
def theory_fixed_ber(theta_deg, EbNo_dB):
    """위상 오프셋 θ 가 있는 QPSK 를 '고정 판정'으로 복조했을 때의 이론 BER.

    유도 순서 (종이에 먼저 풀어 볼 것 — etc/직접_해보기.md 2절에 그림 설명이 있다)
      1) 심볼 (A, A) 를 θ 만큼 회전시키면 좌표가 어떻게 되는가?  (channel.py 의 rotate 참고)
      2) 고정 판정의 경계는 a0' = 0 과 a1' = 0 두 직선이다.
         회전된 점에서 각 경계까지의 거리는 얼마인가?
      3) 각 축의 잡음은 표준편차 σ = sqrt(No/2) 인 가우시안이다.
         거리가 d 일 때 경계를 넘어갈 확률은 Q(d / σ).
         A / σ 를 Eb/No 로 쓰면?  (QPSK 는 Eb = A², modulation.py 의 setNoise 참고)
      4) 비트가 2개이므로 BER 은 두 확률의 평균이다. (왜 평균인가? Gray 배치와 관련 있다)
      검산: θ = 0 이면 익숙한 식 Q(sqrt(2 Eb/No)) 가 나와야 한다.
    """
    # ---- 여기부터 직접 작성 (3~6줄) ----
    raise NotImplementedError("TODO 1: theory_fixed_ber 를 구현하세요")
    # ---- 여기까지 ----


# ----------------------------------------------------------------------
# TODO 2. 한 각도에서 BER 측정
# ----------------------------------------------------------------------
def measure(theta_deg, EbNo_dB=EBNO_DB, n_train=N_TRAIN, n_test=N_TEST):
    """위상 오프셋 θ 인 채널에서 (고정 판정 BER, 소프트맥스 BER) 을 측정해 돌려준다.

    할 일
      1) 변조기와 채널을 만든다:  QPSK(seed=SEED),  Channel(phase_deg=theta_deg)
      2) 파일럿 n_train 개를 보내고(transmit), 그 결과로 SoftmaxGD(4) 를 학습시킨다
      3) 테스트 심볼 n_test 개를 '새로' 보낸다  (파일럿을 테스트에 다시 쓰면 안 되는 이유는?)
      4) 고정 판정과 소프트맥스 각각의 BER = 틀린 비트 수 / 전체 비트 수
    참고: experiments.py 의 run_window_ablation 이 같은 순서로 되어 있다.
    """
    # ---- 여기부터 직접 작성 (8~12줄) ----
    raise NotImplementedError("TODO 2: measure 를 구현하세요")
    # return ber_fixed, ber_softmax
    # ---- 여기까지 ----


# ----------------------------------------------------------------------
# TODO 3. 각도 스윕
# ----------------------------------------------------------------------
def run_sweep(thetas=THETAS):
    """thetas 의 각도마다 measure 와 theory_fixed_ber 를 불러 결과를 모은다.
    반환 형식(그래프 함수가 이 키를 쓴다):
      {"theta_deg": [...], "EbNo_dB": 8.0,
       "fixed": [...], "softmax": [...], "theory_fixed": [...]}
    각도 하나가 끝날 때마다 print 로 한 줄씩 찍어 두면 진행 상황을 볼 수 있다."""
    # ---- 여기부터 직접 작성 (6~10줄) ----
    raise NotImplementedError("TODO 3: run_sweep 을 구현하세요")
    # ---- 여기까지 ----


# ======================================================================
# 아래는 완성되어 있다 (그래프, 저장, 자가 점검). 읽어 보고 필요하면 고쳐도 된다.
# ======================================================================
def plot(res, path):
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = res["theta_deg"]
    ax.semilogy(x, res["theory_fixed"], "k:", lw=1.5, label="fixed 이론식 (TODO 1)")
    ax.semilogy(x, res["fixed"], color="#444444", marker="s", lw=1.6, label="fixed (측정)")
    ax.semilogy(x, res["softmax"], color="#1f77b4", marker="o", lw=1.6, label="softmax 회귀 (측정)")
    ax.axhline(float(Q(np.sqrt(2 * 10 ** (res["EbNo_dB"] / 10)))), color="#2ca02c", ls="-.", lw=1.2,
               label="위상 오프셋이 없을 때의 이론 BER")
    ax.set_xlabel("위상 오프셋 θ [deg]")
    ax.set_ylabel("BER")
    ax.set_title(f"실험 6. 위상 오프셋에 따른 BER (QPSK, Eb/No = {res['EbNo_dB']:g} dB)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def self_check():
    """TODO 1, 2 가 맞는지 숫자로 확인한다. 정답 코드가 아니라 '나와야 하는 값'만 들어 있다."""
    ok = True
    print("[TODO 1] theory_fixed_ber(θ, 8 dB)")
    for theta, want in EXPECTED_THEORY.items():
        got = float(theory_fixed_ber(theta, 8.0))
        good = abs(got - want) <= 0.01 * want
        ok &= good
        print(f"   θ={theta:>2}°  계산값 {got:.4e}   기대값 {want:.4e}   {'OK' if good else '불일치'}")
    print("[TODO 2] measure(θ) — 측정값이 이론식과 맞는가 (테스트 20만 심볼, ±15% 이내면 OK)")
    for theta in (15, 30):
        bf, bs = measure(theta, n_test=200_000)
        th = float(theory_fixed_ber(theta, 8.0))
        good = abs(bf - th) <= 0.15 * th and bs < bf
        ok &= good
        print(f"   θ={theta:>2}°  fixed {bf:.3e} (이론 {th:.3e})   softmax {bs:.3e}   {'OK' if good else '확인 필요'}")
    print("모두 통과" if ok else "불일치가 있다 — 유도 과정과 코드를 다시 볼 것")
    return ok


# 자가 점검용 기대값 (Eb/No = 8 dB). 식을 맞게 유도했다면 이 값이 나온다.
EXPECTED_THEORY = {0: 1.9091e-04, 10: 9.9908e-04, 20: 8.4369e-03, 30: 4.8379e-02, 45: 2.5000e-01}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="TODO 1, 2 자가 점검만 한다")
    args = ap.parse_args()
    if args.check:
        sys.exit(0 if self_check() else 1)
    res = run_sweep()
    with open(os.path.join(RESULTS, "phase_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    plot(res, os.path.join(RESULTS, "fig6_phase_sweep.png"))
    print("저장:", os.path.join(RESULTS, "fig6_phase_sweep.png"))


if __name__ == "__main__":
    main()
