"""
experiments.py — 실험 실행 + 그래프 생성 (results/ 에 저장)

실험 1  BER vs Eb/No          : 4단계 × 복조기 종류, 이론 곡선(AWGN 하한) 포함      → fig1_ber_vs_ebno.png
실험 2  성상도 + 판정 영역    : 단계별 수신 성상도와 복조기 3종의 판정 영역 비교     → fig2_constellation_regions.png
실험 3  학습 심볼 수 vs BER   : 파일럿을 몇 개나 보내야 학습 복조기가 수렴하는가     → fig3_train_size_vs_ber.png
                                (파일럿 추첨을 여러 번 반복해 중앙값과 최소~최대 범위를 그린다)
실험 4  학습 곡선             : softmax GD cost(PPT 'cost graph') 와 MLP loss        → fig4_learning_curves.png
실험 5  윈도우 길이 × 모델    : S4 에서 기억(L=1,3,5)과 비선형(softmax/MLP)의 기여 분리  → fig5_window_ablation.png
실험 6  위상 오프셋 스윕      : 고정 판정이 몇 도까지 버티는가, 유도한 이론식과 맞는가   → fig6_phase_sweep.png
실험 7  보는 범위 × 모델      : S4 에서 윈도우 MLP 와 1D CNN 을 같은 범위(5·9·13심볼)로 비교 → fig7_receptive_field.png
표      BER 수치표             : results/ber_table.csv, results/*.json

실행:  python src/experiments.py            (전체, CPU 에서 20분 안팎)
       python src/experiments.py --quick    (빠른 확인용, 정밀도 낮음)
       python src/experiments.py --only 67  (실험 6, 7 만)

복조기 표기
  fixed        : 6주차 PPT 의 decode() (최근접 심볼점, 고정 임계값)
  softmax-2D   : softmax 회귀, 입력 (a0', a1')
  mlp-2D       : MLP,        입력 (a0', a1')
  softmax-6D   : softmax 회귀, 입력 = (직전, 현재, 직후) 심볼의 (a0', a1')   ← S4 에서만
  mlp-6D       : MLP,        입력 = (직전, 현재, 직후) 심볼의 (a0', a1')   ← S4 에서만
  cnn          : 1D CNN (cnn.py). 수신 열 전체를 입력으로 받고 합성곱이 이웃을 본다   ← 실험 7 에서만
기준선 (학습 없이 채널을 '안다'고 가정한 검출기 — 학습 복조기가 어디까지 왔는지 재는 자)
  genie        : 왜곡된 성상도 중심과 잡음 공분산을 아는 심볼별 최대우도 판정.
                 무기억 왜곡(S2, S3)에서는 도달 가능한 하한. ISI 는 모르므로 S4 에서는 하한이 아니다.
  mlsd         : ISI 까지 아는 최대우도 열 검출(Viterbi). S4 의 하한.                ← S4 에서만
"""
import os
import sys
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modulation import make_modulation
from channel import STAGES, Channel
from modulation import Q
from softmax_gd import SoftmaxGD
from mlp import MLPDemod
from cnn import CNNDemod

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

SEED = 2026


# ======================================================================
# 공통: 심볼 생성 → 채널 → 복조기 입력 특징
# ======================================================================
def transmit(mod, ch, Nsym, EbNo_dB):
    """Nsym 개 심볼을 채널 ch 로 보내고, 복조기 입력 (a0', a1') 을 돌려준다."""
    mod.setData(Nsym)
    mod.setNoise(EbNo_dB)
    a0a1 = np.stack([mod.a0[mod.data], mod.a1[mod.data]], axis=1)   # 송신 심볼 좌표
    mod.encode(ch.tx(a0a1))                                          # 송신측 손상 → 파형
    mod.noise()                                                      # AWGN (PPT noise())
    rx = ch.rx(mod.project())                                        # 투영 (PPT) → 수신측 손상
    return rx, mod.data.copy()


def features(rx, L=1):
    """심볼 윈도우 특징. L = 입력에 넣는 심볼 수 (홀수, 현재 심볼 중심)
       L=1 : (a0', a1')                               2차원  — 무기억
       L=3 : (직전, 현재, 직후) 심볼의 (a0', a1')         6차원  — 앞뒤 한 심볼씩
       L=5 : 앞뒤 두 심볼씩                             10차원
    ISI 가 있으면 r[n+1] 에도 h1·x[n] 이 들어 있어서 '직후' 심볼 관측이 현재 심볼 정보를 담는다."""
    if L == 1:
        return rx
    half = L // 2
    cols = []
    for k in range(-half, half + 1):
        shifted = np.zeros_like(rx)
        if k < 0:
            shifted[-k:] = rx[:k]          # k 칸 뒤의(과거) 관측
        elif k > 0:
            shifted[:-k] = rx[k:]          # k 칸 앞의(미래) 관측
        else:
            shifted = rx
        cols.append(shifted)
    return np.hstack(cols)


def demod_specs(stage_key):
    """단계별로 비교할 복조기 목록 (label, kind, L)"""
    specs = [("fixed", "fixed", 1),
             ("softmax-2D", "softmax", 1),
             ("mlp-2D", "mlp", 1)]
    if stage_key == "S4":
        specs += [("softmax-6D", "softmax", 3),
                  ("mlp-6D", "mlp", 3)]
    return specs


def make_demod(kind, n_classes, epochs_scale=1.0):
    if kind == "softmax":
        return SoftmaxGD(n_classes, learning_rate=2.0, epochs=int(800 * epochs_scale), seed=SEED)
    if kind == "mlp":
        return MLPDemod(n_classes, n_hidden=128, epochs=max(3, int(30 * epochs_scale)), seed=SEED)
    raise ValueError(kind)


def genie_decide(mod, ch, rx):
    """'채널을 완전히 아는' 최대우도(ML) 판정 = 무기억 왜곡에서 도달 가능한 최적(하한).
    ① 공칭 심볼점을 채널(ISI 제외)에 통과시켜 왜곡된 중심점을 구하고,
    ② IQ 불균형이 잡음도 같이 변형시키므로(원형 → 타원) 그 선형변환 M 을 되돌린(whitening) 좌표에서
       최근접 판정한다. (M 을 무시하고 유클리드 거리로 판정하면 이론치보다 나빠진다 — 실험 중 확인)
    ISI 가 있는 S4 에서는 ISI 를 무시한 판정이라 하한이 아니라 '성상도·잡음만 알아서는 부족하다'는 비교선."""
    pts = np.stack([mod.a0, mod.a1], axis=1)
    ch0 = Channel(phase_deg=ch.phase_deg, iq_gain=ch.iq_gain, iq_phase_deg=ch.iq_phase_deg,
                  rapp_Asat=ch.rapp_Asat, rapp_p=ch.rapp_p, isi_h1=0.0)
    centers = ch0.rx(ch0.tx(pts))
    # IQ 불균형의 선형변환  [a0'', a1''] = M [a0', a1'],   M = [[1, 0], [g sinφ, g cosφ]]
    ph = np.deg2rad(ch.iq_phase_deg)
    M = np.array([[1.0, 0.0],
                  [ch.iq_gain * np.sin(ph), ch.iq_gain * np.cos(ph)]])
    Minv = np.linalg.inv(M)
    rx_w = rx @ Minv.T                   # 잡음이 다시 원형이 되는 좌표
    centers_w = centers @ Minv.T
    d2 = ((rx_w[:, None, :] - centers_w[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(d2, axis=1)


def mlsd_decide(mod, ch, rx, block=200, overlap=30):
    """ISI 까지 포함해 '채널을 완전히 아는' 최대우도 열 검출(MLSD, Viterbi 알고리즘).
    S4 의 진짜 기준선이다: genie_decide 는 ISI 를 모르는 척하므로 S4 에서는 하한이 아니다.

    원리: y[n] = x[n] + h1·x[n-1] 이므로 관측 n 은 (직전 심볼 j, 현재 심볼 k) 쌍으로 결정된다.
      E[j, k] = 잡음이 없을 때 (j, k) 가 만드는 수신점        ← Nsymbols × Nsymbols 표
      가지 비용 = |관측 - E[j, k]|²   (잡음이 원형이 되도록 genie 와 같은 whitening 좌표에서 계산)
    심볼 하나를 따로 판정하지 않고, 비용의 합이 최소가 되는 심볼 '열' 전체를 고른다.
      metric[k] = '현재 심볼이 k 로 끝나는 경로' 중 최소 누적 비용
      metric_new[k] = min_j ( metric[j] + 비용[j, k] ),  그때의 j 를 back 에 기록 → 끝에서부터 역추적
    PA 비선형은 ISI 앞단(심볼별)이라 x 표에 미리 반영하면 되고, 상태 수는 Nsymbols 그대로다.

    구현: Python 루프를 줄이려고 수신열을 block 심볼씩 잘라 모든 블록을 한꺼번에 처리한다.
    블록 양쪽에 overlap 심볼을 덧붙여 계산하고 그 구간의 판정은 버린다(2-tap 채널에는 30 이면 충분)."""
    pts = np.stack([mod.a0, mod.a1], axis=1)
    K = mod.Nsymbols
    x = Channel.rapp(pts, ch.rapp_Asat, ch.rapp_p) if ch.rapp_Asat is not None else pts   # PA 출력
    ph = np.deg2rad(ch.iq_phase_deg)
    M = np.array([[1.0, 0.0],
                  [ch.iq_gain * np.sin(ph), ch.iq_gain * np.cos(ph)]])
    Minv = np.linalg.inv(M)

    def expected(xy):                       # PA 출력 좌표 → whitening 좌표의 수신점(잡음 없음)
        return Channel.iq_imbalance(Channel.rotate(xy, ch.phase_deg), ch.iq_gain, ch.iq_phase_deg) @ Minv.T

    E = np.stack([expected(x + ch.isi_h1 * x[j]) for j in range(K)])    # (K, K, 2) : [직전 j, 현재 k]
    E0 = expected(x)                                                    # 맨 첫 심볼(직전 심볼 없음)
    rw = rx @ Minv.T

    n = len(rw)
    starts = np.arange(0, n, block)
    pos = starts[:, None] + np.arange(-overlap, block + overlap)[None, :]   # (B, T) 각 블록이 보는 위치
    valid = (pos >= 0) & (pos < n)
    obs = rw[np.clip(pos, 0, n - 1)]                                        # (B, T, 2)
    B, T = pos.shape

    metric = np.zeros((B, K))
    back = np.zeros((T, B, K), dtype=np.int8)
    for t in range(T):
        o = obs[:, t]
        bm = ((o[:, None, None, :] - E[None]) ** 2).sum(axis=3)             # (B, 직전, 현재)
        first = pos[:, t] == 0                                              # 전체 열의 첫 심볼
        if first.any():
            bm[first] = ((o[first][:, None, :] - E0[None]) ** 2).sum(axis=2)[:, None, :]
        bm[~valid[:, t]] = 0.0                                              # 열 바깥 = 정보 없음
        total = metric[:, :, None] + bm
        back[t] = np.argmin(total, axis=1)
        metric = total.min(axis=1)

    path = np.zeros((B, T), dtype=np.int64)                                 # 역추적
    cur = np.argmin(metric, axis=1)
    rows = np.arange(B)
    for t in range(T - 1, -1, -1):
        path[:, t] = cur
        cur = back[t, rows, cur]
    return path[:, overlap:overlap + block].ravel()[:n]


# ======================================================================
# 실험 1: BER vs Eb/No
# ======================================================================
def run_ber_sweep(stage, n_train=20_000, chunk=200_000, min_errors=200,
                  max_symbols=2_000_000, epochs_scale=1.0, log=print):
    mod = make_modulation(stage["mod"], seed=SEED)
    ch = stage["channel"]
    specs = demod_specs(stage["key"])
    use_mlsd = ch.isi_h1 != 0.0          # ISI 가 있는 단계에서만 Viterbi 기준선을 같이 잰다
    out = {"key": stage["key"], "name": stage["name"], "mod": stage["mod"],
           "channel": repr(ch), "EbNo_dB": stage["EbNo_dB"],
           "ber": {label: [] for label, _, _ in specs},
           "genie": [],
           "mlsd": [] if use_mlsd else None,
           "theory": [float(x) for x in mod.theory_ber(stage["EbNo_dB"])],
           "n_train": n_train}

    for EbNo_dB in stage["EbNo_dB"]:
        t0 = time.time()
        # --- 학습(파일럿) : 같은 채널·같은 SNR 에서 n_train 개의 '정답을 아는' 심볼 ---
        rx_tr, y_tr = transmit(mod, ch, n_train, EbNo_dB)
        demods = {}
        for label, kind, L in specs:
            if kind == "fixed":
                demods[label] = None
            else:
                demods[label] = make_demod(kind, mod.Nsymbols, epochs_scale).fit(features(rx_tr, L), y_tr)

        # --- 테스트 : 가장 좋은 복조기(와 MLSD 기준선)도 오류가 min_errors 개 이상 모일 때까지 심볼 추가 ---
        err = {label: 0 for label, _, _ in specs}
        err_genie = 0
        err_mlsd = 0
        bits = 0
        while True:
            rx_te, y_te = transmit(mod, ch, chunk, EbNo_dB)
            for label, kind, L in specs:
                if kind == "fixed":
                    pred = mod.decide(rx_te)
                else:
                    pred = demods[label].predict(features(rx_te, L))
                err[label] += mod.countError(pred)
            err_genie += mod.countError(genie_decide(mod, ch, rx_te))
            if use_mlsd:
                err_mlsd += mod.countError(mlsd_decide(mod, ch, rx_te))
            bits += mod.number_of_bits
            total_sym = bits // mod.Nbits
            fewest = min(list(err.values()) + ([err_mlsd] if use_mlsd else []))
            if fewest >= min_errors or total_sym >= max_symbols:
                break

        for label in err:
            out["ber"][label].append(err[label] / bits)
        out["genie"].append(err_genie / bits)
        if use_mlsd:
            out["mlsd"].append(err_mlsd / bits)
        log(f"  [{stage['key']}] Eb/No={EbNo_dB:>2} dB  bits={bits:>8}  " +
            "  ".join(f"{l}={err[l] / bits:.2e}" for l in err) +
            f"  genie={err_genie / bits:.2e}" + (f"  mlsd={err_mlsd / bits:.2e}" if use_mlsd else "") +
            f"  theory={float(mod.theory_ber(EbNo_dB)):.2e}  ({time.time() - t0:.1f}s)")
    return out


# ======================================================================
# 실험 2: 성상도 + 판정 영역
# ======================================================================
def run_regions(stage, EbNo_dB, n_train=20_000, n_show=4000, grid_n=300, epochs_scale=1.0):
    mod = make_modulation(stage["mod"], seed=SEED)
    ch = stage["channel"]
    rx_tr, y_tr = transmit(mod, ch, n_train, EbNo_dB)
    rx_show, y_show = transmit(mod, ch, n_show, EbNo_dB)

    # 그림 범위: 공칭 심볼점이 아니라 '실제로 수신된 점' 기준으로 잡는다.
    # (공칭점 기준 ±1.7A 로 고정했더니 S2 에서 회전·IQ 이득으로 밀려난 군집이 그림 밖으로 잘렸다)
    R = 1.12 * max(float(np.max(np.abs(np.concatenate([mod.a0, mod.a1])))),
                   float(np.percentile(np.abs(rx_show), 99.9)))
    g = np.linspace(-R, R, grid_n)
    GX, GY = np.meshgrid(g, g)
    grid = np.stack([GX.ravel(), GY.ravel()], axis=1)

    regions = {}
    regions["fixed"] = mod.decide(grid).reshape(GX.shape)
    for label, kind in [("softmax-2D", "softmax"), ("mlp-2D", "mlp")]:
        clf = make_demod(kind, mod.Nsymbols, epochs_scale).fit(rx_tr, y_tr)
        regions[label] = clf.predict(grid).reshape(GX.shape)
    return dict(stage=stage, EbNo_dB=EbNo_dB, rx=rx_show, y=y_show, grid=g, regions=regions,
                points=np.stack([mod.a0, mod.a1], axis=1), Nsymbols=mod.Nsymbols)


# ======================================================================
# 실험 3: 학습 심볼 수 vs BER
# ======================================================================
def run_train_size(stage, EbNo_dB, sizes, kinds, test_sym=400_000, n_rep=7, epochs_scale=1.0, log=print):
    """파일럿 n 개로 학습했을 때의 BER. 같은 n 이라도 '어떤 파일럿이 뽑히느냐'에 따라 결과가 흔들리므로
    파일럿 추첨을 n_rep 번 반복해서 중앙값(ber)과 최소·최대(ber_min, ber_max)를 함께 기록한다.
    (한 번만 뽑으면 곡선이 들쭉날쭉해서 '몇 개면 충분한가'를 말할 수 없다 — 초기 버전의 문제)
    모델 초기값 시드는 고정이라 반복 간 차이는 파일럿 추첨에서만 온다. 테스트 심볼은 모든 반복이 공유."""
    mod = make_modulation(stage["mod"], seed=SEED)
    ch = stage["channel"]
    rx_te, y_te = transmit(mod, ch, test_sym, EbNo_dB)
    out = {"key": stage["key"], "name": stage["name"], "EbNo_dB": EbNo_dB, "sizes": sizes,
           "n_rep": n_rep, "test_sym": test_sym,
           "ber": {}, "ber_min": {}, "ber_max": {}, "ber_all": {}}
    for label, kind, L in kinds:
        x_te = features(rx_te, L)
        allb = []
        for n in sizes:
            reps = []
            for _ in range(n_rep):
                rx_tr, y_tr = transmit(mod, ch, n, EbNo_dB)
                clf = make_demod(kind, mod.Nsymbols, epochs_scale).fit(features(rx_tr, L), y_tr)
                reps.append(mod.countError(clf.predict(x_te), data=y_te) / mod.number_of_bits)
            allb.append(reps)
        a = np.array(allb)                                   # (len(sizes), n_rep)
        out["ber_all"][label] = a.tolist()
        out["ber"][label] = np.median(a, axis=1).tolist()
        out["ber_min"][label] = a.min(axis=1).tolist()
        out["ber_max"][label] = a.max(axis=1).tolist()
        log(f"  [{stage['key']} {label}] median(min~max) of {n_rep}: " +
            "  ".join(f"n={n}:{md:.2e}({lo:.1e}~{hi:.1e})" for n, md, lo, hi in
                      zip(sizes, out["ber"][label], out["ber_min"][label], out["ber_max"][label])))
    out["fixed"] = mod.countError(mod.decide(rx_te), data=y_te) / mod.number_of_bits
    out["genie"] = mod.countError(genie_decide(mod, ch, rx_te), data=y_te) / mod.number_of_bits
    out["theory"] = float(mod.theory_ber(EbNo_dB))
    return out


# ======================================================================
# 실험 4: 학습 곡선
# ======================================================================
def run_learning_curves(EbNo_map, n_train=20_000, epochs_scale=1.0):
    out = {}
    for st in STAGES:
        mod = make_modulation(st["mod"], seed=SEED)
        rx_tr, y_tr = transmit(mod, st["channel"], n_train, EbNo_map[st["key"]])
        L = 3 if st["key"] == "S4" else 1
        sm = make_demod("softmax", mod.Nsymbols, epochs_scale).fit(features(rx_tr, L), y_tr)
        ml = make_demod("mlp", mod.Nsymbols, epochs_scale).fit(features(rx_tr, L), y_tr)
        out[st["key"]] = dict(name=st["name"], softmax=sm.cost_history, mlp=ml.loss_history)
    return out


# ======================================================================
# 실험 5: S4 에서 '기억(윈도우 길이)' 과 '비선형(모델)' 의 기여 분리
# ======================================================================
def mlsd_ber(mod, ch, EbNo_dB, n_sym, chunk=200_000):
    """MLSD(Viterbi) 기준선의 BER. 메모리를 아끼려고 chunk 심볼씩 나눠 보낸다."""
    err = bits = 0
    for _ in range(max(1, n_sym // chunk)):
        rx, _y = transmit(mod, ch, chunk, EbNo_dB)
        err += mod.countError(mlsd_decide(mod, ch, rx))
        bits += mod.number_of_bits
    return err / bits, err


def run_window_ablation(stage, EbNo_dB, Ls=(1, 3, 5), n_train=20_000, test_sym=400_000,
                        epochs_scale=1.0, softmax_epochs_long=20_000, mlsd_sym=2_000_000, log=print):
    """S4 에서 윈도우 길이 L 과 모델(선형 softmax / 비선형 MLP)을 따로 바꿔 본다.
    softmax 는 두 가지 반복 횟수로 학습한다.
      softmax_short : 실험 1 과 같은 설정(800회)
      softmax_mid   : softmax_epochs_long 의 1/5 — 그림에는 안 그리고, 수렴 확인용으로 JSON 에만 남긴다
      softmax       : softmax_epochs_long 회 — '선형 모델의 한계'로 쓰는 값
                      (mid → long 에서 BER 이 거의 안 변하면 수렴한 것으로 본다)
    둘을 같이 두는 이유: 입력 차원이 커지면(L=5) 800회로는 경사하강법이 덜 수렴해서,
    '선형이라 못 푸는 것'과 '덜 학습된 것'이 섞인다. MLP 의 개선율은 수렴한 softmax 와 비교해야 공정하다."""
    mod = make_modulation(stage["mod"], seed=SEED)
    ch = stage["channel"]
    rx_tr, y_tr = transmit(mod, ch, n_train, EbNo_dB)
    rx_te, y_te = transmit(mod, ch, test_sym, EbNo_dB)
    ep_short = int(800 * epochs_scale)
    ep_mid = softmax_epochs_long // 5
    out = {"key": stage["key"], "name": stage["name"], "EbNo_dB": EbNo_dB, "Ls": list(Ls),
           "softmax_epochs": [ep_short, softmax_epochs_long], "softmax_epochs_mid": ep_mid,
           "ber": {"softmax_short": [], "softmax_mid": [], "softmax": [], "mlp": []},
           "softmax_final_cost": {"softmax_short": [], "softmax_mid": [], "softmax": []},
           "fixed": mod.countError(mod.decide(rx_te), data=y_te) / mod.number_of_bits}

    def ber_of(clf, L):
        return mod.countError(clf.predict(features(rx_te, L)), data=y_te) / mod.number_of_bits

    for L in Ls:
        for key, ep in [("softmax_short", ep_short), ("softmax_mid", ep_mid), ("softmax", softmax_epochs_long)]:
            clf = SoftmaxGD(mod.Nsymbols, learning_rate=2.0, epochs=ep, seed=SEED).fit(features(rx_tr, L), y_tr)
            b = ber_of(clf, L)
            out["ber"][key].append(b)
            out["softmax_final_cost"][key].append(clf.cost_history[-1])
            log(f"  [{stage['key']} softmax L={L} ({2 * L}D) {ep:>5} iters] cost={clf.cost_history[-1]:.4f}  BER={b:.3e}")
    for L in Ls:
        b = ber_of(make_demod("mlp", mod.Nsymbols, epochs_scale).fit(features(rx_tr, L), y_tr), L)
        out["ber"]["mlp"].append(b)
        log(f"  [{stage['key']} mlp L={L} ({2 * L}D)] BER={b:.3e}")
    out["mlsd"], out["mlsd_errors"] = mlsd_ber(mod, ch, EbNo_dB, mlsd_sym)
    log(f"  [{stage['key']} MLSD (Viterbi, knows channel)] BER={out['mlsd']:.3e}  ({out['mlsd_errors']} errors)")
    return out


# ======================================================================
# 실험 6: 위상 오프셋 스윕 — 고정 판정은 몇 도까지 버티는가
# ======================================================================
def theory_fixed_ber_phase(theta_deg, EbNo_dB):
    """위상 오프셋 θ 가 있는 QPSK 를 고정 판정으로 복조했을 때의 이론 BER.

    유도 (심볼 (A, A) 하나만 보면 된다 — 나머지 셋은 대칭)
      1) θ 만큼 회전하면 좌표는 ( A(cosθ - sinθ),  A(cosθ + sinθ) )
      2) 고정 판정의 경계는 두 축이다. 회전된 점에서 세로축까지의 거리 = A(cosθ - sinθ),
         가로축까지의 거리 = A(cosθ + sinθ).  θ 가 커지면 앞의 것이 0 으로 줄어든다.
      3) 한 축 방향 잡음은 표준편차 σ = sqrt(No/2) 인 가우시안 → 거리 d 인 경계를 넘을 확률 = Q(d/σ).
         QPSK 는 Eb = A² 이므로 A/σ = sqrt(2 Eb/No).
      4) 축 하나를 넘으면 비트 하나가 틀린다(Gray 배치). 비트가 2개이므로 BER 은 두 확률의 평균.
         BER = ½ [ Q( sqrt(2Eb/No)(cosθ - sinθ) ) + Q( sqrt(2Eb/No)(cosθ + sinθ) ) ]
      검산: θ = 0 이면 Q(sqrt(2Eb/No)).  θ = 45° 이면 한 축 위에 놓여 그 비트가 반반 → BER ≈ 0.25."""
    k = np.sqrt(2.0 * 10.0 ** (EbNo_dB / 10.0))
    th = np.deg2rad(theta_deg)
    return 0.5 * (Q(k * (np.cos(th) - np.sin(th))) + Q(k * (np.cos(th) + np.sin(th))))


def run_phase_sweep(thetas, EbNo_dB=8.0, n_train=20_000, chunk=400_000, n_chunks=5, epochs_scale=1.0, log=print):
    """QPSK 에 위상 오프셋만 준 채널에서 θ 를 바꿔 가며 고정 판정과 소프트맥스 회귀의 BER 을 잰다.
    실험 1 의 S2 는 25° 한 점만 봤다. 여기서는 '몇 도부터 깨지는가'와 '이론식으로 설명되는가'를 본다."""
    mod = make_modulation("QPSK", seed=SEED)
    out = {"theta_deg": list(thetas), "EbNo_dB": EbNo_dB, "test_sym": chunk * n_chunks,
           "fixed": [], "softmax": [], "theory_fixed": []}
    for theta in thetas:
        ch = Channel(phase_deg=theta)
        rx_tr, y_tr = transmit(mod, ch, n_train, EbNo_dB)                 # 파일럿으로 학습
        clf = make_demod("softmax", mod.Nsymbols, epochs_scale).fit(rx_tr, y_tr)
        err_fixed = err_soft = bits = 0
        for _ in range(n_chunks):                                         # 테스트는 새 심볼로, 나눠서
            rx_te, _y = transmit(mod, ch, chunk, EbNo_dB)
            err_fixed += mod.countError(mod.decide(rx_te))
            err_soft += mod.countError(clf.predict(rx_te))
            bits += mod.number_of_bits
        out["fixed"].append(err_fixed / bits)
        out["softmax"].append(err_soft / bits)
        out["theory_fixed"].append(float(theory_fixed_ber_phase(theta, EbNo_dB)))
        log(f"  [phase θ={theta:>2}°] fixed={err_fixed / bits:.3e} (theory {out['theory_fixed'][-1]:.3e})  "
            f"softmax={err_soft / bits:.3e}")
    out["theory_no_offset"] = float(theory_fixed_ber_phase(0.0, EbNo_dB))
    return out


# ======================================================================
# 실험 7: S4 에서 '보는 범위'를 넓히면 — 윈도우 MLP vs 1D CNN
# ======================================================================
def run_receptive_field(stage, EbNo_dB, mlp_windows=(1, 3, 5, 9, 13), cnn_layers=(1, 2, 3), n_train=20_000,
                        test_sym=400_000, epochs_scale=1.0, mlsd_sym=2_000_000, log=print):
    """한 심볼을 판정할 때 이웃을 몇 개까지 보느냐(보는 범위)를 넓혀 가며 두 모델을 비교한다.
      윈도우 MLP : 이웃 L 개의 수신점을 잘라 붙여 입력 (실험 5 의 연장, L 을 13 까지)
      1D CNN     : 커널 5 인 합성곱 층을 1·2·3 개 쌓는다 → 보는 범위 5·9·13 심볼 (cnn.py)
    데이터와 난수 순서는 실험 5 와 같아서 MLP 의 L=1,3,5 값과 MLSD 값은 실험 5 와 일치한다."""
    mod = make_modulation(stage["mod"], seed=SEED)
    ch = stage["channel"]
    rx_tr, y_tr = transmit(mod, ch, n_train, EbNo_dB)
    rx_te, y_te = transmit(mod, ch, test_sym, EbNo_dB)

    def ber_of(pred):
        return mod.countError(pred, data=y_te) / mod.number_of_bits

    out = {"key": stage["key"], "name": stage["name"], "EbNo_dB": EbNo_dB,
           "mlp_windows": list(mlp_windows), "cnn_layers": list(cnn_layers), "cnn_fields": [],
           "ber": {"mlp": [], "cnn": []}, "fixed": ber_of(mod.decide(rx_te))}
    for L in mlp_windows:
        clf = make_demod("mlp", mod.Nsymbols, epochs_scale).fit(features(rx_tr, L), y_tr)
        out["ber"]["mlp"].append(ber_of(clf.predict(features(rx_te, L))))
        log(f"  [{stage['key']} mlp window {L:>2} symbols] BER={out['ber']['mlp'][-1]:.3e}")
    for n_layers in cnn_layers:
        cnn = CNNDemod(mod.Nsymbols, n_layers=n_layers, steps=int(3000 * epochs_scale), seed=SEED).fit(rx_tr, y_tr)
        out["cnn_fields"].append(cnn.receptive_field)
        out["ber"]["cnn"].append(ber_of(cnn.predict(rx_te)))
        log(f"  [{stage['key']} cnn {n_layers} conv layers = {cnn.receptive_field:>2} symbols] BER={out['ber']['cnn'][-1]:.3e}")
    out["mlsd"], out["mlsd_errors"] = mlsd_ber(mod, ch, EbNo_dB, mlsd_sym)
    log(f"  [{stage['key']} MLSD (Viterbi, knows channel)] BER={out['mlsd']:.3e}")
    return out


# ======================================================================
# 그래프
# ======================================================================
def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    # 한글 폰트: 있는 것 중 첫 번째 사용 (Windows: Malgun Gothic, mac: AppleGothic, Linux: Noto/Nanum)
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
        if name in available:
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120
    return plt


STYLE = {
    "fixed":      dict(color="#444444", marker="s", ls="-"),
    "softmax-2D": dict(color="#1f77b4", marker="o", ls="-"),
    "mlp-2D":     dict(color="#d62728", marker="^", ls="-"),
    "softmax-6D": dict(color="#1f77b4", marker="o", ls="--", mfc="none"),
    "mlp-6D":     dict(color="#d62728", marker="^", ls="--", mfc="none"),
}


def plot_ber(results, path):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, res in zip(axes.ravel(), results):
        x = res["EbNo_dB"]
        ax.semilogy(x, res["theory"], "k:", lw=1.5, label=f"theory ({res['mod']}, AWGN only)")
        for label, bers in res["ber"].items():
            b = np.array(bers, dtype=float)
            b[b == 0] = np.nan                       # 오류 0개 = 측정 한계 아래 → 표시 생략
            ax.semilogy(x, b, lw=1.6, ms=6, label=label, **STYLE[label])
        if res["key"] != "S1":
            g = np.array(res["genie"], dtype=float)
            g[g == 0] = np.nan
            has_isi = res.get("mlsd") is not None
            ax.semilogy(x, g, color="#2ca02c", ls=(0, (6, 3)), lw=2.2 if has_isi else 1.4, zorder=5,
                        label="genie, symbol-by-symbol (ignores ISI)" if has_isi
                        else "genie (ML detector, knows channel)")
            if has_isi:
                m = np.array(res["mlsd"], dtype=float)
                m[m == 0] = np.nan
                ax.semilogy(x, m, color="#9467bd", marker="D", ms=5, ls="-.", lw=1.6, zorder=5,
                            label="MLSD (Viterbi, knows channel incl. ISI)")
        ax.set_title(res["name"] + "\n" + res["channel"], fontsize=10)
        ax.set_xlabel("Eb/No [dB]")
        ax.set_ylabel("BER")
        ax.set_ylim(1e-5, 1)
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8, loc="lower left")
    fig.suptitle("실험 1. BER vs Eb/No — 고정 임계값 vs 학습 기반 복조기 (각 점은 최소 200개 오류 또는 200만 심볼)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_regions(region_results, path):
    plt = setup_matplotlib()
    from matplotlib.colors import ListedColormap
    n = len(region_results)
    fig, axes = plt.subplots(n, 4, figsize=(16, 3.9 * n))
    for row, rr in zip(axes, region_results):
        K = rr["Nsymbols"]
        base = plt.get_cmap("tab10" if K <= 10 else "tab20")
        cmap = ListedColormap([base(i) for i in range(K)])
        g = rr["grid"]
        # 0열: 수신 성상도 (정답 심볼별 색) + 원래 심볼점
        ax = row[0]
        ax.scatter(rr["rx"][:, 0], rr["rx"][:, 1], c=rr["y"], cmap=cmap, s=3, alpha=0.6, vmin=0, vmax=K - 1)
        ax.scatter(rr["points"][:, 0], rr["points"][:, 1], c="k", marker="x", s=40, label="nominal symbol")
        ax.set_title(f"{rr['stage']['key']} received (a0', a1') @ {rr['EbNo_dB']} dB", fontsize=10)
        ax.legend(fontsize=7, loc="upper right")
        # 1~3열: 판정 영역
        for ax, label in zip(row[1:], ["fixed", "softmax-2D", "mlp-2D"]):
            ax.imshow(rr["regions"][label], origin="lower", extent=[g[0], g[-1], g[0], g[-1]],
                      cmap=cmap, vmin=0, vmax=K - 1, alpha=0.45, interpolation="nearest")
            ax.scatter(rr["rx"][:, 0], rr["rx"][:, 1], c=rr["y"], cmap=cmap, s=2, alpha=0.5, vmin=0, vmax=K - 1)
            ax.set_title(f"{label} decision regions", fontsize=10)
        for ax in row:
            ax.set_xlim(g[0], g[-1])
            ax.set_ylim(g[0], g[-1])
            ax.set_aspect("equal")
            ax.set_xlabel("a0'")
            ax.set_ylabel("a1'")
            ax.grid(True, alpha=0.2)
    fig.suptitle("실험 2. 수신 성상도와 복조기별 판정 영역 (색 = 그 영역에서 판정되는 심볼)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_train_size(ts_results, path):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, len(ts_results), figsize=(6.5 * len(ts_results), 4.8))
    axes = np.atleast_1d(axes)
    for ax, res in zip(axes, ts_results):
        for label, bers in res["ber"].items():
            st = STYLE[label]
            ax.loglog(res["sizes"], bers, lw=1.6, ms=6, label=f"{label} (median)", **st)
            ax.fill_between(res["sizes"], res["ber_min"][label], res["ber_max"][label],
                            color=st["color"], alpha=0.15, lw=0)
        lo = min(min(v) for v in res["ber_min"].values())
        ylo, yhi = min(lo, res["genie"]) / 2, max(res["fixed"] * 3, 0.5)
        ax.axhline(res["fixed"], color="#444444", ls="-.", lw=1.2, label="fixed (no training)")
        ax.axhline(res["genie"], color="#2ca02c", ls="-.", lw=1.2,
                   label="genie, symbol-by-symbol" + (" (ignores ISI)" if res["key"] == "S4" else " (optimum)"))
        if res["theory"] > ylo:                       # 그림 범위 밖이면 범례만 차지하므로 생략
            ax.axhline(res["theory"], color="k", ls=":", lw=1.2, label="theory (AWGN only)")
        ax.set_title(f"{res['name']} @ {res['EbNo_dB']} dB", fontsize=10)
        ax.set_ylim(ylo, yhi)
        ax.set_xlabel("training data 심볼 수")
        ax.set_ylabel("BER")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    n_rep = ts_results[0]["n_rep"]
    fig.suptitle(f"실험 3. training data 수에 따른 BER — 추첨 {n_rep}회 반복 (선 = 중앙값, 띠 = 최소~최대)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curves(lc, path):
    plt = setup_matplotlib()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for key, d in lc.items():
        axes[0].plot(d["softmax"], label=key)
        axes[1].plot(np.arange(1, len(d["mlp"]) + 1), d["mlp"], marker="o", ms=3, label=key)
    axes[0].set_title("softmax 회귀 — 경사하강법 cost (cross-entropy) vs 반복", fontsize=10)
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("cost")
    axes[0].set_yscale("log")
    axes[1].set_title("MLP — 학습 loss vs epoch", fontsize=10)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("loss")
    axes[1].set_yscale("log")
    for ax in axes:
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("실험 4. 학습 곡선 (7주차 PPT 'cost graph' 와 같은 형식)", fontsize=12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_window_ablation(wa, path):
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(10.8, 5.0))
    xs = np.arange(len(wa["Ls"]))
    w = 0.27
    ep_s, ep_l = wa["softmax_epochs"]
    bars = [("softmax_short", -w, dict(color="#aec7e8", hatch="//", edgecolor="#1f77b4"),
             f"softmax 회귀, {ep_s:,}회 (실험 1 설정)"),
            ("softmax", 0.0, dict(color="#1f77b4"), f"softmax 회귀, {ep_l:,}회 (수렴 = 선형의 한계)"),
            ("mlp", w, dict(color="#d62728"), "MLP (비선형)")]
    for key, dx, style, label in bars:
        ax.bar(xs + dx, wa["ber"][key], w, label=label, **style)
        for i, b in enumerate(wa["ber"][key]):
            ax.text(i + dx, b * 1.12, f"{b:.2e}", ha="center", fontsize=7.5)
    ax.axhline(wa["fixed"], color="#444444", ls="-.", lw=1.2, label=f"fixed = {wa['fixed']:.2e}")
    ax.axhline(wa["mlsd"], color="#9467bd", ls="--", lw=1.4,
               label=f"MLSD (Viterbi, 채널을 완전히 앎) = {wa['mlsd']:.1e}")
    ax.set_yscale("log")
    ax.set_ylim(wa["mlsd"] / 3, 1.0)
    ax.set_xticks(xs)
    ax.set_xticklabels([{1: "1개\n(지금만)", 3: "3개\n(앞뒤 1개씩)", 5: "5개\n(앞뒤 2개씩)"}.get(L, f"{L}개") for L in wa["Ls"]])
    ax.set_xlabel("함께 보여 준 수신 신호 수")
    ax.set_ylabel("BER")
    ax.set_title(f"실험 5. {wa['name']} @ {wa['EbNo_dB']} dB — 입력 신호 수 vs 모델", fontsize=10)
    ax.grid(True, which="both", axis="y", alpha=0.3)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))    # 막대를 가리지 않게 그림 밖에
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_phase_sweep(res, path):
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    x = res["theta_deg"]
    ax.semilogy(x, res["theory_fixed"], "k:", lw=1.6, label="fixed 이론식 (유도)")
    ax.semilogy(x, res["fixed"], color="#444444", marker="s", ls="none", ms=6, label="fixed (측정)")
    ax.semilogy(x, res["softmax"], color="#1f77b4", marker="o", lw=1.6, ms=6, label="softmax 회귀 (측정)")
    ax.axhline(res["theory_no_offset"], color="#2ca02c", ls="-.", lw=1.2, label="위상 오프셋이 없을 때의 이론 BER")
    ax.set_xlabel("위상 오프셋 θ [deg]")
    ax.set_ylabel("BER")
    ax.set_title(f"실험 6. 위상 오프셋에 따른 BER (QPSK, Eb/No = {res['EbNo_dB']:g} dB)", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_receptive_field(res, path):
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.semilogy(res["mlp_windows"], res["ber"]["mlp"], color="#d62728", marker="^", lw=1.6, ms=7,
                label="MLP (앞뒤 신호를 붙여 입력)")
    ax.semilogy(res["cnn_fields"], res["ber"]["cnn"], color="#ff7f0e", marker="D", lw=1.6, ms=6,
                label="1D CNN (커널 5 합성곱 1·2·3층)")
    ax.axhline(res["fixed"], color="#444444", ls="-.", lw=1.2, label=f"fixed = {res['fixed']:.2e}")
    ax.axhline(res["mlsd"], color="#9467bd", ls="--", lw=1.4, label=f"MLSD (Viterbi, 채널을 완전히 앎) = {res['mlsd']:.1e}")
    ax.set_xticks(res["mlp_windows"])
    ax.set_ylim(res["mlsd"] / 3, 1.0)
    ax.set_xlabel("함께 보는 수신 신호 수")
    ax.set_ylabel("BER")
    ax.set_title(f"실험 7. {res['name']} @ {res['EbNo_dB']} dB — 함께 보는 신호를 늘리면", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def write_table(results, path):
    import csv
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["stage", "channel", "EbNo_dB", "theory", "genie", "mlsd"] + list(STYLE.keys()))
        for res in results:
            for i, e in enumerate(res["EbNo_dB"]):
                row = [res["key"], res["channel"], e, f"{res['theory'][i]:.3e}", f"{res['genie'][i]:.3e}",
                       f"{res['mlsd'][i]:.3e}" if res.get("mlsd") is not None else ""]
                for label in STYLE:
                    row.append(f"{res['ber'][label][i]:.3e}" if label in res["ber"] else "")
                w.writerow(row)


# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="빠른 확인용 (정밀도 낮음)")
    ap.add_argument("--only", default="", help="실행할 실험 번호들, 예: 12 또는 134 (기본 전체)")
    args = ap.parse_args()
    quick = args.quick
    only = args.only or "1234567"
    es = 0.4 if quick else 1.0                     # epochs scale
    t_all = time.time()

    if "1" in only:
        print("=== 실험 1: BER vs Eb/No ===")
        results = []
        for st in STAGES:
            if quick:
                st = dict(st, EbNo_dB=st["EbNo_dB"][::2])
            results.append(run_ber_sweep(st, n_train=20_000,
                                         chunk=100_000 if quick else 200_000,
                                         min_errors=50 if quick else 200,
                                         max_symbols=300_000 if quick else 2_000_000,
                                         epochs_scale=es))
        with open(os.path.join(RESULTS, "ber_results.json"), "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=1)
        write_table(results, os.path.join(RESULTS, "ber_table.csv"))
        plot_ber(results, os.path.join(RESULTS, "fig1_ber_vs_ebno.png"))

    EbNo_map = {"S1": 8, "S2": 8, "S3": 12, "S4": 14}
    if "2" in only:
        print("=== 실험 2: 성상도 + 판정 영역 ===")
        rr = [run_regions(st, EbNo_map[st["key"]], grid_n=150 if quick else 300, epochs_scale=es) for st in STAGES]
        plot_regions(rr, os.path.join(RESULTS, "fig2_constellation_regions.png"))

    if "3" in only:
        print("=== 실험 3: 학습 심볼 수 vs BER ===")
        sizes = [50, 100, 200, 500, 1000, 2000, 5000, 20000]
        if quick:
            sizes = [50, 200, 1000, 5000]
        n_rep = 3 if quick else 7                  # 파일럿 추첨 반복 횟수
        ts = [
            # S2 는 BER 이 2e-4 수준이라 테스트 심볼을 100만 개로 (오류 ~400개)
            run_train_size(STAGES[1], 8, sizes, [("softmax-2D", "softmax", 1), ("mlp-2D", "mlp", 1)],
                           test_sym=200_000 if quick else 1_000_000, n_rep=n_rep, epochs_scale=es),
            run_train_size(STAGES[3], 14, sizes, [("softmax-6D", "softmax", 3), ("mlp-6D", "mlp", 3)],
                           test_sym=100_000 if quick else 400_000, n_rep=n_rep, epochs_scale=es),
        ]
        with open(os.path.join(RESULTS, "train_size_results.json"), "w", encoding="utf-8") as f:
            json.dump(ts, f, ensure_ascii=False, indent=1)
        plot_train_size(ts, os.path.join(RESULTS, "fig3_train_size_vs_ber.png"))

    if "4" in only:
        print("=== 실험 4: 학습 곡선 ===")
        lc = run_learning_curves(EbNo_map, epochs_scale=es)
        plot_learning_curves(lc, os.path.join(RESULTS, "fig4_learning_curves.png"))

    if "5" in only:
        print("=== 실험 5: 윈도우 길이 × 모델 (S4) ===")
        wa = run_window_ablation(STAGES[3], 14, Ls=(1, 3, 5),
                                 test_sym=100_000 if quick else 400_000, epochs_scale=es,
                                 softmax_epochs_long=4_000 if quick else 20_000,
                                 mlsd_sym=400_000 if quick else 2_000_000)
        with open(os.path.join(RESULTS, "window_ablation.json"), "w", encoding="utf-8") as f:
            json.dump(wa, f, ensure_ascii=False, indent=1)
        plot_window_ablation(wa, os.path.join(RESULTS, "fig5_window_ablation.png"))

    if "6" in only:
        print("=== 실험 6: 위상 오프셋 스윕 (QPSK) ===")
        ps = run_phase_sweep([0, 5, 10, 15, 20, 25, 30, 35, 40, 45], EbNo_dB=8.0,
                             n_chunks=1 if quick else 5, epochs_scale=es)
        with open(os.path.join(RESULTS, "phase_sweep.json"), "w", encoding="utf-8") as f:
            json.dump(ps, f, ensure_ascii=False, indent=1)
        plot_phase_sweep(ps, os.path.join(RESULTS, "fig6_phase_sweep.png"))

    if "7" in only:
        print("=== 실험 7: 보는 범위 × 모델 (S4, MLP vs CNN) ===")
        rf = run_receptive_field(STAGES[3], 14, test_sym=100_000 if quick else 400_000, epochs_scale=es,
                                 mlsd_sym=400_000 if quick else 2_000_000)
        with open(os.path.join(RESULTS, "receptive_field.json"), "w", encoding="utf-8") as f:
            json.dump(rf, f, ensure_ascii=False, indent=1)
        plot_receptive_field(rf, os.path.join(RESULTS, "fig7_receptive_field.png"))

    print(f"완료. 총 {time.time() - t_all:.0f}s. 결과: {RESULTS}")


if __name__ == "__main__":
    main()
