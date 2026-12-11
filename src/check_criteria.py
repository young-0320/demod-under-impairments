"""
check_criteria.py — 계획서 5번 '성공 기준'을 results/ 의 수치로 판정한다.

실행:  python src/check_criteria.py      (experiments.py, demo.py 를 먼저 돌린 뒤)
출력:  화면 + results/criteria_check.txt

'곡선이 몇 dB 이내로 일치'의 계산법
  측정점 (Eb/No, BER) 에서 수평으로 움직여 기준 곡선과 만나는 지점까지의 거리 [dB].
  기준 곡선은 log10(BER) 을 Eb/No 에 대해 선형 보간한다.
  값이 +0.1 이면 '같은 BER 을 얻는 데 기준보다 0.1 dB 더 필요하다'는 뜻이다.
"""
import os
import re
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modulation import Q

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")


def gap_dB(EbNo_dB, ber, ref_x, ref_y):
    """측정점이 기준 곡선(ref_x, ref_y)보다 몇 dB 오른쪽에 있는가"""
    log_ref = np.log10(ref_y)                       # Eb/No 가 커질수록 감소
    return EbNo_dB - np.interp(np.log10(ber), log_ref[::-1], np.asarray(ref_x, dtype=float)[::-1])


def demo_errors(path):
    """demo_output.txt 에서 {단계: {복조기: 오류 비트 수}} 를 읽는다"""
    out, stage = {}, None
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            m = re.match(r"(S\d):", line)
            if m:
                stage = m.group(1)
                out[stage] = {}
            m = re.match(r"\s+(\S+)\s+bit errors\s+(\d+)/", line)
            if m and stage:
                out[stage][m.group(1)] = int(m.group(2))
    return out


def main():
    with open(os.path.join(RESULTS, "ber_results.json"), encoding="utf-8") as f:
        ber = {r["key"]: r for r in json.load(f)}
    rows = []

    # 1) S1: 고정 판정 vs 이론 곡선 (0~8 dB)
    r = ber["S1"]
    fine = np.linspace(-2, 14, 3201)
    theory = Q(np.sqrt(2 * 10 ** (fine / 10)))
    g1 = max(abs(gap_dB(e, b, fine, theory)) for e, b in zip(r["EbNo_dB"], r["ber"]["fixed"]) if e <= 8)
    rows.append(("시뮬레이션 검증", "S1 6강 방식이 이론 곡선과 0.3 dB 이내",
                 f"최대 {g1:.2f} dB (Eb/No 0~8 dB)", g1 <= 0.3))

    # 2) S2, S3: 고정 판정의 바닥
    floors = {k: min(ber[k]["ber"]["fixed"]) for k in ("S2", "S3")}
    rows.append(("6강 방식의 한계", "S2·S3 6강 방식 BER 이 1% 아래로 내려가지 않음",
                 "최솟값 " + ", ".join(f"{k} {v:.1%}" for k, v in floors.items()), min(floors.values()) > 0.01))

    # 3) S2, S3: 학습 복조기 vs genie (genie BER >= 1e-4 구간)
    gaps = {}
    for k in ("S2", "S3"):
        r = ber[k]
        gx = np.array(r["EbNo_dB"], dtype=float)
        fx = np.linspace(gx[0], gx[-1], 2001)
        fy = 10 ** np.interp(fx, gx, np.log10(r["genie"]))
        for label in ("softmax-2D", "mlp-2D"):
            gaps[f"{k} {label}"] = max(gap_dB(e, b, fx, fy)
                                       for e, b, g in zip(r["EbNo_dB"], r["ber"][label], r["genie"]) if g >= 1e-4)
    rows.append(("회전·눌림 손상 복구", "S2·S3 학습 복조기가 최적 수신기(genie)와 0.5 dB 이내",
                 "최대 " + ", ".join(f"{k} {v:+.2f}" for k, v in gaps.items()) + " dB", max(gaps.values()) <= 0.5))

    # 4) S4 @ 14 dB: 윈도우(L=3) 복조기 vs 고정 판정
    r = ber["S4"]
    i = r["EbNo_dB"].index(14)
    fixed, sm6, mlp6, mlsd = r["ber"]["fixed"][i], r["ber"]["softmax-6D"][i], r["ber"]["mlp-6D"][i], r["mlsd"][i]
    rows.append(("ISI 대응", "S4 14 dB 에서 앞뒤 신호 3개를 본 복조기 BER 이 6강 방식의 1/2 이하",
                 f"fixed {fixed:.2e} → softmax-6D {sm6:.2e} (1/{fixed / sm6:.1f}), mlp-6D {mlp6:.2e} (1/{fixed / mlp6:.1f}); "
                 f"Viterbi 기준선 {mlsd:.1e}", max(sm6, mlp6) <= fixed / 2))

    # 5) 데모: 학습 복조기 오류 비트 수 vs 고정 판정
    d = demo_errors(os.path.join(RESULTS, "demo_output.txt"))
    ok = all(max(d[k]["softmax-2D"], d[k]["mlp-2D"]) <= d[k]["fixed"] / 10 for k in ("S2", "S3"))
    rows.append(("데모", "S2·S3 학습 복조기 오류 비트가 6강 방식의 1/10 이하",
                 ", ".join(f"{k} fixed {d[k]['fixed']} → softmax {d[k]['softmax-2D']}, mlp {d[k]['mlp-2D']}" for k in ("S2", "S3"))
                 + " (776비트 중)", ok))

    # 6) 실험 6: 위상 스윕에서 고정 판정 측정값 vs 유도한 이론식
    with open(os.path.join(RESULTS, "phase_sweep.json"), encoding="utf-8") as f:
        ps = json.load(f)
    dev = max(abs(m / t - 1) for m, t in zip(ps["fixed"], ps["theory_fixed"]))
    rows.append(("이론식 검증", "위상 0~45° 에서 6강 방식 측정 BER 이 유도한 이론식과 15% 이내",
                 f"최대 편차 {dev:.1%} (각도 {len(ps['fixed'])}개, 각 {ps['test_sym']:,}심볼)", dev <= 0.15))

    lines = [f"[{'달성' if ok else '미달'}] {what}: {crit}\n        측정: {res}" for what, crit, res, ok in rows]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(RESULTS, "criteria_check.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    with open(os.path.join(RESULTS, "criteria_check.json"), "w", encoding="utf-8") as f:
        json.dump([dict(what=w, crit=c, result=r_, ok=bool(o)) for w, c, r_, o in rows], f, ensure_ascii=False, indent=1)
    return all(o for *_, o in rows)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
