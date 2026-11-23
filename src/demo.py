"""
demo.py — 발표용 실행 데모: 텍스트 메시지를 QPSK/16QAM 으로 보내고 복조기 3종으로 복원해 비교

흐름
  data/message.txt (텍스트) → UTF-8 바이트 → 비트열 → Nbits 씩 묶어 심볼 번호
  → 채널 단계(S1~S4) 통과 → fixed / softmax / MLP 복조 → 비트열 → 텍스트 복원
  학습 기반 복조기는 같은 채널·SNR 에서 보낸 파일럿 심볼(정답 아는 심볼) 20,000 개로 먼저 학습한다.

실행:  python src/demo.py                 (모든 단계)  → 화면 + results/demo_output.txt
       python src/demo.py --stage S3 --EbNo 12            → 화면만 (저장하려면 --out 경로)
전체 실행 결과(demo_output.txt)를 일부 단계만 돌린 결과가 덮어쓰지 않도록,
파일 저장은 기본 설정 전체 실행일 때만 자동으로 한다.
"""
import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modulation import make_modulation
from channel import STAGES, get_stage
from experiments import transmit, features, make_demod, demod_specs, SEED

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_EBNO = {"S1": 6, "S2": 6, "S3": 12, "S4": 14}


def text_to_symbols(text, Nbits):
    """텍스트 → 바이트 → 비트 → Nbits 씩 묶은 심볼 번호 배열"""
    byte = np.frombuffer(text.encode("utf-8"), dtype=np.uint8)
    bits = np.unpackbits(byte)                              # MSB 먼저
    pad = (-len(bits)) % Nbits
    bits = np.concatenate([bits, np.zeros(pad, dtype=np.uint8)])
    groups = bits.reshape(-1, Nbits)
    weights = 2 ** np.arange(Nbits - 1, -1, -1)
    return groups @ weights, len(byte)


def symbols_to_text(symbols, Nbits, n_bytes):
    """심볼 번호 → 비트 → 바이트 → 텍스트 (깨진 바이트는 � 로 표시)"""
    bits = ((symbols[:, None] >> np.arange(Nbits - 1, -1, -1)) & 1).astype(np.uint8).ravel()
    byte = np.packbits(bits[: n_bytes * 8])
    return byte.tobytes().decode("utf-8", errors="replace")


def run_demo(stage, EbNo_dB, text, log):
    mod = make_modulation(stage["mod"], seed=SEED)
    ch = stage["channel"]
    specs = demod_specs(stage["key"])

    log(f"\n{'=' * 78}\n{stage['name']}   channel: {ch}   Eb/No = {EbNo_dB} dB")
    log(f"{'=' * 78}")

    # 1) 파일럿으로 학습
    rx_tr, y_tr = transmit(mod, ch, 20_000, EbNo_dB)
    demods = {}
    for label, kind, L in specs:
        demods[label] = None if kind == "fixed" else make_demod(kind, mod.Nsymbols).fit(features(rx_tr, L), y_tr)

    # 2) 메시지 전송 — transmit() 과 같은 경로지만 data 를 난수 대신 메시지 비트로 채운다
    symbols, n_bytes = text_to_symbols(text, mod.Nbits)
    mod.data = symbols
    mod.setNoise(EbNo_dB)
    a0a1 = np.stack([mod.a0[mod.data], mod.a1[mod.data]], axis=1)
    mod.encode(ch.tx(a0a1))
    mod.noise()
    rx = ch.rx(mod.project())
    log(f"message: {len(text)} chars = {n_bytes} bytes = {n_bytes * 8} bits = {len(symbols)} symbols ({stage['mod']})")
    log(f"  TX : {text}")

    # 3) 복조기별 복원
    for label, kind, L in specs:
        pred = mod.decide(rx) if kind == "fixed" else demods[label].predict(features(rx, L))
        nerr = mod.countError(pred, data=symbols)
        recovered = symbols_to_text(pred, mod.Nbits, n_bytes)
        log(f"  {label:<11s} bit errors {nerr:>4d}/{mod.number_of_bits}  BER={nerr / mod.number_of_bits:.2e}  → {recovered}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", help="S1~S4 또는 all")
    ap.add_argument("--EbNo", type=float, default=None)
    ap.add_argument("--message", default=os.path.join(ROOT, "data", "message.txt"))
    ap.add_argument("--out", default=None, help="출력을 저장할 파일 (기본: 전체 실행일 때만 results/demo_output.txt)")
    args = ap.parse_args()

    with open(args.message, encoding="utf-8") as f:
        text = f.read().strip()

    lines = []

    def log(s):
        print(s)
        lines.append(s)

    stages = STAGES if args.stage == "all" else [get_stage(args.stage)]
    for st in stages:
        run_demo(st, args.EbNo if args.EbNo is not None else DEFAULT_EBNO[st["key"]], text, log)

    # 기본 설정으로 전 단계를 돌렸을 때만 results/demo_output.txt 를 갱신한다.
    # (--stage/--EbNo 를 준 부분 실행이 전체 결과 파일을 덮어쓰던 문제 수정)
    out = args.out
    if out is None and args.stage == "all" and args.EbNo is None:
        out = os.path.join(ROOT, "results", "demo_output.txt")
    if out is not None:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"\n[saved] {out}")
    else:
        print("\n[not saved] 부분 실행은 화면 출력만 한다. 저장하려면 --out 경로 지정")


if __name__ == "__main__":
    main()
