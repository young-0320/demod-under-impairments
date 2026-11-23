# 채널 손상 환경에서 학습 기반 디지털 복조기
### QPSK/16QAM에서 고정 임계값 vs 소프트맥스 회귀 vs MLP 비교

EE370 소프트웨어랩 Term Project — 2023104135 한영웅
GitHub: https://github.com/young-0320/demod-under-impairments

---

## 1. 한 줄 요약
6주차 QPSK 수신기의 "최근접 심볼 판정"은 성상도가 정상 위치에 있다는 가정 위에 서 있다. 위상 오프셋·IQ 불균형·증폭기 비선형·ISI로 그 가정이 깨질 때, 판정 규칙을 사람이 고정하는 대신 7·8주차 방법(경사하강법 소프트맥스 회귀, PyTorch MLP)으로 파일럿 데이터에서 **학습**시키면 어디까지 복구되는지를 BER로 정량 비교했다.

**연계 강의**: 6강 QPSK(송수신 골격), 7강 ML(소프트맥스 회귀 직접 구현), 8강 CNN의 PyTorch 학습 골격(MLP), 5강 랜덤(잡음·몬테카를로), 4강 행렬(투영·회전)

**결론 세 줄**
1. 손상이 없으면(AWGN) 학습 복조기는 이론 최적을 넘지 못한다 — 셋 다 Q-function 곡선에 붙는다.
2. 무기억 왜곡(회전·기울어짐·압축)은 **선형** 소프트맥스 회귀만으로 채널을 완전히 아는 최적 판정(genie)과 0.2 dB 이내까지 복구된다. MLP를 써도 더 좋아지지 않는다.
3. ISI(채널 기억)가 있으면 입력에 이웃 심볼을 넣는 것(윈도우)이 1차 요인이고(BER 약 10배 감소), 모델의 비선형성(MLP)은 2차 요인이다(같은 윈도우에서 20~36% 추가 감소). 다만 채널을 아는 Viterbi 검출과는 아직 수백 배 차이가 난다.

---

## 2. 폴더 구조
```
TP_2023104135_한영웅/
├─ TP계획서_2023104135_한영웅.pdf
├─ README.md
├─ requirements.txt
├─ src/
│  ├─ modulation.py      6주차 PPT Digital_Modulation/QPSK/QAM16 클래스 Python 포팅
│  ├─ channel.py         손상 모델 (위상, IQ 불균형, Rapp PA, 2-tap ISI) + 실험 4단계 정의
│  ├─ softmax_gd.py      7주차 PPT 확장: 소프트맥스 회귀 + 경사하강법, numpy 직접 구현
│  ├─ mlp.py             8주차 PPT 골격: PyTorch MLP (nn.Module, train()/test())
│  ├─ experiments.py     실험 1~5 실행 + 그래프, 기준선(genie, Viterbi)
│  ├─ demo.py            텍스트 메시지 송수신 데모
│  └─ check_criteria.py  계획서의 성공 기준을 결과 수치로 판정
├─ data/
│  └─ message.txt        데모용 송신 메시지 (그 외 입력 데이터는 코드가 난수로 생성)
├─ results/
│  ├─ fig1_ber_vs_ebno.png            실험 1
│  ├─ fig2_constellation_regions.png  실험 2
│  ├─ fig3_train_size_vs_ber.png      실험 3
│  ├─ fig4_learning_curves.png        실험 4
│  ├─ fig5_window_ablation.png        실험 5
│  ├─ ber_table.csv / *.json          수치 전체
│  ├─ criteria_check.txt              성공 기준 판정
│  └─ demo_output.txt                 데모 실행 결과
├─ slides/   발표자료.pdf (+ 편집용 pptx)
├─ video/    발표영상.mp4, script.txt
└─ etc/      함수별 설명 노트, 직접 해 보기 안내서, 계획서 원본(docx)
```

## 3. 개발 환경과 실행 방법

| 항목 | 결과를 만들고 검증한 환경 |
|---|---|
| OS / CPU | Ubuntu 24.04 LTS / AMD Ryzen 7 9700X (GPU 사용 안 함) |
| 언어 | Python 3.13.12 (3.10 이상이면 동작) |
| 라이브러리 | numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2, torch 2.15.0 (CPU 빌드) |

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt        # numpy, scipy, matplotlib, torch (CPU면 충분)

python src/modulation.py               # 자가검증: 정규직교성, AWGN BER vs 이론치 (수 초)
python src/experiments.py --quick      # 전체 실험 빠른 확인 (약 4분, 정밀도 낮음)
python src/experiments.py              # 전체 실험 (위 환경에서 약 15분) → results/
python src/experiments.py --only 5     # 실험 5만 (약 3분)
python src/demo.py                     # 메시지 송수신 데모 (약 30초) → 화면 + results/demo_output.txt
python src/demo.py --stage S3 --EbNo 12    # 한 단계만 (화면 출력만, 결과 파일은 건드리지 않음)
python src/check_criteria.py           # 성공 기준 판정 → results/criteria_check.txt
```

`--quick`은 `results/`를 낮은 정밀도의 결과로 덮어쓴다. 제출된 결과는 `--quick` 없이 돌린 것이다.

**재현성**: 난수 시드가 고정되어 있어 고정 판정·소프트맥스 회귀·기준선(genie, Viterbi)의 수치는 다시 돌려도 완전히 같다. MLP는 PyTorch 버전과 장치(CPU/GPU)에 따라 달라진다. 다른 환경에서 만든 이전 결과와 비교하면 대부분 2% 이내, 오류 수가 적은 고SNR 점에서는 수십 %까지 차이가 났고 결론은 같았다.

---

## 4. 시스템 구성

```
비트 → [setSymbols/encode] → (a0,a1) → [PA 비선형] → [ISI] → [위상 오프셋]      ← 송신측 손상
     → s[k] = a0·c0[k] + a1·c1[k]  →  r = s + n (AWGN)                        ← 6주차 PPT 그대로
     → [project] a0'=r·c0, a1'=r·c1  →  [IQ 불균형]                           ← 수신측 손상
     → 복조기 ①②③ → 심볼 → 비트 → countError → BER
```

| 복조기 | 방법 | 출처 |
|---|---|---|
| ① fixed | (a0',a1')에서 가장 가까운 공칭 심볼점 (고정 임계값) | 6주차 PPT `decode()` |
| ② softmax | `H = softmax(xW+b)`, cross-entropy cost, 경사하강법 800회 — numpy 직접 구현 | 7주차 PPT 로지스틱 회귀의 K-class 확장 |
| ③ MLP | Linear(128)-ReLU-Linear(128)-ReLU-Linear(K), Adam, CrossEntropyLoss | 8주차 PPT LeNet 예제 골격 |

②③은 같은 채널·같은 Eb/No에서 보낸 파일럿 20,000심볼로 학습한다.

**기준선** — 학습 없이 채널을 "안다"고 가정한 검출기. 학습 복조기가 어디까지 왔는지 재는 자로 쓴다.

| 기준선 | 아는 것 | 역할 |
|---|---|---|
| genie | 왜곡된 성상도 중심과 잡음 공분산 (ISI는 모름) | 심볼별 최대우도 판정. 무기억 손상(S2, S3)의 도달 가능 하한 |
| MLSD | 위에 더해 ISI까지 | Viterbi 알고리즘으로 심볼 열 전체를 판정. S4의 도달 가능 하한 |

**실험 4단계 (누적)**

| 단계 | 변조 | 추가되는 손상 | 보려는 것 |
|---|---|---|---|
| S1 | QPSK | AWGN만 | 시뮬레이션이 이론과 맞는가, 학습이 이론을 넘는가 |
| S2 | QPSK | 위상 25° + IQ 불균형(g=1.25, φ=15°) | 성상도 회전·기울어짐 → 고정 판정이 깨지는가 |
| S3 | 16QAM | 위상 10° + IQ(1.1, 5°) + Rapp PA 압축(Asat=3.5A) | 바깥 심볼 압축 → 선형 모델로 충분한가 |
| S4 | 16QAM | S3 + 2-tap ISI(h1=0.6) | 채널 기억 → 윈도우·비선형이 각각 얼마나 기여하는가 |

QPSK는 모든 심볼의 진폭이 같아 PA 압축의 영향이 없으므로 S3부터 16QAM을 쓴다.

---

## 5. 결과 요약

### 실험 1. BER vs Eb/No (`fig1_ber_vs_ebno.png`, `ber_table.csv`)
각 점은 오류 200개 이상 또는 200만 심볼까지 측정.

| 단계 | Eb/No | 이론(AWGN) | 기준선 | ① fixed | ② softmax | ③ MLP |
|---|---|---|---|---|---|---|
| S1 | 8 dB | 1.91e-4 | — | 1.86e-4 | 1.83e-4 | 2.37e-4 |
| S2 | 8 dB | 1.91e-4 | genie 1.94e-4 | **9.33e-2** | 2.16e-4 | 2.22e-4 |
| S3 | 12 dB | 1.39e-4 | genie 2.14e-3 | **6.80e-2** | 2.18e-3 | 2.29e-3 |
| S4 | 14 dB | 2.76e-6 | genie 2.22e-1 / MLSD 3.7e-5 | **2.30e-1** | 2D: 2.21e-1 / 6D: 7.91e-2 | 2D: 2.06e-1 / 6D: **4.91e-2** |

- **S1**: 셋 다 이론 곡선 위(고정 판정은 0.08 dB 이내). 학습 복조기가 최적 검출기를 이길 수는 없고(잡음 자체는 학습으로 없앨 수 없다), 파일럿이 유한해서 MLP는 고SNR에서 약간 손해.
- **S2**: 고정 판정은 25° 회전 때문에 SNR을 올려도 BER 8~18%에서 바닥. 소프트맥스·MLP는 회전·기울어진 경계를 학습해 genie 곡선과 0.11 dB 이내로 복귀.
- **S3**: PA 압축으로 바깥 심볼이 안쪽으로 눌려 고정 격자 판정이 6%대에서 바닥. 학습 복조기는 genie와 0.2 dB 이내(softmax 0.06 dB, MLP 0.17 dB). 단, genie 자체가 이론치보다 15배 나쁘다 — 압축으로 심볼 간 거리가 줄어든 손실은 어떤 판정 규칙으로도 되돌릴 수 없다.
- **S4**: (a0',a1')만 보는 복조기는 genie까지 포함해 모두 실패(~22%, 그림에서 genie 선은 softmax-2D와 겹친다). 이웃 심볼까지 입력(6D)하면 softmax 7.9%, MLP 4.9%. 6D에서 MLP의 이득은 SNR이 높을수록 커진다(8 dB 13% → 14 dB 38% → 16 dB 44%). 한편 ISI까지 아는 MLSD는 같은 14 dB에서 3.7e-5 — 학습 복조기는 고정 판정보다는 낫지만 최적과는 거리가 멀다.

S2·S3에서 선형 모델로 충분한 이유: 클래스별 분포가 "같은 공분산의 가우시안"이면 최적 경계가 정확히 직선이고, 소프트맥스 회귀가 표현할 수 있는 것이 바로 직선 경계다.

### 실험 2. 성상도와 판정 영역 (`fig2_constellation_regions.png`)
- S2: 소프트맥스가 학습한 경계는 회전된 직선 — 선형 모델로 충분한 이유가 눈에 보인다.
- S3: 압축된 16QAM 위에 소프트맥스가 만든 영역은 여전히 볼록 다각형이고 심볼 덩어리를 정확히 감싼다.
- S4: 한 색(심볼)이 여러 덩어리로 흩어져 다른 색과 겹친다. 2D 평면에서는 어떤 경계도 이를 분리할 수 없다.

### 실험 3. 학습 심볼 수 (`fig3_train_size_vs_ber.png`, `train_size_results.json`)
같은 개수라도 어떤 파일럿이 뽑히느냐에 따라 결과가 달라지므로, 파일럿 추첨을 7번 반복해 중앙값(선)과 최소~최대(띠)를 그렸다.

S2 (QPSK, 8 dB) — genie BER 대비 배수, `중앙값 (최소~최대)`

| 파일럿 수 | 50 | 200 | 500 | 1,000 | 5,000 | 20,000 |
|---|---|---|---|---|---|---|
| softmax | 2.4 (1.8~5.3) | 1.26 (1.14~1.62) | 1.21 (1.11~1.63) | 1.21 (1.16~1.30) | 1.12 (1.10~1.16) | 1.11 (1.10~1.15) |
| MLP | 3.7 (2.1~6.7) | 1.37 (1.23~4.84) | 1.20 (1.10~1.53) | 1.48 (1.14~2.81) | 1.25 (1.10~3.47) | 1.10 (1.06~1.35) |

- **소프트맥스는 파일럿 1,000개부터** 추첨에 상관없이 genie의 1.3배 이내로 들어온다. 200~500개에서는 중앙값은 비슷해도 운이 나쁘면 1.6배, 50개에서는 5배까지 나빠진다.
- **MLP는 5,000개에서도** 추첨에 따라 3배 이상 나빠지는 경우가 있다. 직선 경계면 충분한 문제에 필요 이상으로 유연한 모델을 쓰면, 같은 파일럿으로도 결과가 덜 안정적이다.
- S4 (16QAM+ISI, 14 dB, 6D 입력): 소프트맥스는 5,000개쯤에서 포화한다(8.0e-2 → 20,000개 7.9e-2). MLP는 2,000개까지는 소프트맥스보다 나쁘다가(8.4e-2) 5,000개 6.4e-2, 20,000개 5.1e-2로 계속 내려간다. 비볼록 영역을 그리려면 데이터가 훨씬 많이 필요하다.

### 실험 4. 학습 곡선 (`fig4_learning_curves.png`)
7주차 PPT cost graph 형식. 소프트맥스 cost는 단조 감소(볼록 문제라 지역 최소가 없다). S3·S4의 cost는 800회에서도 완만히 내려가는 중이다. S3는 그 상태에서 이미 BER이 genie 수준이고, S4(6D)는 실험 5에서 반복을 20,000회로 늘려도 BER이 변하지 않는 것을 확인했다. MLP loss는 LR 감쇠 지점(10, 20 epoch)에서 계단형으로 떨어진다.

### 실험 5. 기억 vs 비선형 (`fig5_window_ablation.png`, `window_ablation.json`, S4 @ 14 dB)

| 입력 윈도우 | softmax 800회 | softmax 20,000회 (수렴) | MLP | MLP 개선율 (수렴한 softmax 대비) |
|---|---|---|---|---|
| L=1 (2D) | 2.21e-1 | 2.21e-1 | 2.04e-1 | 7% |
| L=3 (6D) | 7.88e-2 | 7.83e-2 | 5.02e-2 | 36% |
| L=5 (10D) | 2.41e-2 | 2.04e-2 | 1.63e-2 | 20% |

기준선: 고정 판정 2.30e-1, MLSD(Viterbi, 채널을 완전히 앎) 3.4e-5. MLSD 값은 실험 1의 3.7e-5와 따로 잰 것이라 측정 오차만큼 다르다(각각 오류 약 300개).

- **윈도우가 1차 요인**: L을 1→3→5로 늘리면 BER이 약 10배 내려간다(softmax 2.2e-1 → 2.0e-2).
- **비선형은 2차 요인**: 같은 윈도우에서 MLP가 20~36% 더 낮춘다. "무엇을 입력으로 주느냐"가 "어떤 모델을 쓰느냐"보다 크다.
- **수렴 확인**: 입력이 10차원(L=5)이 되면 800회로는 경사하강법이 덜 수렴한다(2.41e-2). 4,000회 2.10e-2, 20,000회 2.04e-2로 이후 변화가 3% 미만이라 20,000회 값을 선형 모델의 한계로 썼다. 800회 값과 비교했다면 MLP 개선율이 32%로 부풀려졌을 것이다.
- **최적과의 거리**: 가장 좋은 학습 복조기(MLP, L=5)도 MLSD보다 약 490배 나쁘다.

### 데모 (`demo_output.txt`)
S2 @ 6 dB에서 고정 판정은 776비트 중 87비트가 틀려 `A7� Cftq(q Lic0u2m"Pzwjec4...`로 깨지고, 학습 복조기는 1비트 오류로 원문을 거의 그대로 복원한다. S3 @ 12 dB에서는 고정 판정 52비트 오류, 학습 복조기 두 종 모두 무오류.

### 계획서 성공 기준 달성 여부 (`criteria_check.txt`, `python src/check_criteria.py`)

| 평가 대상 | 성공 기준 | 측정 결과 | 판정 |
|---|---|---|---|
| 시뮬레이션 검증 | S1 고정 판정이 이론 곡선과 0.3 dB 이내 | 최대 0.08 dB (0~8 dB) | 달성 |
| 고정 판정의 한계 | S2·S3 고정 판정 BER이 1% 아래로 내려가지 않음 | 최솟값 S2 7.7%, S3 6.4% | 달성 |
| 무기억 손상 복구 | S2·S3 학습 복조기가 genie 곡선과 0.5 dB 이내 | 최대 0.17 dB (S3 MLP) | 달성 |
| ISI 대응 | S4 14 dB에서 L=3 복조기 BER이 고정 판정의 1/2 이하 | softmax 1/2.9, MLP 1/4.7 | 달성 |
| 데모 | S2·S3 학습 복조기 오류 비트가 고정 판정의 1/10 이하 | S2 87→1, S3 52→0 | 달성 |

---

## 6. 한계와 개선 방향
- **S4는 최적과 멀다.** 윈도우를 준 학습 복조기는 고정 판정보다 14배 낫지만(2.3e-1 → 1.6e-2) Viterbi 검출(3.4e-5)과는 490배 차이다. 유한 윈도우의 피드포워드 구조로는 ISI를 다 걷어 내지 못한다. 개선 방향: 윈도우를 더 늘리기, 이전 판정을 입력으로 되먹이는 구조(결정 궤환), 열 전체를 보는 RNN(9강).
- **파일럿 20,000개는 비현실적이다.** 실험 3에서 QPSK는 1,000개면 충분하다는 것을 보였지만, S4의 MLP는 20,000개에서도 아직 수렴하지 않았다. 적은 파일럿에서 MLP가 불안정한 문제(추첨에 따라 3배)도 풀지 못했다.
- **채널이 고정되어 있다.** 학습과 테스트가 같은 채널, 같은 Eb/No다. 채널이 시간에 따라 변하거나 학습 때와 다른 SNR에서 쓰면 어떻게 되는지는 다루지 않았다.
- **심볼 좌표 수준의 모델이다.** 손상을 (a0, a1) 좌표에 직접 적용했다. 타이밍·주파수 오프셋, 펄스 성형, 실제 하드웨어 측정은 포함하지 않았다.
- **Eb/No의 기준은 공칭 심볼 에너지다.** PA 압축 뒤의 실제 송신 에너지는 1.6 dB 낮다. S3·S4의 곡선을 AWGN 이론 곡선과 비교할 때 이 차이가 섞여 있다.
- **MLP 수치는 환경에 따라 조금 다르다** (3절 재현성 참고).

## 7. 실험 과정에서 수정한 것 (분석의 일부)
- **소프트맥스 수렴 (1)**: 처음 lr=0.5/600회로는 16QAM에서 덜 수렴해 MLP보다 나쁘게 나왔다. 입력 RMS 정규화 후 lr=2.0/800회로 genie 수준에 도달. "선형이 못 푼 것"과 "덜 학습된 것"을 구분해야 했다.
- **소프트맥스 수렴 (2)**: 같은 문제가 실험 5의 L=5(10차원 입력)에 남아 있었다. 800회 값으로 MLP 개선율을 34%라고 썼는데, 20,000회까지 돌리자 20%가 되었다. 지금은 두 값을 모두 그린다.
- **genie 정의**: 왜곡된 중심점만 알고 유클리드 거리로 판정하면 IQ 불균형이 잡음을 타원형으로 바꾸기 때문에 이론치보다 나빴다. 잡음 공분산을 되돌린(whitening) 최대우도 판정으로 고쳐서 하한이 되게 했다.
- **S4의 기준선**: genie는 ISI를 모르므로 S4에서는 하한이 아니었다. Viterbi 검출(MLSD)을 추가해 진짜 하한을 쟀다. ISI가 없는 단계에서 genie와 판정이 완전히 같은 것으로 구현을 검증했다.
- **파일럿 수 실험**: 크기당 한 번만 추첨했을 때는 곡선이 들쭉날쭉했고, "500개 이상이면 이론치의 1.2배 이내"라고 쓴 문장이 데이터와 맞지 않았다. 7회 반복으로 바꾸고 결론을 "소프트맥스는 1,000개부터 안정"으로 고쳤다.
- **ISI 세기**: h1=0.35에서는 윈도우를 준 선형 모델(=선형 등화기)만으로 충분해 MLP와 차이가 없었다. 비선형의 기여를 보려고 h1=0.6으로 올렸다.
- **QPSK와 PA 비선형**: 진폭이 하나뿐인 QPSK에서는 압축이 회전과 구별되지 않는다. S3부터 16QAM으로 바꾼 이유.
- **그림과 데모**: 판정 영역 그림에서 S2의 군집이 축 범위 밖으로 잘리던 것, `demo.py --stage`가 전체 결과 파일을 덮어쓰던 것을 고쳤다.

## 8. 수업 내용과의 연결
| 주차 | 사용한 내용 |
|---|---|
| 4-1 행렬 | 정규직교 투영(내적), 회전행렬, 배치 행렬곱으로 수백만 심볼 처리 |
| 5 랜덤 | 가우시안 잡음 생성, 몬테카를로 BER 추정(오류 200개 확보 규칙), 파일럿 추첨 반복 |
| 6 QPSK | 클래스 구조·멤버명 그대로 포팅, 16QAM(Example 3), Eb/No↔sqrt(No/2), BER 곡선 |
| 7 ML | hypothesis → cost → gradient descent 흐름, 로지스틱 회귀의 K-class 확장 |
| 8 CNN | PyTorch 학습 골격: nn.Module, train()/test() 루프, CrossEntropyLoss, optimizer/scheduler (합성곱 층은 쓰지 않음) |

강의 실습에서 새로 만든 것: 채널 손상 4종, 파일럿으로 판정 규칙을 학습하는 복조기 2종, 채널을 아는 기준선 2종, 손상 단계별 비교 실험 5개, 텍스트 송수신 데모.

## 9. AI 활용 내역
- **도구**: Claude (Anthropic) — 대화형 Claude와 Claude Code
- **용도**
  - 주제 선정: 수업 주제와 채점 기준을 놓고 후보 3개의 장단점을 토론해 현재 주제로 수렴
  - 코드 초안: `modulation.py`(PPT 클래스 포팅), `channel.py`, `softmax_gd.py`, `mlp.py`, `experiments.py`, `demo.py`의 1차 작성
  - 실험 설계: 단계 구성, genie 기준선, 윈도우 분리 실험(실험 5)
  - 결과 해석 토론: 소프트맥스 미수렴 문제, QPSK에서 PA 비선형이 무의미한 이유, ISI 세기 조정
  - 제출 전 검토와 수정(Claude Code): 과제 요건과 대조, 전체 실험 재실행, 그 과정에서 찾은 문제 수정 — Viterbi 기준선 추가, 파일럿 추첨 반복, 실험 5의 수렴 확인, 그림 범위와 데모 저장 버그, `check_criteria.py`
  - 문서 초안: 이 README, 계획서, 발표자료, 발표 대본, 함수별 설명 노트
- **검증 방법**
  1. 이론식과 대조: S1의 BER이 Q(√(2Eb/No)) 곡선과 0.08 dB 이내, 16QAM AWGN BER도 이론 근사식과 일치 (`python src/modulation.py`)
  2. 채널을 아는 기준선과 대조: 학습 복조기의 결과를 genie·MLSD와 비교. MLSD 구현은 ISI가 없는 단계에서 genie와 판정이 완전히 같고, 블록을 나누지 않은 순차 계산과도 같은 것을 확인
  3. 재실행: 전체 실험을 별도 환경에서 다시 돌려 고정 판정·소프트맥스·기준선 수치가 동일하게 나오는 것을 확인 (MLP는 3절 참고)
  4. 수렴 확인: 소프트맥스를 4,000회와 20,000회로 돌려 BER 변화가 3% 미만임을 확인. scipy의 L-BFGS로 구한 볼록 최적점의 BER(2.05e-2)과도 사실상 같았다
  5. 문서의 수치: 이 README의 표는 모두 `results/`의 CSV·JSON에서 옮긴 것이고, 성공 기준은 `check_criteria.py`가 계산한다
- AI가 작성한 코드는 PPT 코드와 대응시켜 주석을 달았고, `etc/함수별_설명노트.md`에 각 함수의 동작과 설계 이유를 정리했다.

## 10. 참고
**선행 연구** — 학습 기반 복조·등화는 새로운 주제가 아니다. 이 프로젝트는 아래 흐름의 핵심 질문("어떤 손상에서 학습이 필요한가")을 수업 도구(QPSK 클래스, 경사하강법, PyTorch 골격)로 재현하고 이론 하한과 비교한 것이다.
- S. Chen, G. J. Gibson, C. F. N. Cowan, P. M. Grant, "Adaptive equalization of finite non-linear channels using multilayer perceptrons," *Signal Processing*, vol. 20, 1990 — MLP 등화기의 출발점
- T. O'Shea, J. Hoydis, "An Introduction to Deep Learning for the Physical Layer," *IEEE Trans. Cognitive Communications and Networking*, vol. 3, no. 4, 2017 — 딥러닝 물리계층 개관
- G. D. Forney, "Maximum-likelihood sequence estimation of digital sequences in the presence of intersymbol interference," *IEEE Trans. Information Theory*, vol. 18, 1972 — Viterbi 알고리즘을 쓴 MLSD

**수업 자료 및 교과서**
- EE370 강의자료 4, 5, 6, 7, 8강 (최기호 교수님, 서덕영 교수님 자료 기반)
- QPSK BER = Q(√(2Eb/No)), 16QAM Gray 근사 BER ≈ (3/4)Q(√(0.8Eb/No)): J. Proakis, M. Salehi, *Digital Communications*, 5th ed.
- Rapp PA 모델: C. Rapp, "Effects of HPA-nonlinearity on a 4-DPSK/OFDM-signal for a digital sound broadcasting system," 1991
