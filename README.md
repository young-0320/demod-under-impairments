# 채널 손상 환경에서 학습 기반 디지털 복조기
### QPSK/16QAM에서 고정 임계값 vs 소프트맥스 회귀 vs MLP 비교

EE370 소프트웨어랩 Term Project — 2023104135 한영웅
GitHub: https://github.com/young-0320/demod-under-impairments

---

## 1. 한 줄 요약
6주차 QPSK 수신기의 "최근접 심볼 판정"은 성상도가 정상 위치에 있다는 가정 위에 서 있다. 위상 오프셋·IQ 불균형·증폭기 비선형·ISI로 그 가정이 깨질 때, 판정 규칙을 사람이 고정하는 대신 7·8주차 방법(경사하강법 소프트맥스 회귀, PyTorch MLP)으로 파일럿 데이터에서 **학습**시키면 어디까지 복구되는지를 BER로 정량 비교했다.

**결론 세 줄**
1. 손상이 없으면(AWGN) 학습 복조기는 이론 최적을 넘지 못한다 — 셋 다 Q-function 곡선에 붙는다.
2. 무기억 왜곡(회전·기울어짐·압축)은 **선형** 소프트맥스 회귀만으로 채널을 완전히 아는 최적 판정(genie)과 같은 BER까지 복구된다. MLP를 써도 더 좋아지지 않는다.
3. ISI(채널 기억)가 있으면 입력에 이웃 심볼을 넣는 것(윈도우)이 1차 요인이고, 모델의 비선형성(MLP)은 2차 요인이다. 같은 윈도우에서 MLP가 BER을 약 35~40% 더 낮춘다.

---

## 2. 폴더 구조
```
TP_2023104135_한영웅/
├─ README.md
├─ requirements.txt
├─ src/
│  ├─ modulation.py     6주차 PPT Digital_Modulation/QPSK/QAM16 클래스 Python 포팅
│  ├─ channel.py        손상 모델 (위상, IQ 불균형, Rapp PA, 2-tap ISI) + 실험 4단계 정의
│  ├─ softmax_gd.py     7주차 PPT 확장: 소프트맥스 회귀 + 경사하강법, numpy 직접 구현
│  ├─ mlp.py            8주차 PPT 골격: PyTorch MLP (nn.Module, train()/test())
│  ├─ experiments.py    실험 1~5 실행 + 그래프
│  └─ demo.py           텍스트 메시지 송수신 데모
├─ data/
│  └─ message.txt       데모용 송신 메시지 (그 외 입력 데이터는 코드가 난수로 생성)
├─ results/
│  ├─ fig1_ber_vs_ebno.png            실험 1
│  ├─ fig2_constellation_regions.png  실험 2
│  ├─ fig3_train_size_vs_ber.png      실험 3
│  ├─ fig4_learning_curves.png        실험 4
│  ├─ fig5_window_ablation.png        실험 5
│  ├─ ber_table.csv / *.json          수치 전체
│  └─ demo_output.txt                 데모 실행 결과
├─ slides/   발표자료 PDF
├─ video/    발표 영상 + script.txt
└─ notes/    함수별 설명 노트, 계획서 초안 (기타)
```

## 3. 실행 방법
```bash
pip install -r requirements.txt        # numpy, scipy, matplotlib, torch (CPU면 충분)
python src/modulation.py               # 자가검증: 정규직교성, AWGN BER vs 이론치
python src/experiments.py --quick      # 전체 실험 빠른 확인 (~3분, 정밀도 낮음)
python src/experiments.py              # 전체 실험 (CPU 기준 약 18분) → results/
python src/demo.py                     # 메시지 송수신 데모 → 화면 + results/demo_output.txt
python src/demo.py --stage S3 --EbNo 12
```
Python 3.10+, PyTorch 2.x. GPU 불필요. 난수 시드가 고정되어 있어 같은 결과가 재현된다.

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
| genie | 왜곡된 성상도와 잡음 공분산을 정확히 아는 최대우도 판정 (도달 가능 하한, ISI는 무시) | 비교 기준선 |

②③은 같은 채널·같은 Eb/No에서 보낸 파일럿 20,000심볼로 학습한다.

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

| 단계 | Eb/No | 이론(AWGN) | genie | ① fixed | ② softmax | ③ MLP |
|---|---|---|---|---|---|---|
| S1 | 8 dB | 1.91e-4 | — | 1.86e-4 | 1.83e-4 | 2.37e-4 |
| S2 | 8 dB | 1.91e-4 | 1.94e-4 | **9.33e-2** | 2.16e-4 | 2.21e-4 |
| S3 | 12 dB | 1.39e-4 | 2.14e-3 | **6.80e-2** | 2.18e-3 | 2.29e-3 |
| S4 | 14 dB | 2.76e-6 | 2.22e-1 | **2.30e-1** | 2D: 2.22e-1 / 6D: 7.94e-2 | 2D: 2.09e-1 / 6D: **5.10e-2** |

- **S1**: 셋 다 이론 곡선 위. 학습 복조기가 최적 검출기를 이길 수는 없고(잡음 자체는 학습으로 없앨 수 없다), 파일럿이 유한해서 MLP는 고SNR에서 약간 손해.
- **S2**: 고정 판정은 25° 회전 때문에 SNR을 올려도 BER 8~18%에서 바닥. 소프트맥스·MLP는 회전·기울어진 경계를 학습해 이론 곡선으로 복귀 (= genie).
- **S3**: PA 압축으로 바깥 심볼이 안쪽으로 눌려 고정 격자 판정이 6%대에서 바닥. 학습 복조기는 genie 와 같은 2.1e-3 까지 복구. 단, genie 자체가 이론치보다 15배 나쁘다 — 압축으로 심볼 간 거리가 줄어든 손실은 어떤 판정 규칙으로도 되돌릴 수 없다.
- **S4**: (a0',a1')만 보는 복조기는 모두 실패(~22%, genie 포함). 이웃 심볼까지 입력(6D)하면 softmax 7.9%, MLP 5.1%.

### 실험 2. 성상도와 판정 영역 (`fig2_constellation_regions.png`)
- S2: 소프트맥스가 학습한 경계는 회전된 직선 — 선형 모델로 충분한 이유가 눈에 보인다.
- S3: 압축된 16QAM 위에 소프트맥스가 만든 영역은 여전히 볼록 다각형이고 심볼 덩어리를 정확히 감싼다.
- S4: 한 색(심볼)이 여러 덩어리로 흩어져 다른 색과 겹친다. 2D 평면에서는 어떤 경계도 이를 분리할 수 없다.

### 실험 3. 학습 심볼 수 (`fig3_train_size_vs_ber.png`)
- S2(QPSK): 파일럿 **500개** 이상이면 이론치의 1.2배 이내. 그 아래(50~200개)에서는 어떤 파일럿이 뽑히느냐에 따라 2~6배까지 흔들린다 (n=100에서 튀는 점).
- S4(16QAM+ISI): 5,000개 이후에도 MLP는 계속 내려간다(20,000개에서 5.0e-2). 비볼록 영역을 그리려면 데이터가 훨씬 많이 필요하다.

### 실험 4. 학습 곡선 (`fig4_learning_curves.png`)
7주차 PPT cost graph 형식. 소프트맥스 cost는 단조 감소(볼록 문제라 지역 최소가 없다). S3·S4는 800회에서도 완만히 내려가는 중이지만 BER은 이미 genie 수준이라 판정 경계는 충분히 수렴한 것. MLP loss는 LR 감쇠 지점(10, 20 epoch)에서 계단형으로 떨어진다.

### 실험 5. 기억 vs 비선형 (`fig5_window_ablation.png`, S4 @ 14 dB)

| 입력 윈도우 | softmax(선형) | MLP(비선형) | MLP 개선율 |
|---|---|---|---|
| L=1 (2D) | 2.21e-1 | 2.05e-1 | 7% |
| L=3 (6D) | 7.88e-2 | 5.05e-2 | 36% |
| L=5 (10D) | 2.41e-2 | 1.60e-2 | 34% |

윈도우를 1→3→5로 늘리면 BER이 10배 가까이 내려가고, 같은 윈도우에서 비선형은 35% 추가 개선. "무엇을 입력으로 주느냐"가 "어떤 모델을 쓰느냐"보다 크다.

### 데모 (`demo_output.txt`)
S2 @ 6 dB에서 고정 판정은 `A7� Cftq(q Lic0u2m"Pzwjec4...` 로 깨지고, 학습 복조기는 원문을 복원한다. S3 @ 12 dB에서는 학습 복조기 두 종 모두 776비트 무오류.

---

## 6. 실험 과정에서 수정한 것 (분석의 일부)
- **소프트맥스 수렴**: 처음 lr=0.5/600회로는 16QAM에서 덜 수렴해 MLP보다 나쁘게 나왔다. 입력 RMS 정규화 후 lr=2.0/800회로 genie 수준에 도달. "선형이 못 푼 것"과 "덜 학습된 것"을 구분해야 했다.
- **genie 정의**: 왜곡된 중심점만 알고 유클리드 거리로 판정하면 IQ 불균형이 잡음을 타원형으로 바꾸기 때문에 이론치보다 나빴다. 잡음 공분산을 되돌린(whitening) 최대우도 판정으로 고쳐서 하한이 되게 했다.
- **ISI 세기**: h1=0.35에서는 윈도우를 준 선형 모델(=선형 등화기)만으로 충분해 MLP와 차이가 없었다. 비선형의 기여를 보려고 h1=0.6으로 올렸다.
- **QPSK와 PA 비선형**: 진폭이 하나뿐인 QPSK에서는 압축이 회전과 구별되지 않는다. S3부터 16QAM으로 바꾼 이유.

## 7. 수업 내용과의 연결
| 주차 | 사용한 내용 |
|---|---|
| 4-1 행렬 | 정규직교 투영(내적), 회전행렬, 배치 행렬곱으로 수백만 심볼 처리 |
| 5-2 랜덤 | 가우시안 잡음 생성, 몬테카를로 BER 추정(오류 200개 확보 규칙) |
| 6 QPSK | 클래스 구조·멤버명 그대로 포팅, 16QAM(Example 3), Eb/No↔sqrt(No/2), BER 곡선 |
| 7 ML | hypothesis → cost → gradient descent 흐름, 로지스틱 회귀의 K-class 확장 |
| 8 DL | nn.Module, train()/test() 루프, CrossEntropyLoss, optimizer/scheduler |

## 8. AI 활용 내역
- 도구: Claude (Anthropic)
- 사용한 곳
  - 주제 선정: 수업 주제와 채점 기준을 놓고 후보 3개의 장단점을 토론해 현재 주제로 수렴
  - 코드 초안: `modulation.py`(PPT 클래스 포팅), `channel.py`, `softmax_gd.py`, `mlp.py`, `experiments.py`, `demo.py`의 1차 작성
  - 실험 설계 검토: 단계 구성, genie 기준선, 윈도우 분리 실험(실험 5) 아이디어
  - 결과 해석 토론: 소프트맥스 미수렴 문제, QPSK에서 PA 비선형이 무의미한 이유, ISI 세기 조정
- 본인이 한 것 **(제출 전 본인 기준으로 수정)**
  - 모든 코드를 읽고 함수별 설명 노트(`notes/함수별_설명노트.md`) 작성, 발표 대본 작성
  - 실험 실행·결과 확인·그래프 검토, README 결과 해석
  - (수정한 부분이 있으면 여기에)
- AI가 작성한 코드는 전부 PPT 코드와 1:1로 대응시켜 주석을 달았고, 설명 노트에 각 함수의 동작과 설계 이유를 정리했다.

## 9. 참고
**선행 연구** — 학습 기반 복조·등화는 새로운 주제가 아니다. 이 프로젝트는 아래 흐름의 핵심 질문("어떤 손상에서 학습이 필요한가")을 수업 도구(QPSK 클래스, 경사하강법, PyTorch 골격)로 재현하고 이론 하한과 비교한 것이다.
- S. Chen, G. J. Gibson, C. F. N. Cowan, P. M. Grant, "Adaptive equalization of finite non-linear channels using multilayer perceptrons," *Signal Processing*, vol. 20, 1990 — MLP 등화기의 출발점
- T. O'Shea, J. Hoydis, "An Introduction to Deep Learning for the Physical Layer," *IEEE Trans. Cognitive Communications and Networking*, vol. 3, no. 4, 2017 — 딥러닝 물리계층 개관

**수업 자료 및 교과서**
- EE370 강의자료 5-2, 6, 7, 8 (최기호 교수님, 서덕영 교수님 자료 기반)
- QPSK BER = Q(√(2Eb/No)), 16QAM Gray 근사 BER ≈ (3/4)Q(√(0.8Eb/No)): J. Proakis, *Digital Communications*
- Rapp PA 모델: C. Rapp, "Effects of HPA-nonlinearity on a 4-DPSK/OFDM-signal for a digital sound broadcasting system," 1991
