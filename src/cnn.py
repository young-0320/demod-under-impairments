"""
cnn.py — 1차원 CNN 복조기. 8주차 PPT(LeNet-5)의 합성곱 층을 심볼 열에 맞게 Conv2d → Conv1d 로 바꾼 것.

왜 합성곱인가
  ISI 가 있으면(S4) 수신점 하나에 이웃 심볼이 섞여 있다. 그래서 한 심볼을 판정하려면 이웃 수신점도 봐야 한다.
  합성곱은 '커널이 열을 따라 미끄러지며 이웃 몇 개를 한꺼번에 본다'는 연산이라 이 문제에 그대로 맞는다.
    LeNet : 이미지(가로×세로) 위를 2차원 커널이 훑는다      → nn.Conv2d
    여기  : 심볼 열(시간 방향) 위를 1차원 커널이 훑는다      → nn.Conv1d
  입력 채널 2개 = (a0', a1'),  출력 채널 K개 = 심볼마다 K개 클래스의 점수

보는 범위(수용영역)
  커널 크기 5 인 층 하나는 심볼 5개(현재 ±2)를 본다. 층을 쌓으면 범위가 넓어진다.
    1층: 5심볼,  2층: 9심볼,  3층: 13심볼      (층마다 +4)

윈도우 MLP(mlp.py + experiments.features)와의 관계
  윈도우 MLP 는 '이웃 L 개를 잘라 붙여 MLP 에 넣는 것'을 심볼마다 반복한다.
  이는 커널 크기 L 인 합성곱 한 층 뒤에 1×1 합성곱을 쌓은 것과 같은 계산이다.
  그래서 보는 범위가 같으면 두 모델의 성능도 거의 같다 (실험 7).

학습은 mlp.py 의 train()/test() 를 그대로 쓴다 (8주차 PPT 의 골격).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from mlp import train, test


class DemodCNN(nn.Module):
    """입력 (배치, 2, 길이) → 출력 (배치, n_classes, 길이). 길이는 그대로 유지된다(padding)."""

    def __init__(self, n_classes, n_layers=2, kernel=5, width=64):
        super(DemodCNN, self).__init__()
        layers = []
        channels = 2                                        # 입력 채널: a0', a1'
        for _ in range(n_layers):
            # padding = kernel // 2 : 양 끝에 0 을 덧붙여 출력 길이가 입력과 같게 한다
            layers += [nn.Conv1d(channels, width, kernel, padding=kernel // 2), nn.ReLU()]
            channels = width
        layers += [nn.Conv1d(channels, n_classes, 1)]       # 1×1 합성곱 = 심볼마다 따로 적용되는 Linear
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)                                  # logits. softmax 는 CrossEntropyLoss 안에 포함


class CNNDemod:
    """SoftmaxGD, MLPDemod 와 같은 fit()/predict() 인터페이스.
    다른 점 하나: 입력이 윈도우로 자른 특징이 아니라 수신 열 (a0', a1') 전체다. 이웃을 보는 일은 합성곱이 한다."""

    def __init__(self, n_classes, n_layers=2, kernel=5, width=64, seg_len=256, stride=16,
                 batch_size=64, learning_rate=0.01, steps=3000, seed=0):
        # 1) hyper parameters
        self.n_classes = n_classes
        self.n_layers = n_layers
        self.kernel = kernel
        self.width = width
        self.seg_len = seg_len              # 학습할 때 수신 열을 이 길이의 조각으로 자른다
        self.stride = stride                # 조각을 이만큼씩 밀면서 자른다 (겹치게)
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.steps = steps                  # 파라미터 업데이트 횟수 (MLP 의 30 epoch ≈ 2,400회와 비슷하게)
        self.seed = seed
        self.receptive_field = 1 + n_layers * (kernel - 1)   # 한 심볼을 판정할 때 보는 심볼 수
        # 2) device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.scale = 1.0
        self.loss_history = []

    def fit(self, rx, y):
        """rx: (N, 2) 수신 열,  y: (N,) 정답 심볼 번호"""
        torch.manual_seed(self.seed)
        rx = np.asarray(rx, dtype=np.float32)
        self.scale = float(np.sqrt(np.mean(rx ** 2)))                    # 입력 정규화 (다른 복조기와 동일)
        X = torch.from_numpy(rx.T / self.scale)                          # (2, N) : 채널이 앞에 오게
        Y = torch.from_numpy(np.asarray(y, dtype=np.int64))              # (N,)
        seg = min(self.seg_len, X.shape[1])
        starts = range(0, X.shape[1] - seg + 1, self.stride)
        Xs = torch.stack([X[:, a:a + seg] for a in starts])              # (조각 수, 2, seg)
        Ys = torch.stack([Y[a:a + seg] for a in starts])                 # (조각 수, seg)
        train_loader = DataLoader(TensorDataset(Xs, Ys), batch_size=self.batch_size, shuffle=True)

        # 3) model,  4) optimizer / loss
        self.model = DemodCNN(self.n_classes, self.n_layers, self.kernel, self.width).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        epochs = max(3, int(np.ceil(self.steps / len(train_loader))))
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.3)
        loss_function = nn.CrossEntropyLoss()        # (배치, K, 길이) 점수와 (배치, 길이) 정답을 그대로 받는다

        # 5) iteration — mlp.py 의 train()/test() 재사용
        self.loss_history = []
        for epoch in range(epochs):
            train(self.model, self.device, train_loader, optimizer, loss_function, epoch)
            if epoch % 20 == 0 or epoch == epochs - 1:
                loss, _ = test(self.model, self.device, train_loader, loss_function)
                self.loss_history.append(loss)
            scheduler.step()
        return self

    def predict(self, rx, chunk=100_000):
        """rx: (N, 2) → (N,) 심볼 번호. 긴 열은 chunk 씩 나눠 추론하되, 조각 경계에서도 이웃을 볼 수 있게
        양쪽으로 수용영역만큼 더 읽고 그 부분의 출력은 버린다."""
        self.model.eval()
        X = torch.from_numpy(np.asarray(rx, dtype=np.float32).T / self.scale)[None]      # (1, 2, N)
        n, pad, out = X.shape[2], self.receptive_field, []
        with torch.no_grad():
            for a in range(0, n, chunk):
                lo, hi = max(0, a - pad), min(n, a + chunk + pad)
                logits = self.model(X[:, :, lo:hi].to(self.device))[0]                   # (K, hi - lo)
                out.append(logits[:, a - lo:a - lo + min(chunk, n - a)].argmax(dim=0).cpu().numpy())
        return np.concatenate(out)


if __name__ == "__main__":
    # 자가검증: ISI 가 있는 S4 에서 CNN(9심볼)과 윈도우 MLP(9심볼)를 비교
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from modulation import QAM16
    from channel import get_stage
    from mlp import MLPDemod
    from experiments import transmit, features
    m = QAM16(seed=1)
    ch = get_stage("S4")["channel"]
    rx_tr, y_tr = transmit(m, ch, 20_000, 14)
    rx_te, y_te = transmit(m, ch, 200_000, 14)
    cnn = CNNDemod(16, n_layers=2).fit(rx_tr, y_tr)
    mlp = MLPDemod(16).fit(features(rx_tr, 9), y_tr)
    print("fixed          BER:", m.countError(m.decide(rx_te), data=y_te) / m.number_of_bits)
    print(f"CNN  ({cnn.receptive_field}심볼)   BER:", m.countError(cnn.predict(rx_te), data=y_te) / m.number_of_bits)
    print("MLP  (9심볼)   BER:", m.countError(mlp.predict(features(rx_te, 9)), data=y_te) / m.number_of_bits)
