"""
mlp.py — PyTorch MLP 복조기. 8주차 PPT(LeNet-5 MNIST 예제)의 코드 골격을 그대로 따른다.

8주차 PPT "What should be implemented in the main?" 순서:
  1) (hyper) parameter setting      → batch_size, learning_rate, epochs
  2) device definition              → torch.device("cuda" if ... else "cpu")
  3) model object creation          → nn.Module 상속 클래스 (PPT: MyLeNet5_1)
  4) Optimizer / Loss function      → optim.Adam, nn.CrossEntropyLoss
  5) Iteration for learning         → for epoch: train(...) / test(...)

LeNet 과의 차이: 입력이 28×28 이미지가 아니라 (a0', a1') 2차원(이웃 심볼을 넣으면 6·10차원) 벡터라서
Conv2d/MaxPool 층이 없고 Linear + ReLU 만 쌓은 MLP 다. train()/test() 함수는 PPT 와 같은 구조.

왜 MLP 가 softmax 회귀보다 강한가:
  softmax 회귀의 판정 경계는 직선이다. MLP 는 은닉층의 ReLU 가 입력 공간을 여러 조각으로 접어서
  경계를 꺾인 선(piecewise-linear)으로 만들 수 있다 → 비볼록 판정 영역 표현 가능.
  S4(ISI) 처럼 한 클래스가 여러 덩어리로 흩어진 경우 이 능력이 필요하다.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader


class DemodMLP(nn.Module):
    """PPT MyLeNet5_1 자리의 모델. 입력 n_in → 은닉 n_hidden → 은닉 n_hidden → 출력 n_classes"""

    def __init__(self, n_in, n_classes, n_hidden=64):
        super(DemodMLP, self).__init__()
        self.fc_1 = nn.Linear(n_in, n_hidden)
        self.fc_2 = nn.Linear(n_hidden, n_hidden)
        self.fc_3 = nn.Linear(n_hidden, n_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.fc_1(x)
        x = self.relu(x)
        x = self.fc_2(x)
        x = self.relu(x)
        res = self.fc_3(x)            # logits. softmax 는 CrossEntropyLoss 안에 포함
        return res


# ---- PPT 'Train procedure example' 과 같은 구조 ----
def train(model, device, train_loader, optimizer, loss_function, epoch, verbose=False):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()                 # 기울기 0 으로
        output = model(data)                  # feed forward
        loss = loss_function(output, target)  # cost
        loss.backward()                       # back propagation
        optimizer.step()                      # 파라미터 업데이트
        if verbose and batch_idx % 100 == 0:
            print('Train Epoch: {} [{}/{}]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset), loss.item()))


# ---- PPT 'Test procedure example' 과 같은 구조 ----
def test(model, device, test_loader, loss_function):
    model.eval()
    test_loss = 0.0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            test_loss += loss_function(output, target).item() * len(data)
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
    n = len(test_loader.dataset)
    return test_loss / n, correct / n


class MLPDemod:
    """SoftmaxGD 와 같은 fit()/predict() 인터페이스로 감싼 것. 실험 코드에서 두 복조기를 같은 방식으로 다룬다."""

    def __init__(self, n_classes, n_hidden=128, batch_size=256, learning_rate=0.01, epochs=30,
                 min_steps=2000, seed=0):
        # 1) hyper parameters
        self.n_classes = n_classes
        self.n_hidden = n_hidden
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.min_steps = min_steps      # 학습 데이터가 적을 때도 최소 이만큼은 업데이트하도록 epoch 를 늘린다
        self.seed = seed
        # 2) device
        use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if use_cuda else "cpu")
        self.model = None
        self.scale = 1.0
        self.loss_history = []

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        X = np.asarray(X, dtype=np.float32)
        self.scale = float(np.sqrt(np.mean(X ** 2)))          # 입력 정규화 (SoftmaxGD 와 동일)
        Xt = torch.from_numpy(X / self.scale)
        yt = torch.from_numpy(np.asarray(y, dtype=np.int64))
        train_loader = DataLoader(TensorDataset(Xt, yt), batch_size=self.batch_size, shuffle=True)

        # 3) model,  4) optimizer / loss
        self.model = DemodMLP(X.shape[1], self.n_classes, self.n_hidden).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=self.learning_rate)
        batches_per_epoch = max(1, int(np.ceil(len(X) / self.batch_size)))
        epochs = max(self.epochs, int(np.ceil(self.min_steps / batches_per_epoch)))
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.3)
        loss_function = nn.CrossEntropyLoss()

        # 5) iteration
        self.loss_history = []
        for epoch in range(epochs):
            train(self.model, self.device, train_loader, optimizer, loss_function, epoch)
            loss, acc = test(self.model, self.device, train_loader, loss_function)
            self.loss_history.append(loss)
            scheduler.step()
        return self

    def predict(self, X):
        self.model.eval()
        X = np.asarray(X, dtype=np.float32) / self.scale
        with torch.no_grad():
            out = []
            for i in range(0, len(X), 65536):                 # 메모리 아끼려고 조각내서 추론
                xb = torch.from_numpy(X[i:i + 65536]).to(self.device)
                out.append(self.model(xb).argmax(dim=1).cpu().numpy())
        return np.concatenate(out)


if __name__ == "__main__":
    from modulation import QPSK
    from channel import Channel
    m = QPSK(seed=1)
    ch = Channel(phase_deg=30.0)
    m.setData(20_000)
    m.setNoise(8.0)
    m.encode(ch.tx(np.stack([m.a0[m.data], m.a1[m.data]], axis=1)))
    m.noise()
    X = ch.rx(m.project())
    clf = MLPDemod(4).fit(X, m.data)
    print("device:", clf.device, " final loss:", round(clf.loss_history[-1], 4))
    print("MLP BER:", m.countError(clf.predict(X)) / m.number_of_bits, " (theory", float(m.theory_ber(8.0)), ")")
