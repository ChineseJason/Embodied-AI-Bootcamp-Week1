from turtle import forward

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from D5 import criterion


# 2. 【学习率发散排雷】
# 请编写一段纯 PyTorch 代码，构建一个简单的损失函数 $L(x) = 10x^2$。
# 开启自动求导后，初始值设为 $x = 1.0$。故意设置一个极大的学习率（如 $\eta = 0.11$），
# 利用 for 循环让其迭代 5 轮，打印每一轮的 $x$ 值和 Loss 值，
# 观察并说明为什么它没有收敛，反而发生了“数值爆炸”。
# 随后将学习率修改为合理的安全值（如 $\eta = 0.01$），重新运行并观察其平稳下山的过程。
x = torch.tensor(1.0, requires_grad = True)
for epoch in range(5):
    loss = 10 * x ** 2
    print(x.item(), loss.item())
    loss.backward()
    with torch.no_grad():
        x -= 0.01 * x.grad #当学习率过大时，x更新后的数值跳跃过大，不是往最低点的方向移动，而是向让loss增大的方向移动，导致，loss反而增大
        x.grad.zero_()


# 在真实的机械臂抓取任务中，网络需要同时接收视觉和触觉输入。
# 请继承 torch.utils.data.Dataset，亲手编写一个名为 RobotMultiModalDataset 的类。
# 要求：在 __init__ 中，传入一个整数 num_samples（代表数据集总样本数，比如 1000）。
# 内部通过随机数，预先生成 num_samples 组模拟数据：相机图像特征：形状为 $(3, 224, 224)$ 的浮点张量。
# 腕部力矩传感器数据：形状为 $(6,)$ 的一维向量。
# 抓取成功标签：值为 0 或 1 的整型标量。
# 正确实现 __len__ 和 __getitem__。
# 注意：__getitem__ 必须返回一个包含两个输入特征的字典
# （如 {'image': ..., 'force': ...}）以及对应的标签。
class RobotMultiModalDataset(Dataset):
    def __init__(self, num_samples):
        self.num_samples = num_samples
        self.images_features = torch.randn(num_samples, 3, 224, 224)
        self.force_features = torch.randn(num_samples, 6)
        self.labels = torch.randint(0, 2, (num_samples,))
    def __len__(self):
        return self.num_samples
    def __getitem__(self, idx):
        img = self.images_features[idx]
        force = self.force_features[idx]
        noise = torch.randn_like(force) * 0.01
        noisy_force = force + noise
        return {'image': img, 'force': noisy_force}, self.labels[idx]


# 4. 【智能传送带 DataLoader 调度与解包】承接第 3 题。
# 请实例化你的 RobotMultiModalDataset（样本数设为 128 条）。
# 将其喂入 PyTorch 的 DataLoader，设置 batch_size = 32，开启打乱 shuffle = True。
# 编写代码，只抽出这个传送带里的第一个批次（First Batch）的数据。
# 打印出该 Batch 中相机图像特征、力矩数据以及标签的 shape，
# 验证它们是否被优雅地对齐并打包成了 $(32, 3, 224, 224)$、$(32, 6)$ 和 $(32,)$。
dataset = RobotMultiModalDataset(128)
dataloader = DataLoader(dataset, batch_size = 32, shuffle = True)
for batch_features, batch_labels in dataloader:
    print(batch_features['image'].shape, batch_features['force'].shape, batch_labels.shape)
    break


# 5. 【数据管道内在线性滤噪（Transforms 预演）】
# 传感器在现实中往往带有静电噪声或漂移。
# 请改写第 3 题中 __getitem__ 的内部逻辑：
# 当把数据翻出来交出去之前，利用 PyTorch 的随机函数，
# 给腕部力矩传感器数据（Force）在线叠加上一个均值为 0、标准差为 0.01 的高斯噪声，
# 以此模拟真实世界的硬件抖动。

# 6. 【终极交响：DataLoader 驱动的多模态网络训练 Loop】
# 这是你本周最骄傲的一段高流速代码。
# 请把第 4 题组装好的多模态 DataLoader 接入一个完整的训练闭环中：
# 声明一个极简的线性映射层 model = torch.nn.Linear(6, 2)
# （为了简化，我们让它只接收 6 维的力矩输入，输出 2 维分类概率）。
# 声明交叉熵损失函数和 Adam 优化器。
# 编写外层 for epoch in range(3): 
# 循环，内层使用 for batch_data, batch_labels in dataloader: 催动数据流。
# 在循环体内部，严格执行标准工业 5 步法（前向、算痛苦、清记忆、逆天改命、权重微调），
# 跑通整套多模态数据管道的闭环。
class RoboMultiModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.fc = torch.nn.Linear(6, 2)
    def forward(self, x):
        x = self.fc(x)
        return x
model = RoboMultiModel()
criterion = nn.CrossEntropyLoss()
operation = torch.optim.Adam(model.parameters(), lr = 0.01)
for epoch in range(50):
    epoch_loss = 0
    for batch_data, batch_labels in dataloader:
        output = model(batch_data['force'])
        loss = criterion(output, batch_labels)
        epoch_loss += loss.item()
        operation.zero_grad()
        loss.backward()
        operation.step()
    print(f"loss: {epoch_loss}")