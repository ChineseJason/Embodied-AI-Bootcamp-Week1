# 1. 【手动构建 $4 \times 4$ 齐次变换矩阵】
# 机械臂的相机（Camera）相对于手爪（Gripper）发生了位移和平移：
# 已知手爪坐标系到相机坐标系的旋转矩阵为 $R$
# （可以用第 3 天计算出的 $3 \times 3$ 旋转矩阵，或者直接用 torch.eye(3) 代替），
# 平移向量为 $t = \begin{bmatrix} 0.0, & 0.0, & 0.2 \end{bmatrix}^T$
# （代表相机安装在手爪正上方 0.2 米处）。
# 请编写 PyTorch 代码，构建出完整的 $4 \times 4$ 齐次变换矩阵 $T_{gripper}^{camera}$。


import torch
import torch.nn as nn
import pandas as pd
R = torch.eye(3)
t = torch.tensor([0.0, 0.0, 0.2])
t = t.reshape(3,1)
T_cam_grip = torch.cat((R, t), dim = 1)
T_cam_grip = torch.cat((T_cam_grip, torch.tensor([[0.0, 0.0, 0.0, 1.0]])), dim = 0)
print(T_cam_grip)


#2. 【极速 $SE(3)$ 逆矩阵函数】在机器人学中，
# 直接对 $4 \times 4$ 矩阵调用 torch.linalg.inv() 非常低效。
# 请根据公式 $T^{-1} = \begin{bmatrix} R^T & -R^T t \\ 0 & 1 \end{bmatrix}$，
# 手写一个名为 efficient_inverse(T) 的函数。
# 输入一个任意的 $4 \times 4$ 齐次变换矩阵，
# 输出其逆矩阵，并用一行代码验证你的结果与 torch.linalg.inv(T) 是否高度接近。
def efficient_inverse(T:torch.tensor) -> torch.tensor:
    R = T[:3, :3]
    t = T[:3, 3:]
    R_inv = R.T
    t_inv = -R_inv @ t
    T_inv = torch.cat((R_inv, t_inv), dim = 1)
    T_inv = torch.cat((T_inv, torch.tensor([[0.0, 0.0, 0.0, 1.0]])), dim = 0)
    return T_inv

# 验证结果
T_inv_eff = efficient_inverse(T_cam_grip)
print("验证通过 (误差 < 1e-6):", torch.allclose(T_inv_eff, torch.linalg.inv(T_cam_grip), atol=1e-6))
print(efficient_inverse(T_cam_grip))



# 3. 【多级坐标系嵌套级联】已知：基座到手腕的变换矩阵 $T_{base}^{wrist}$（自定义一个包含旋转和平移的 $4 \times 4$ 矩阵）；
# 手腕到手爪的变换矩阵 $T_{wrist}^{gripper}$（自定义一个 $4 \times 4$ 矩阵）；
# 手爪抓取中心点相对于手爪坐标系的偏移量为一个齐次坐标点 $P_{gripper} = \begin{bmatrix} 0.0, & 0.0, & 0.1, & 1.0 \end{bmatrix}^T$。
# 请用矩阵乘法 @ 一行代码计算出：抓取中心点在机器人基座坐标系下的四维齐次坐标 $P_{base}$。   
T_base_wrist = T_cam_grip
T_wrist_grip =  efficient_inverse(T_cam_grip)
p_grip = torch.tensor([0.0, 0.0, 0.1, 1.0])
p_base = T_base_wrist @ T_wrist_grip @ p_grip

#4. 【大厂规范：手写 MLP 模块类】请继承 torch.nn.Module，
# 编写一个名为 RobotGraspPredictor（抓取成功概率预测网络）的类。
# 要求：输入特征维度为 $6$（代表手爪当前的 $[x, y, z]$ 位置与 $[r, p, y]$ 欧拉角）；
# 隐藏层 1 的维度为 $32$，随后紧跟一个 nn.ReLU() 非线性激活函数；
# 隐藏层 2 的维度为 $16$，随后紧跟一个 nn.ReLU()；
# 输出层维度为 $2$（代表 [抓取失败概率, 抓取成功概率]）。
# 手写完整的 forward(self, x) 前向传播逻辑。
import torch.nn as nn
class RobotGraspPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6, 32)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(32, 16)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(16, 2)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x
    
x = torch.rand(1, 6)
model = RobotGraspPredictor()
output = model(x)
print(output)

#5. 【端到端优化器与损失函数配置】承接第 4 题。
# 请实例化你的 RobotGraspPredictor 网络。
# 声明一个适合分类任务的工业级损失函数（交叉熵损失）；
# 声明一个 Adam 优化器，将网络的参数喂给它，并设置学习率 $\eta = 0.005$；
# 伪造一个 Batch 的随机传感器数据 inputs = torch.randn(8, 6)，
# 以及对应的真实标签 labels = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0])（长度为 8 的整型张量）。
inputs = torch.randn(8, 6)
labels = torch.tensor([1, 0, 1, 1, 0, 0, 1, 0])
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr = 0.005)

output = model(inputs)
loss = criterion(output, labels)
optimizer.zero_grad()
loss.backward()
optimizer.step()
print(loss.item())

# 6. 【终极战报：手写完整工业级训练循环】请利用 for 循环，
# 让第 5 题的模型对这组伪造的数据连续训练 $50$ 轮（Epoch）。
# 在循环内部，严格执行标准深度学习训练 5 步法。
# 要求每隔 10 轮打印一次当前的 Loss 值，并观察 Loss 是否在稳定下降。
for epoch in range(50):
    output = model(inputs)
    loss = criterion(output, labels)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    if epoch % 10 == 0 or epoch == 49:
        print(loss.item())


from torch.utils.data import Dataset, DataLoader

class ImageDataset(Dataset):
    def __init__(self, num_samples):
        # 读取前 num_samples 行图像数据（用户要求 800 行）
        images_df = pd.read_csv('/home/chenjian/Transformer/mnist_20x20_images.csv', header=None, nrows=num_samples)
        self.images = torch.tensor(images_df.values, dtype=torch.float32) / 255.0
        
        # 读取对应的标签数据
        labels_df = pd.read_csv('/home/chenjian/Transformer/mnist_20x20_labels.csv', header=None, nrows=num_samples)
        self.labels = torch.tensor(labels_df.values, dtype=torch.long).squeeze()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx] 

class ImageDataset_Test(Dataset):
    def __init__(self, num_samples):
        # 读取前 num_samples 行图像数据（用户要求 800 行）
        images_df = pd.read_csv('/home/chenjian/Transformer/mnist_20x20_images.csv', header=None, skiprows=num_samples)
        self.images = torch.tensor(images_df.values, dtype=torch.float32) / 255.0
        
        # 读取对应的标签数据
        labels_df = pd.read_csv('/home/chenjian/Transformer/mnist_20x20_labels.csv', header=None, skiprows=num_samples)
        self.labels = torch.tensor(labels_df.values, dtype=torch.long).squeeze()

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return self.images[idx], self.labels[idx] 


class MNISTClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(400, 128)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.fc3 = nn.Linear(64, 10)

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        x = self.fc3(x)
        return x

# image_dataset = ImageDataset(800)
# image_dataloader = DataLoader(image_dataset, batch_size = 10, shuffle = True, drop_last = True)

# mnist_model = MNISTClassifier()
# mnist_optimizer = torch.optim.Adam(mnist_model.parameters(), lr = 0.005)

# for epoch in range(50):
#     epoch_loss = 0.0

#     for batch_features, batch_labels in image_dataloader:
#         output = mnist_model(batch_features)
#         loss = criterion(output, batch_labels)
#         epoch_loss += loss.item()
#         mnist_optimizer.zero_grad()
#         loss.backward()
#         mnist_optimizer.step()
    
#     if epoch % 10 == 0:
#         print(f"Epoch {epoch}, MNIST Loss: {epoch_loss:.4f}")
# torch.save(mnist_model.state_dict(), "./model/num_model.pt")

image_test_dataset = ImageDataset_Test(800)
image_test_dataloader = DataLoader(image_test_dataset, batch_size = 10)
correct = 0
total = 0
load_module = MNISTClassifier()
load_module.load_state_dict(torch.load("./model/num_model.pt"))
load_module.eval()

with torch.no_grad():
    for batch_features, batch_labels in image_test_dataloader:
        output = load_module(batch_features)
        _, predicted = torch.max(output, 1)
        total += batch_labels.size(0)
        correct += (predicted == batch_labels).sum().item()
print(f"Accuracy: {correct / total:.4f}")
