#1. 【显存催动】 请编写一段 PyTorch 代码，自动检测当前电脑是否有可用的 NVIDIA GPU。
# 如果有，创建一个形状为 $(3, 3)$ 的全 1 张量并直接初始化在 GPU 显存中；
# 如果没有，则初始化在 CPU 中并打印警告。
import torch
import numpy as np

if torch.cuda.is_available():
    T = torch.ones(3, 3)
    T_gpu = T.to("cuda")
else:
    T = torch.ones(3, 3)
    print("warning")

#2. 【零拷贝互转】 定义一个 NumPy 数组 A = np.array([1.0, 2.0, 3.0])。
# 请用最快、不额外占用内存的方式将其转换为 PyTorch Tensor B。
# 接着修改 B[0] = 99.0，打印原数组 A，观察并解释发生了什么。
A = np.array([1.0, 2.0, 3.0])
B = torch.from_numpy(A)
B[0] = 99.0
print(A)

#【手动构建绕 Z 轴旋转矩阵】 机器人绕 Z 轴旋转了 $\theta = \frac{\pi}{4}$ （45度）。
# 请使用 PyTorch 的 torch.cos 和 torch.sin 编写代码，手动构建一个 $3 \times 3$ 的绕 Z 轴旋转矩阵 $R_z$：
theta = torch.pi/4
theta = torch.tensor(theta)
R_Z = torch.zeros(3, 3)
R_Z[0][0] = torch.cos(theta)
R_Z[0][1] = -torch.sin(theta)
R_Z[1][0] = -R_Z[0][1]
R_Z[1][1] = R_Z[0][0]
R_Z[2][2] = 1

#4. 【相机感知坐标旋转】 承接第 3 题。
# 机器人的相机检测到一个目标物块，在相机本地坐标系下的坐标为 $P_{cam} = \begin{bmatrix} 1.0 \\ 0.0 \\ 2.0 \end{bmatrix}$ （形状为 $(3, 1)$ 的列向量）。
# 已知相机相对于机器人基座坐标系仅仅绕 Z 轴旋转了 45 度。
# 请使用 PyTorch 的矩阵乘法 @，计算出该目标物块在机器人基座坐标系下的坐标 $P_{base}$ （公式： $P_{base} = R_z \times P_{cam}$ ）。
P_cam = torch.tensor([
    [1.0],
    [0.0],
    [3.0]
])
P_base = R_Z @ P_cam

#5. 【正交性自检】 在线性代数中，旋转矩阵是正交矩阵，满足 $R \times R^T = I$ （单位阵）。
# 请用 PyTorch 代码验证你在第 3 题中创建的旋转矩阵 $R_z$ 是否满足这一性质
# （将 $R_z$ 与它的转置矩阵相乘，看结果是否高度接近一个 $3 \times 3$ 的单位阵）。

print(R_Z @ R_Z.T)
print(torch.det(R_Z @ R_Z.T))

#6. 【传感器数据重塑】 灵巧手（Dexterous Hand）的 4 根手指上各有 3 个触觉传感器，每个传感器传回 $[x, y, z]$ 三轴的受力数据。
# 现在接收到一个扁平的一维张量 force_raw = torch.arange(36, dtype=torch.float32)。
# 请将其通过一行代码重塑（Reshape）为形状为 $(4, 3, 3)$ 的三维张量，使其维度语义明确对应为 (手指编号, 传感器编号, 力矩轴)。
force_raw = torch.arange(36, dtype=torch.float32)
force_raw = force_raw.reshape(4, 3, 3)
print(force_raw.shape)

#7. 【欧拉角矩阵合成（硬核挑战）】
# 已知机械臂末端先后绕 X 轴旋转了 $\alpha=0.1$ 弧度，绕 Y 轴旋转了 $\beta=0.2$ 弧度。
# 绕 X 轴和 Y 轴的旋转矩阵公式分别为：
# 请在 PyTorch 中分别创建这两个矩阵，并计算出总的复合旋转矩阵 $R_{total} = R_y \times R_x$。
R_x = torch.zeros(3, 3)
R_y = torch.zeros(3, 3)
cos_alf = torch.cos(torch.tensor(0.1))
sin_alf = torch.sin(torch.tensor(0.1))

cos_bet = torch.cos(torch.tensor(0.2))
sin_bet = torch.sin(torch.tensor(0.2))

R_x[0, 0] = 1
R_x[1, 1] = cos_alf
R_x[1, 2] = -sin_alf
R_x[2, 1] = sin_alf
R_x[2, 2] = cos_alf

R_y[0, 0] = cos_bet
R_y[0, 2] = sin_bet
R_y[1, 1] = 1
R_y[2, 0] = -sin_bet
R_y[2, 2] = cos_bet

R_total = R_y @ R_x


#8. 【点云批量姿态变换】 激光雷达扫描到了 5 个空间点，在 PyTorch 中表示为形状 $(5, 3)$ 的张量：points = torch.rand(5, 3)。
# 现在整个机器人发生了旋转，旋转矩阵为第 7 题算出的 $R_{total}$ （形状为 $3 \times 3$ ）。
# 请利用矩阵转置与乘法，一行代码让这 5 个点同时完成旋转变换（提示：注意矩阵相乘的转置匹配，结果形状应仍为 $(5, 3)$ ）。
points = torch.rand(5, 3)
points =  points @ R_total.T 

# 9. 【力矩轴独立提取】 一个多六自由度机械臂在一段时间内产生了形状为 $(100, 6)$ 的传感器数据张量
# （100 个时间步，前 3 列是位置 $X, Y, Z$，后 3 列是力矩 $F_x, F_y, F_z$）。
# 请使用切片语法，优雅地提取出所有时间步下的力矩数据，输出张量的形状应为 $(100, 3)$。
matrix = torch.randn(100, 6)
force = matrix[:, 3:]
print(force.shape)

import time

#10. 【算力觉醒：CPU vs GPU 速度大比拼】 创建一个形状为 $(10000, 10000)$ 的随机浮点数张量。
matrix = torch.randn(10000, 10000)

# CPU timing
start_cpu = time.time()
result_cpu = matrix @ matrix
end_cpu = time.time()
cpu_time = end_cpu - start_cpu

# GPU timing
if torch.cuda.is_available():
    matrix_gpu = matrix.to("cuda")
    torch.cuda.synchronize()
    start_gpu = time.time()
    result_gpu = matrix_gpu @ matrix_gpu
    torch.cuda.synchronize()
    end_gpu = time.time()
    gpu_time = end_gpu - start_gpu
    print(f"CPU time: {cpu_time:.4f} seconds")
    print(f"GPU time: {gpu_time:.4f} seconds")
    print(f"GPU is {cpu_time/gpu_time:.2f}x faster than CPU")
else:
    print("CUDA is not available on this system.")
# matrix = torch.randn(10000, 10000)
# matrix @ matrix
# matrix_gpu = matrix.to("cuda")
# matrix_gpu @ matrix_gpu

