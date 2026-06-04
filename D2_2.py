#【单位阵创建】 使用 NumPy 创建一个 $4 \times 4$ 的单位矩阵（Identity Matrix），
# 并将它的数据类型指定为 np.float32。
from math import degrees
import numpy as np
from sympy import matrix_multiply_elementwise, tensor
identity_matrix = np.eye(4, dtype = np.float32)

#【角度弧度转换】 机器人关节数组通常采用弧度制。
# 给定一个 6 自由度机械臂的角度数组 degrees = np.array([0, 45, 90, 0, -45, 180])，
# 请用一行 NumPy 代码将其全部转换为弧度制（不准用 for 循环）。
degrees = np.array([0, 45, 90, 0, -45, 180])
radians = np.radians(degrees)

#【点云矩阵初始化】 虚拟激光雷达传回了 5 个三维空间点。
# 请创建一个形状为 $(5, 3)$ 的随机浮点数矩阵来代表这 5 个点，数值范围在 -1.0 到 1.0 之间。
points = np.random.uniform(-1.0, 1.0, (5, 3))

# 【三维切片 - 纵向提取】 承接第 8 题，
# 请用切片语法，提取出这 5 个点中，第 2 到第 4 个点（即索引为 1, 2, 3 的行）的 Z 轴坐标（即最后一列），
# 输出应该是一个形状为 $(3,)$ 的一维数组。
z_coords = points[1:4, 2]
print(z_coords)

#【矩阵局部修改】 创建一个 $3 \times 3$ 且全为 1 的矩阵。
# 请用索引操作，将该矩阵最中心的那个元素（第 1 行第 1 列）的值修改为 0。
matrix = np.ones(3)
matrix = np.ones((3, 3))
matrix[1, 1] = 0

#【齐次坐标拼接】 在机器人学中，三维位置向量通常要变成四维齐次坐标（末尾加 1）。
# 给定一个位置列向量 P = np.array([[1.5], [2.0], [-0.5]])（形状为 $(3, 1)$），
# 请使用 np.vstack 或 np.concatenate 在其底部拼接一个 [[1.0]]，
# 使其变成形状为 $(4, 1)$ 的齐次向量。
P = np.array([[1.5], [2.0], [-0.5]])
homogeneous_vector = np.vstack((P, [[1.0]]))
homogeneous_vector = np.concatenate((P, [[1.0]]), axis=0)

#【硬核矩阵乘法】 
# 请写出计算 $T \times P$ 的代码（注意：严禁使用 * 运算符）。
T = np.array([[1, 0, 0, 0.5],
              [0, 1, 0,  0.0],
              [0, 0, 1, -0.2],
              [0, 0, 0,  1.0]])
P = np.array([[1.0], [1.0], [1.0], [1.0]])
result = T @ P


#【矩阵转置】 快速创建一个形状为 $(3, 4)$ 的任意整数矩阵，
# 并在下一行代码中直接获取它的转置矩阵（使其形状变为 $(4, 3)$）。
matrix = np.random.randint(0, 10, (3,4))
print(matrix.shape)
matrix_T = matrix.T

# 【矩阵求逆】 给定一个旋转/缩放关联矩阵 A = np.array([[2, 1], [1, 2]])，
#  请使用 NumPy 的线性代数子库（linalg）计算并打印出该矩阵的逆矩阵 $A^{-1}$。

A = np.array([[2, 1], [1, 2]])
A_inv = np.linalg.inv(A)

# 【形状改变 Reshape】 深度学习模型常把一维扁平数据还原。
# 请将一个包含 12 个元素的一维数组 arr = np.arange(12)，转换为一个形状为 $(3, 4)$ 的二维矩阵。
arr = np.arange(12)
arr = arr.reshape(3, 4)
print(arr)

#【维度扩展 Expand Dims】 图像输入进多模态大模型前必须增加 Batch（批次）维度。
# 你现在有一个形状为 $(3, 256, 256)$ 的图像张量（代表通道、高、宽），
# 请用一行代码在其最前方增加一个维度，使其形状变为 $(1, 3, 256, 256)$。
img = np.random.randn(3, 256, 256)
img = np.expand_dims(img, axis=0)

# 【无敌广播机制】 
# 这是一个由 1000 个点组成的三维点云矩阵，形状为 $(1000, 3)$：cloud = np.random.rand(1000, 3)。
# 现在机械臂整体平移了，需要让这 1000 个点在 X 轴上全部加 1.5，Y 轴上全部减 0.8，Z 轴保持不变。
# 请利用广播机制，用一行极简的代码完成这 1000 个点的坐标更新。
cloud = np.random.rand(1000, 3)
transform = np.array([1.5, -0.8, 0])
cloud = cloud + transform


#【统计与最值】 机械臂带有 10 次历史力矩传感器读数，形成一个 $(10, 3)$ 的矩阵。
# 分别找出3个轴最大力矩值，以及各自最大值所处的行索引

matrix = np.random.rand(10,3)
max_values = np.max(matrix, axis=0)
max_indices = np.argmax(matrix, axis=0)
print("每个轴上的最大力矩值：", max_values)
print("每个最大值发生在第几行：", max_indices)

#【掩码滤噪（Masking）】 深度相机传回了一组一维距离数据 depths = np.array([1.2, 5.5, 0.4, 7.2, 3.1, 8.0, 2.3])。
# 在具身智能中，超过 5 米的视距通常被视为噪声。
# 请使用布尔型索引（Masking），用一行代码将所有大于 5.0 的数值强制重置为 0.0。
depths = np.array([1.2, 5.5, 0.4, 7.2, 3.1, 8.0, 2.3])
mask = depths > 5.0
depths[mask] = 0.0
print(depths)