# 【单位四元数自检与归一化】
# 从灵巧手传感器读取到了一个未校准的姿态四元数 $q = \begin{bmatrix} 1.0, & 2.0, & 2.0, & 4.0 \end{bmatrix}$。
# 请编写一段 PyTorch 代码，计算其模长，并利用向量广播机制将其强制归一化为标准的单位旋转四元数。
import torch
q = torch.tensor([1.0, 2.0, 2.0, 4.0])
norm = torch.norm(q)
q_unit = q / norm
print("原始四元数:", q)
print("模长:", norm.item())
print("归一化后（单位）四元数:", q_unit)

# 【手动构建轴角四元数】
# 机械臂的末端夹爪需要围绕空间中的绝对 Y 轴（方向向量为 $\begin{bmatrix} 0, & 1, & 0 \end{bmatrix}$）
# 平滑旋转 $\theta = \frac{\pi}{3}$（60度）。
# 请使用 PyTorch 的 torch.cos 和 torch.sin，根据轴角转换四元数公式：
# 手动构建并打印出这个旋转四元数。
Y = torch.tensor([0, 1, 0])
theta = torch.tensor(torch.pi / 3)
q = torch.tensor([torch.cos(theta / 2), torch.sin(theta / 2) * Y[0],
    torch.sin(theta/ 2) * Y[1], torch.sin(theta/ 2)* Y[2]])
print("手动构建的旋转四元数:", q)


# 【激活自动求导】
# 创建一个形状为 $(2, 2)$ 的权重矩阵张量 $W$，初始值全为 2.0，并开启自动求导。
# 创建一个输入向量 $x = \begin{bmatrix} 1.0 \\ 3.0 \end{bmatrix}$（不求导）。
# 令输出 $y = W \times x$，若最终的痛苦指标（Loss）定义为 $L = \sum(y^2)$，
# 请手写代码触发反向传播，并打印出 $W$ 此时承载的梯度 $\nabla W$。

w = torch.full((2, 2), 2.0, requires_grad = True)
x = torch.tensor([
    [1.0],
    [3.0]
    ])
y = w @ x
loss = torch.sum(y**2)
loss.backward() # 触发反向传播
print("Loss 值:", loss.item())
print("W 的梯度:\n", w.grad)

# 【连续求导与排雷演练】
# 请编写一段代码，故意不清除梯度，让一个标量变量 $x = 3.0$ 
# 在一个循环体内对函数 $y = x^2$ 连续执行 3 次 .backward() 计算。
# 打印出每次的 x.grad，并在注释中解释为什么第三次输出的值不是 6.0，最后写出正确的清零代码。
x = torch.tensor(3.0, requires_grad = True)
for epoch in range(3):
    y = x ** 2
    y.backward()
    print(f"Epoch: {epoch}, x.grad: {x.grad.item():.4f}")
    x.grad.zero_()




#【不用大模型，纯手写线性回归自学闭环】
# 在现实中，机械臂关节电机的真实电流 $y$ 与传感器测得的力矩 $x$ 满足潜在的物理规律
# $y = 2.5x + 0.8$。
# 现在我们采集到了 5 组带噪声的实验数据：
# Python
# x_data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
# y_data = torch.tensor([3.3, 5.8, 8.3, 10.8, 13.3])
# 硬核限制：禁止使用 torch.nn 模块，禁止使用 torch.optim 优化器。
# 请你纯手工定义初始权重 $w = 0.0$（开启求导）和偏置 $b = 0.0$（开启求导）。
# 编写一个 for 循环训练 100 轮，在循环内部：
# 手写前向传播计算预测值 y_pred；手写计算均方误差损失 Loss = torch.mean((y_pred - y_data)2)；
# 触发反向传播；利用手动梯度更新公式修改 $w$ 和 $b$（学习率设为 0.02）；
# 手工将梯度归零。
# 请打印出第 1 轮、第 50 轮和第 100 轮的 Loss 变化，
# 以及最终模型自己“悟”出来的 $w$ 和 $b$ 分别是多少。
x_data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
y_data = torch.tensor([3.3, 5.8, 8.3, 10.8, 13.3])
w = torch.tensor(0.0, requires_grad = True)
b = torch.tensor(0.0, requires_grad = True)
for epoch in range(100):
    y_pred = w * x_data + b
    loss = torch.mean((y_pred - y_data) ** 2)
    loss.backward()
    
    with torch.no_grad():
        w -= 0.02 * w.grad
        b -= 0.02 * b.grad
        w.grad.zero_()
        b.grad.zero_()
    # # 使用 .data 直接操作底层数据，绕过计算图
    # w.data -= 0.02 * w.grad.data
    # b.data -= 0.02 * b.grad.data
    # w.grad.data.zero_()
    # b.grad.data.zero_()
        
    if epoch % 10 == 0:
        print(f"Epoch: {epoch}, Loss: {loss.item():.4f}, w: {w.item():.4f}, b:{b.item():.4f}")
print(f"最终模型的 Loss: {loss.item():.4f}, w: {w.item():.4f}, b: {b.item():.4f}")   

#【反向传播切断术：评估模式】
# 在机械臂挂机执行任务（推理阶段）时，我们只需要前向传播算轨迹，
# 如果后台还继续疯狂建计算图，显存很快就会被撑爆。
# 请用一行代码包裹你的前向传播逻辑，
# 使得包裹内部的所有矩阵运算彻底脱离 Autograd 的追踪，不产生任何梯度历史记录。
with torch.no_grad():
    y_pred = w * x_data + b
