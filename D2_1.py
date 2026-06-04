# 【类与属性】 创建一个名为 RobotJoint（机器人关节）的类。
# 要求在构造函数 __init__ 中初始化两个属性：joint_id（整数）和 angle（浮点数，默认值为 0.0）。

# 【实例方法】 为上面的 RobotJoint 类添加一个方法 rotate(self, degrees)。
# 调用该方法时，传入一个角度值，使该关节的 angle 增加对应的度数，并打印出当前关节的最新角度。
class RobotJoint:
    def __init__(self, joint_id: int, angle: float = 0.0):
        self.joint_id = joint_id
        self.angle = angle
    def rotate(self, degrees):
        self.angle += degrees
        print(f"关节{self.joint_id}的角度已更新为{self.angle}度")

#【类的继承与限制】 继承 RobotJoint 类创建一个子类 RevoluteJoint（旋转关节）。
# 为其增加两个新属性：max_limit = 90.0 和 min_limit = -90.0。
# 重写 rotate 方法：如果旋转后的角度超过这个闭区间范围，则拒绝旋转，打印一条错误警告，且保持原角度不变。
class RevoluteJoint(RobotJoint):
    def __init__(self, joint_id: int, angle: float = 0):
        super().__init__(joint_id, angle)
        self.max_limit = 90.0
        self.min_limit = -90.0
    def rotate(self, degrees):
        if self.angle + degrees > self.max_limit or self.angle + degrees < self.min_limit:
            print(f"关节{self.joint_id}的角度超出范围，无法旋转")
            return
        super().rotate(degrees)
# 【魔术方法】 编写一个 RobotState（机器人状态）类，包含 [x, y, z] 位置列表。
# 实现魔术方法 __str__，使得当你执行 print(robot_state_instance) 时，
# 终端能优雅地输出："Robot is at Position: X=..., Y=..., Z=..."。        
class RobotState:
    def __init__(self, index: list[float]) -> None:
        self.index = index
    def __str__(self):
        return f"Robot is at Position: X={self.index[0]}, Y={self.index[1]}, Z={self.index[2]}"
robot_state_instance = RobotState([1.0, 2.0, 3.0])
print(robot_state_instance)

#【高内聚封装】 编写一个 Controller（控制器）类，包含一个私有属性 __firmware_version = "v1.0.2"（使用双下划线）。
# 利用 Python 的 @property 装饰器，让外部只能读取该固件版本，而无法直接直接从外部篡改它。
class Controller:
    def __init__(self, firmware_version: str = "v1.0.2"):
        self.__firmware_version = firmware_version

    @property
    def firmware_version(self):
        return self.__firmware_version

controller_instance = Controller()
print(controller_instance.firmware_version)





