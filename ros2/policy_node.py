"""ROS 2 (rclpy) node that runs the exported ONNX policy on the robot at 50 Hz.

Subscribes : /joint_states (sensor_msgs/JointState)   position, velocity, effort (= phase current)
             /actuator_temperature (std_msgs/Float64MultiArray)
             /task_state (std_msgs/Float64MultiArray)  task-specific part of the observation
Publishes  : /joint_position_targets (std_msgs/Float64MultiArray) -> actuator firmware PD

    ros2 run <your_pkg> policy_node --ros-args -p model:=policy_reach.onnx -p lo:="[-3.1,-2.6]" -p hi:="[3.1,2.6]"
"""
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


class PolicyNode(Node):
    def __init__(self):
        super().__init__("policy_node")
        self.declare_parameter("model", "policy_reach.onnx")
        self.declare_parameter("lo", [-3.1, -2.6])
        self.declare_parameter("hi", [3.1, 2.6])
        self.declare_parameter("temp_limit", 100.0)
        self.declare_parameter("incremental", True)   # reach policy: action = change of joint target
        self.sess = ort.InferenceSession(self.get_parameter("model").value, providers=["CPUExecutionProvider"])
        self.lo = np.array(self.get_parameter("lo").value)
        self.hi = np.array(self.get_parameter("hi").value)
        n = len(self.lo)
        self.q = self.qd = self.i = np.zeros(n)
        self.T, self.task, self.a_prev, self.q_des = np.full(n, 25.0), np.zeros(0), np.zeros(n), None
        self.create_subscription(JointState, "/joint_states", self.on_joints, 10)
        self.create_subscription(Float64MultiArray, "/actuator_temperature", lambda m: setattr(self, "T", np.array(m.data)), 10)
        self.create_subscription(Float64MultiArray, "/task_state", lambda m: setattr(self, "task", np.array(m.data)), 10)
        self.pub = self.create_publisher(Float64MultiArray, "/joint_position_targets", 10)
        self.create_timer(0.02, self.tick)

    def on_joints(self, msg):
        self.q, self.qd, self.i = np.array(msg.position), np.array(msg.velocity), np.array(msg.effort)

    def tick(self):
        inc = self.get_parameter("incremental").value
        if self.q_des is None:
            self.q_des = self.q.copy()
        # same layout as physai.envs.ActuatedEnv._obs (task_state carries the task-specific part)
        extra = [self.task, self.q_des - self.q] if inc else [self.task]
        obs = np.concatenate([self.q, 0.1 * self.qd, self.i / 18.0, (self.T - 25) / 50, self.a_prev] + extra)
        a = self.sess.run(None, {"obs": obs[None].astype(np.float32)})[0][0]
        if not np.all(np.isfinite(a)) or self.T.max() > self.get_parameter("temp_limit").value:
            a = self.a_prev                                   # safety: hold last command
        self.a_prev = np.clip(a, -1, 1)
        if inc:
            self.q_des = np.clip(self.q_des + 0.15 * self.a_prev, self.lo, self.hi)
        else:
            self.q_des = self.lo + (self.a_prev + 1) / 2 * (self.hi - self.lo)
        self.pub.publish(Float64MultiArray(data=self.q_des.tolist()))


def main():
    rclpy.init()
    rclpy.spin(PolicyNode())


if __name__ == "__main__":
    main()
