import rclpy
import threading
import math
import yaml
import io
import os
import time
import numpy as np
import gymnasium as gym

from typing import Optional
from numpy.typing import NDArray
from rclpy.executors import MultiThreadedExecutor
from ros2_gym_bridge.sync_subscriber import SyncSubscriber
from ros2_gym_bridge.weight_publisher import WeightPublisher
from ros2_gym_bridge.process_manager import ProcessManager

from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from planner_interfaces.msg import Metrics
from planner_interfaces.msg import DynamicWeights

from ament_index_python.packages import get_package_share_directory

class AdaptivePlannerEnv(gym.Env):
    def __init__(self):
        super().__init__()

        ######### TBD PARAMS #########
        self._w_min = 0.1
        self._w_max = 10.0
        self._step_time = 2.0
        self._thr_cost = 60

        # Stagnation control
        self._EPS_V = 1e-3
        self._STAG_TIMEOUT = 10.0

        self._MAX_STEPS = 300

        self._RESTRICT_WEIGHT_VARIANCE = False
        self._MAX_WEIGHT_VAR = 0.5
        ##############################

        # Init stagnation time as None
        self._stag_start = None
        self.step_count = 0

        # Load default values
        self.scan : Optional[LaserScan] = None
        self.odom : Optional[Odometry] = None
        self.metrics : Optional[Metrics] = None

        yaml_file = os.path.join(
            get_package_share_directory('ros2_dwa_pso'),
            'config/params.yaml'
        )

        with io.open(yaml_file,'r') as stream:
            params = yaml.safe_load(stream)
            self.params = params['dwa_pso_planner']['ros__parameters']
        
        self._WEIGHTS_DEF = {
            'w_head': self.params['heading_weight'],
            'w_vel': self.params['velocity_weight'],
            'w_prog': self.params['progress_weight'],
            'w_clear': self.params['clearence_weight']
        }

        self.weights = self._WEIGHTS_DEF.copy()

        # Load ROS nodes
        rclpy.init(args=None)

        self.ss_node: SyncSubscriber = SyncSubscriber()
        self.pm_node: ProcessManager = ProcessManager()
        self.wp_node: WeightPublisher = WeightPublisher()

        # Set init weights for publisher node
        self.wp_node.weights = self._get_weights_msg(self.weights)

        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.ss_node)
        self.executor.add_node(self.pm_node)
        self.executor.add_node(self.wp_node)

        self.executor_thread = threading.Thread(
            target = self.executor.spin,
            daemon = True
        )

        self.executor_thread.start()

        # Observation Space
        VEL_LIMITS = {
            'v_max': self.params['limits.max_vel.linear'],
            'v_min': 0.0,
            'w_max': self.params['limits.max_vel.angular'],
            'w_min': -self.params['limits.max_vel.angular']
        }

        self.observation_space = gym.spaces.Dict(
            {
                'velocity': gym.spaces.Box(
                    low=np.array(
                        [VEL_LIMITS['v_min'], VEL_LIMITS['w_min']],
                        dtype=np.float32
                    ), 
                    high=np.array(
                        [VEL_LIMITS['v_max'], VEL_LIMITS['w_max']],
                        dtype=np.float32
                    ),
                    dtype=np.float32 
                ),
                'heading': gym.spaces.Box(
                    low=-math.pi,
                    high=math.pi,
                    shape=(1,),
                    dtype=np.float32
                ),
                'distance': gym.spaces.Box(
                    low=0.0,
                    high=np.inf,
                    shape=(1,),
                    dtype=np.float32
                ),
                'scan': gym.spaces.Box(
                    low=0.0,
                    high=10.0,
                    shape=(128,),
                    dtype=np.float32
                ),
            }
        )

        # Action Space
        self._ACT_LIMITS = self._calculate_action_limits(self._WEIGHTS_DEF)

        self.action_space = gym.spaces.Box(
            low=np.array(
                [v['min'] for v in self._ACT_LIMITS.values()],
                dtype=np.float32
            ),
            high=np.array(
                [v['max'] for v in self._ACT_LIMITS.values()],
                dtype=np.float32
            ),
            dtype=np.float32
        )

    def __del__(self):
        self.close()

    def _calculate_action_limits(self, w: dict) -> dict:
        wl = {}
        min_w = self._w_min
        max_w = self._w_max
        for key in w.keys():
            if self._RESTRICT_WEIGHT_VARIANCE:
                min_w = max(w[key] * (1 - self._MAX_WEIGHT_VAR), self._w_min)
                max_w = min(w[key] * (1 + self._MAX_WEIGHT_VAR), self._w_max)

            wl[key] = {
                'min': min_w - w[key],
                'max': max_w - w[key]
            }
            
        return wl

    def _get_obs(self):
        self.scan = self.ss_node.scan
        self.odom = self.ss_node.odom
        self.metrics = self.ss_node.metrics

        if self.metrics is None:
            dis_goal, theta_goal = self._calculate_metrics()
            return {
                'velocity': np.array(
                    [self.odom.twist.twist.linear.x,
                     self.odom.twist.twist.angular.z],
                    dtype=np.float32
                ),
                'heading': np.array(
                    [theta_goal],
                    dtype=np.float32
                ),
                'distance': np.array(
                    [dis_goal],
                    dtype=np.float32
                ),
                'scan': np.array(
                    self.scan.ranges,
                    dtype=np.float32
                )
            }
        else:
            return {
                'velocity': np.array(
                    [self.odom.twist.twist.linear.x,
                     self.odom.twist.twist.angular.z],
                    dtype=np.float32
                ),
                'heading': np.array(
                    [self.metrics.theta_goal],
                    dtype=np.float32
                ),
                'distance': np.array(
                    [self.metrics.dis_goal],
                    dtype=np.float32
                ),
                'scan': np.array(
                    self.scan.ranges,
                    dtype=np.float32
                )
            }

    def _get_info(self):
        if self.metrics is None:
            dis_goal, theta_goal = self._calculate_metrics()
            return {
                'x': self.odom.pose.pose.position.x,
                'y': self.odom.pose.pose.position.y,
                'v': self.odom.twist.twist.linear.x,
                'w': self.odom.twist.twist.angular.z,
                'theta': theta_goal,
                'occupancy': None,
                'goal_dis': dis_goal,
                'range_min': min(self.scan.ranges),
            }
        else:
            return {
                'x': self.odom.pose.pose.position.x,
                'y': self.odom.pose.pose.position.y,
                'v': self.odom.twist.twist.linear.x,
                'w': self.odom.twist.twist.angular.z,
                'theta': self.metrics.theta_goal,
                'occupancy': self.metrics.robot_clearence,
                'goal_dis': self.metrics.dis_goal,
                'range_min': min(self.scan.ranges),
            }

    def _get_weights_msg(self, w_dict: dict) -> DynamicWeights:
        return DynamicWeights(
            **{key: float(value) for key, value in w_dict.items()}
        )

    # Returns reward value + terminated flag
    def _get_reward(self, obs, info) -> tuple[float, bool]:
        if obs['distance'] <= self.params['eps_goal']:
            print("Goal reached. Terminating episode.")
            return 100.0, True

        if self._collision(info) or self._stagnation(info):
            print("Robot stuck. Terminating episode.")
            return -30.0, True

        return 0.0, False

    def _collision(self, info) -> bool:
        if info is None:
            return None
        if info['occupancy'] is None:
            return None
        
        # Check collision
        return bool(info['occupancy'] >= self._thr_cost)

    def _stagnation(self, info) -> bool:
        if info is None:
            return None

        # Robot moving --> not stagnated
        if abs(info['v']) > self._EPS_V:
            self._stag_start = None
            return False

        # Zero vel --> Init stagnation timer
        now = time.monotonic()
        if self._stag_start is None:
            self._stag_start = now

        return bool(now - self._stag_start >= self._STAG_TIMEOUT)

    def _total_shutdown(self):
        max_tries = 20
        for attempt in range(max_tries):
            if self.pm_node.kill_planner():
                break

            if attempt < max_tries - 1:
                time.sleep(1)
        else:
            raise RuntimeError(f'Failed to stop planner after {max_tries} attempts.')

        time.sleep(1)
        
        for attempt in range(max_tries):
            if self.pm_node.kill_bringup():
                break

            if attempt < max_tries - 1:
                time.sleep(1)
        else:
            raise RuntimeError(f'Failed to stop bringup after {max_tries} attempts.')

        time.sleep(2)

    def _calculate_metrics(self) -> tuple[float, float]:
        dx = self.params['goal_x'] - self.odom.pose.pose.position.x
        dy = self.params['goal_y'] - self.odom.pose.pose.position.y
        q = self.odom.pose.pose.orientation

        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y**2 + q.z**2)
        )

        dis_goal = math.hypot(dx, dy)
        theta_goal = math.atan2(dy, dx) - yaw
        theta_goal = math.atan2(math.sin(theta_goal), math.cos(theta_goal))

        return dis_goal, theta_goal

    def _map_actions(self, action: NDArray[np.float32]) -> dict:
        w = {}
        for i, (key, w_def) in enumerate(self._WEIGHTS_DEF.items()):
            w[key] = w_def + action[i]
            
        return w

    def navigate(self):
        if self.pm_node._bringup is not None:
            self.pm_node.run_planner()

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        print("Reseting simulation ...")
        self._total_shutdown()
        self.ss_node.clear_sync_state()

        max_tries = 20
        for attempt in range(max_tries):
            if self.pm_node.run_bringup():
                break

            if attempt < max_tries - 1:
                time.sleep(1)
        else:
            raise RuntimeError(f'Failed to start bringup after {max_tries} attempts.')

        # Wait for data to become available
        timeout = 80.0
        start = time.monotonic()
        try:
            while not self.ss_node.data_available:
                if not rclpy.ok():
                    raise RuntimeError("ROS shutdown while waiting for data")

                if time.monotonic() - start >= timeout:
                    raise RuntimeError(f'Waiting for data timed out after {timeout} seconds.')

                time.sleep(0.1)

            print("Data connection established.")
        except KeyboardInterrupt as exc:
            raise RuntimeError("Interrupted by Ctrl+C while waiting for data") from exc
        
        # Reset parameters
        self.step_count = 0
        self._stag_start = None
        self.weights = self._WEIGHTS_DEF.copy()
        self.wp_node.set_weights(
            self._get_weights_msg(self.weights)
        )

        obs = self._get_obs()
        info = self._get_info()

        return obs, info

    def step(self, action):
        self.weights = self._map_actions(action)

        weights_msg = self._get_weights_msg(self.weights)
        self.wp_node.set_weights(weights_msg)

        # Start of episode --> start navigation
        if self.step_count == 0:
            self.navigate()

        time.sleep(self._step_time) # Wait for selected time

        observation = self._get_obs()
        info = self._get_info()

        reward, terminated = self._get_reward(observation, info)

        self.step_count += 1
        if self.step_count >= self._MAX_STEPS:
            truncated = True
        else:
            truncated = False

        return observation, reward, terminated, truncated, info

    def close(self) -> None:
        try:
            self._total_shutdown()
        except:
            raise OSError("Could not shutdown the environment")
        finally:
            self.executor.shutdown()