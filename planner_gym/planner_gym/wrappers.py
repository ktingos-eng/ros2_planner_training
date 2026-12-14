import gymnasium as gym
import math

from functools import wraps
from collections.abc import Callable
from typing import Optional, Final

'''
Rollout Boundary Truncation (RBT) Wrapper
Stops the running episode and resets the environment
when maximum allowed experience has been aqcuired.

rollout_steps: Maximum allowed rollouts (experience)
total_step_count: Total step counter during experience acquisition 
'''
class RbtWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env, rollout_steps: int):
        super().__init__(env)
        self.rollout_steps = rollout_steps
        self.total_step_count = 0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.total_step_count += 1

        if self.total_step_count == self.rollout_steps:
            self.total_step_count = 0

            if not terminated and not truncated:
                truncated = True
                info = {**info, "rollout_boundary": True}

            print(f"Reached {self.total_step_count} steps; Truncating episode.")

        return obs, reward, terminated, truncated, info

def with_rollout_boundary(fun: Callable[[], gym.Env]):
    @wraps(fun)
    def create_env_with_rbt(rollout_steps: int = 600):
        env = fun()
        return RbtWrapper(env, rollout_steps=rollout_steps)
    return create_env_with_rbt

'''
Dybamic Reward Wrapper
Utilize dynamic terminal reward based on; x = robot path / inital goal distance
Utilize conditional intermediate reward based on robot immobilization

Terminal reward:
Defined in [R_min, R_max].
Linear scaling up to a selected (x_b, R_b) point.
Exponential scaling beyond, converging asymptotically to R_min.

Intermediate reward:
If robot is moving, remains 0.
If robot stopped while previously moving, -0.1.
'''
class DynamicRewardWrapper(gym.Wrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)

        # TBD params
        ####################
        self.reward_max: Final[float] = 100.0
        self.reward_min: Final[float] = 1.0
        self.ratio_breakpoint: Final[float] = 2.0
        self.reward_breakpoint: Final[float] = 70.0
        ####################

        self._EPS_V = 1e-3
        self._EPS_W = 1e-3

        self.d0 = 0.0
        self.path = 0.0

        self.last_info: Optional[dict] = None

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        obs, info = self.env.reset()
        
        self.last_info = info.copy()
        self.d0 = info['goal_dis']
        self.path = 0.0

        return obs, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        ROBOT_STOPPED: bool = (abs(info['v']) < self._EPS_V) and (abs(info['w']) < self._EPS_W)

        self.path += math.dist(
            [info['x'], info['y']],
            [self.last_info['x'], self.last_info['y']]
        )

        if reward == 0:
            if abs(self.last_info['v']) > self._EPS_V and ROBOT_STOPPED:
                reward -= 0.1

        if terminated:
            if reward > 0:
                reward = self.multi_stage_reward(
                    self.path / self.d0
                )

        self.last_info = info.copy()

        return observation, reward, terminated, truncated, info

    def multi_stage_reward(self, x: float) -> float:
        R_max = self.reward_max
        R_min = self.reward_min
        R_b = self.reward_breakpoint
        x_b = self.ratio_breakpoint

        s1 = abs(R_max - R_b)/(x_b)
        s2 = s1 / abs(R_b - R_min)

        if x <= x_b:
            return R_max - s1 * x
        
        return R_min + (R_b - R_min) * math.exp(- s2 * (x - x_b))

def dynamic_reward(fun: Callable[[], gym.Env]):
    @wraps(fun)
    def create_env_with_dynamic_reward():
        env = fun()
        return DynamicRewardWrapper(env)
    return create_env_with_dynamic_reward