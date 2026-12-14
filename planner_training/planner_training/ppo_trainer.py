#!/home/ktingos/.venvs/planner-ppo/bin/python

from planner_gym.adaptive_planner_env import AdaptivePlannerEnv
from planner_training.extractor_network import NavFeatExtractor
from stable_baselines3.common.callbacks import ProgressBarCallback
from stable_baselines3 import PPO

from planner_gym.wrappers import with_rollout_boundary
from planner_gym.wrappers import dynamic_reward

import gymnasium as gym

@with_rollout_boundary
@dynamic_reward
def create_env() -> gym.Env:
    return AdaptivePlannerEnv()

def main():
    ROLLOUT_STEPS = 600
    NUM_ROLLOUTS = 10

    env = create_env(rollout_steps=ROLLOUT_STEPS)

    model = PPO(
        policy = 'MultiInputPolicy',
        env = env,
        gamma=0.99,
        device='cpu',
        n_steps = ROLLOUT_STEPS,
        batch_size=60,
        n_epochs=10,
        policy_kwargs = {
            'features_extractor_class': NavFeatExtractor,
            'share_features_extractor': False,
            'net_arch': [],
            'log_std_init': -0.6931
        },
        verbose=1
    )

    try:
        model.learn(
            total_timesteps=ROLLOUT_STEPS * NUM_ROLLOUTS,
            progress_bar=True
        )
        model.save("planner_ppo")
    finally:
        env.close()

if __name__ == '__main__':
    main()