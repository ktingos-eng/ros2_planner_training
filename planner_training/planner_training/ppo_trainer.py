#!/home/ktingos/.venvs/planner-ppo/bin/python

from planner_gym.adaptive_planner_env import AdaptivePlannerEnv
from planner_training.extractor_network import NavFeatExtractor
from planner_training.wrappers import with_rollout_boundary
from stable_baselines3.common.callbacks import ProgressBarCallback
from stable_baselines3 import PPO

import gymnasium as gym

@with_rollout_boundary
def create_env() -> gym.Env:
    return AdaptivePlannerEnv()

def main():
    ROLLOUT_STEPS = 600
    NUM_ROLLOUTS = 10

    env = create_env(rollout_steps=ROLLOUT_STEPS)

    model = PPO(
        policy = 'MultiInputPolicy',
        env = env,
        device='cpu',
        n_steps = ROLLOUT_STEPS,
        batch_size=60,
        n_epochs=10,
        policy_kwargs = {
            'features_extractor_class': NavFeatExtractor,
            'net_arch': []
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