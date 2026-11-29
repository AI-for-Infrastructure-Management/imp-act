import jax

from imp_act.environments.environment_loader import EnvironmentLoader


class JaxRoadEnvironmentWrapper:
    """Wrapper of Jax RoadEnvironment for RL libraries compatibility"""

    def __init__(self, filename):
        self.jax_env = EnvironmentLoader(filename).to_jax()
        self.max_timesteps = self.jax_env.max_timesteps

        self.key = jax.random.PRNGKey(442)

    def reset(self):
        self.key, reset_key = jax.random.split(self.key)
        obs, self.state = self.jax_env.reset(reset_key)
        return obs

    def step(self, action):
        # Before this we might want to preprocess action to standardize to the numpy env
        self.key, step_key = jax.random.split(self.key)
        obs, self.state, reward, done, info = self.jax_env.step_env(
            step_key, self.state, action
        )
        return obs, reward, done, info
