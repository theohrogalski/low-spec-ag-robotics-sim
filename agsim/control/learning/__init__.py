"""Learning-based control (OWNER: control-learning team).

Light at import time: torch is imported only by the submodules that need it.
  pick_env      vectorised pick micro-environment (numpy)
  expert        scripted expert + demo collection
  ppo           PPO (GAE, clipping, entropy) + actor-critic
  sanity_envs   bandit / linear-quadratic oracle envs for PPO verification
  diffusion     DDPM/DDIM diffusion policy
  datasets      recorder-format demo datasets (runs/<run>/dataset/*.npz)
  vla_model     tiny vision-language-action transformer + tokenizers
  vla_data      synthetic image/instruction/action data
  vla_adapters  VLA backend adapters (builtin, openvla_http, openpi, lerobot)
  checkpoint    save/load helpers (models/)
"""
