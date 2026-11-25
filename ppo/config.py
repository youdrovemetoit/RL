from dataclasses import dataclass, field
import dataclasses
import json
from typing import List, Callable, Dict, Optional

DEFAULT_DEVICE="cpu"

@dataclass(slots=True)
class PPOTrainerConfig:
    """Basic parameters for the PPOTrainer class
    """
    env_id: str = ""
    num_envs: int = 1
    async_envs: bool = False
    seed: int = 0
    device: str = DEFAULT_DEVICE
    run_dir: Optional[str] = None
    network: str = "simple" # Creates a registered network type by the given name
    network_kwargs: dict = field(default_factory=dict) # eg. {"hidden":128}
    env_wrappers: list[str] = field(default_factory=list) # Applies envs in order, eg ["record_stats", "atari"]

@dataclass(slots=True)
class PPOTrainerTrainConfig:
    """Common RL training paramters
    """
    total_steps: int = 50_000
    rollout_steps: int = 512
    verbose: bool = True
    lr: float = 2.5e-4
    adam_eps: float = 1e-8
    normalise_reward: bool = False
    normalise_observations: bool = False
    obs_clip: Optional[float] = 10.0 # None disables clipping
    gamma: float = 0.99
    checkpoint_every: Optional[int] = None

@dataclass(slots=True)
class PPOTrainerPPOUpdateConfig:
    """PPO focused training parameters
    """
    clip_eps: float = 0.2
    epochs: int = 4
    minibatch_size: int = 64
    norm_adv: bool = True
    clip_vloss: bool = True
    max_grad_norm: float = 0.5
    ent_coef: float = 0.01
    target_kl: Optional[float] = None
    lam: float = 0.95    
    vf_coef: float = 0.5

def configsToJson(config: PPOTrainerConfig, trainConfig: PPOTrainerTrainConfig, updateConfig: PPOTrainerPPOUpdateConfig):
    json_data = {
        "config": dataclasses.asdict(config),
        "trainConfig": dataclasses.asdict(trainConfig),
        "updateConfig": dataclasses.asdict(updateConfig)
    }
    
    out = json.dumps(json_data, indent=2)
    return out

def configsFromJson(json_str):
    j = json.loads(json_str)
    config = PPOTrainerConfig(**j["config"])
    trainConfig = PPOTrainerTrainConfig(**j["trainConfig"])
    updateConfig = PPOTrainerPPOUpdateConfig(**j["updateConfig"])
    return config, trainConfig, updateConfig
