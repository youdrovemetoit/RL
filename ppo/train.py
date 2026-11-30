import argparse
import dataclasses
import os
import sys
import timeit

from . import config
from . import ppo

def updateConfigs(setupConfig, trainConfig, updateConfig, seed, env, device, total_steps, run_dir=None):
    """Applies CLI overrides on top of the loaded configs. None means 'keep the value from the file'."""
    if seed is not None:
        setupConfig = dataclasses.replace(setupConfig, seed=seed)
    if env is not None:
        setupConfig = dataclasses.replace(setupConfig, env_id=env)
    if device is not None:
        setupConfig = dataclasses.replace(setupConfig, device=device)
    if run_dir is not None:
        setupConfig = dataclasses.replace(setupConfig, run_dir=run_dir)
    if total_steps is not None:
        trainConfig = dataclasses.replace(trainConfig, total_steps=total_steps)

    return setupConfig, trainConfig, updateConfig

def main(argv=None):
    parser = argparse.ArgumentParser(description="Train using PPO")

    # python -m ppo.train --config configs/atari.json --env ale_py:BreakoutNoFrameskip-v4 --seed 1

    # Required config argument
    parser.add_argument("-c", "--config", type=str, required=True, help="Training config (JSON)")

    # Optional override args
    parser.add_argument("-s", "--seed", type=int, default=None, help="Seed override")
    parser.add_argument("-e", "--env", type=str, default=None, help="Environment id override")
    parser.add_argument("-d", "--device", type=str, default=None, help="Device override")
    parser.add_argument("-t", "--total_steps", type=int, default=None, help="Total steps override")
    parser.add_argument("--run_dir", type=str, default=None, help="Run directory override (checkpoints are written here)")
    parser.add_argument("-r", "--resume_from", type=str, default=None, help="Checkpoint path, or 'latest', to resume from")

    args = parser.parse_args(argv)

    # Read the config file
    if not os.path.isfile(args.config):
        parser.error(f"config file doesn't exist: {args.config}")

    with open(args.config) as f:
        setupConfig, trainConfig, updateConfig = config.configsFromJson(f.read())

    # Perform any overrides
    setupConfig, trainConfig, updateConfig = updateConfigs(
        setupConfig, trainConfig, updateConfig, args.seed, args.env, args.device, args.total_steps, args.run_dir)

    # Check we have an environment set
    if not setupConfig.env_id:
        parser.error("no env_id in the config file; pass one with --env")

    # Run the training
    start_time = timeit.default_timer()
    trainer = ppo.PPOTrainer(setupConfig)
    trainer.train(trainConfig, updateConfig, args.resume_from)
    elapsed = timeit.default_timer() - start_time
    
    print("Training complete")
    print("Elapsed: ", elapsed)

    return 0

if __name__ == "__main__":
    sys.exit(main())
