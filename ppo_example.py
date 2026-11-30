import sys
import ppo.train

if __name__ == "__main__":
    # Convenience script for running ppo training
    # Equivalent to
    # python -m ppo.train --config configs/atari.json --env ale_py:BreakoutNoFrameskip-v4 --seed 1
    sys.exit(ppo.train.main())
