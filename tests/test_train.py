import os
import sys
import tempfile
import unittest

import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ppo import PPOTrainerConfig, PPOTrainerTrainConfig, PPOTrainerPPOUpdateConfig, configsToJson
from ppo.train import updateConfigs, main

class TrainTest(unittest.TestCase):

    def test_update_configs(self):
        # Create test configs, and change some values so we know we're not getting defaults back
        config = PPOTrainerConfig()
        trainConfig = PPOTrainerTrainConfig()
        updateConfig = PPOTrainerPPOUpdateConfig()

        seed = 1337
        env_id = "TestEnv"
        device = "TestDevice"
        total_steps = 1234

        config, trainConfig, updateConfig = updateConfigs(config, trainConfig, updateConfig, seed, env_id, device, total_steps)

        self.assertEqual(config.seed, seed)
        self.assertEqual(config.env_id, env_id)
        self.assertEqual(config.device, device)
        self.assertEqual(trainConfig.total_steps, total_steps)

    def test_update_configs_partial(self):
        # Each override must be independent: setting one must not touch the others
        default_steps = PPOTrainerTrainConfig().total_steps

        config, trainConfig, _ = updateConfigs(
            PPOTrainerConfig(), PPOTrainerTrainConfig(), PPOTrainerPPOUpdateConfig(),
            seed=None, env=None, device="cuda", total_steps=None)
        self.assertEqual(config.device, "cuda")
        self.assertEqual(trainConfig.total_steps, default_steps)

        config, trainConfig, _ = updateConfigs(
            PPOTrainerConfig(), PPOTrainerTrainConfig(), PPOTrainerPPOUpdateConfig(),
            seed=None, env=None, device=None, total_steps=999)
        self.assertEqual(config.device, PPOTrainerConfig().device)
        self.assertEqual(trainConfig.total_steps, 999)

    def test_main(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Small, fast config. The env and seed are deliberately left at defaults so the CLI has to set them
            config = PPOTrainerConfig(num_envs=1)
            trainConfig = PPOTrainerTrainConfig(rollout_steps=64, verbose=False)
            updateConfig = PPOTrainerPPOUpdateConfig()

            config_path = os.path.join(tmp, "test.json")
            with open(config_path, "w") as f:
                f.write(configsToJson(config, trainConfig, updateConfig))

            args = ["-c", config_path, "-e", "CartPole-v1", "-s", "2", "-t", "256", "--run_dir", tmp]
            self.assertEqual(main(args), 0)

            # The final checkpoint should be under the overridden run_dir/env/seed
            checkpoint_path = os.path.join(tmp, "checkpoints", "CartPole-v1", "seed_2", "checkpoint_final.pt")
            self.assertTrue(os.path.isfile(checkpoint_path))

            # And the config the trainer actually used should contain the CLI overrides
            saved = torch.load(checkpoint_path, weights_only=False)["config"]
            self.assertEqual(saved["config"]["env_id"], "CartPole-v1")
            self.assertEqual(saved["config"]["seed"], 2)
            self.assertEqual(saved["trainConfig"]["total_steps"], 256)

    def test_main_missing_config(self):
        # argparse's parser.error exits with code 2
        with self.assertRaises(SystemExit) as cm:
            main(["-c", "does_not_exist.json"])
        self.assertNotEqual(cm.exception.code, 0)

    def test_main_missing_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            config_path = os.path.join(tmp, "no_env.json")
            with open(config_path, "w") as f:
                f.write(configsToJson(PPOTrainerConfig(), PPOTrainerTrainConfig(), PPOTrainerPPOUpdateConfig()))
            with self.assertRaises(SystemExit) as cm:
                main(["-c", config_path])
            self.assertNotEqual(cm.exception.code, 0)

if __name__ == "__main__":
    unittest.main()
