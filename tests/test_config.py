import os
import sys
import tempfile
import unittest
from typing import Optional
import warnings



sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ppo import PPOTrainerConfig, PPOTrainerTrainConfig, PPOTrainerPPOUpdateConfig, configsToJson, configsFromJson

class ConfigTest(unittest.TestCase):

    def test_collect_rollout_truncation(self):
        # Create test configs, and change some values so we know we're not getting defaults back
        config = PPOTrainerConfig()
        config.network = "test_network_name"
        trainConfig = PPOTrainerTrainConfig()
        trainConfig.rollout_steps = 17
        updateConfig = PPOTrainerPPOUpdateConfig()
        updateConfig.epochs = 11
        
        json = configsToJson(config, trainConfig, updateConfig)
        
        config_loaded, trainConfig_loaded, updateConfig_loaded = configsFromJson(json)
        
        self.assertEqual(config, config_loaded)
        self.assertEqual(trainConfig, trainConfig_loaded)
        self.assertEqual(updateConfig, updateConfig_loaded)

if __name__ == "__main__":
    unittest.main()
