import csv, os
from collections import deque
import shutil
from torch.utils.tensorboard import SummaryWriter

class Logger:
    def __init__(self, log_dir: str, resume_step: int | None, recent_window:int = 20):
        if resume_step is None and os.path.exists(log_dir):
            # Clear the old log directory if not resuming
            shutil.rmtree(log_dir)
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir, purge_step=resume_step) # deletes any events previously recorded after resume_step, eg. on crash
        self.recent = deque(maxlen=recent_window)
        self.episodes_path = os.path.join(log_dir, "episodes.csv")
        self._open_episode_csv(resume_step)
    
    def log_episodes(self, rollout_start_step: int, episode_stats):
        for ret, length, offset in episode_stats:
            step = rollout_start_step + offset
            self.writer.add_scalar("charts/episodic_return", ret, step)
            self.writer.add_scalar("charts/episodic_length", length, step)
            self._csv.writerow([step, ret, length])
            self.recent.append(ret)
        self._file.flush()  # write immediately to guard against crashes
    
    def log_update(self, step: int, ppo_logs: dict, lr: float, sps: float):
        for k, v in ppo_logs.items():
            self.writer.add_scalar(f"losses/{k}", v, step)
        self.writer.add_scalar("charts/learning_rate", lr, step)
        self.writer.add_scalar("charts/SPS", sps, step)
    
    def close(self):
        self.writer.close()
        self._file.close()
    
    def _open_episode_csv(self, resume_step):
        if resume_step is not None and not os.path.exists(self.episodes_path):
            print(f"Cannot resume from missing log file: {self.episodes_path}")
            resume_step = None
        
        if resume_step is None:
            # Create new file with appropriate csv header
            self._file = open(self.episodes_path, "w", newline="")
            self._csv = csv.writer(self._file)
            self._csv.writerow(["step", "return", "length"])
        else:
            # Open the file, read the existing rows
            with open(self.episodes_path, "r", newline="") as f:
                rows = list(csv.reader(f))
            # Trim rows up to resume step
            header, data = rows[0], rows[1:]
            trim_rows = [header] + [r for r in data if int(r[0]) <= resume_step]
            with open(self.episodes_path, "w", newline="") as f:
                cw = csv.writer(f)
                cw.writerows(trim_rows)
            # Reopen file for appending
            self._file = open(self.episodes_path, "a", newline="")
            self._csv = csv.writer(self._file)
