import numpy as np

class RunningMeanStd:
    """Used to normalise rewards and observations.
    Note: gym has a wrapper that does this, gym.Wrappers.NormalizeReward
    but we do it manually to show how it's done
    """
    def __init__(self, shape):
        self.mean = np.zeros(shape)
        self.var = np.ones(shape)
        self.count = 1e-4  # small epsilon to avoid div-by-zero

    def update(self, x):
        # Welford's online algorithm — numerically stable running variance
        batch_mean = x.mean(axis=0)
        batch_var = x.var(axis=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta**2 * self.count * batch_count / tot_count
        self.mean = new_mean
        self.var = M2 / tot_count
        self.count = tot_count

    def state_dict(self):
        return {"mean": self.mean.copy(), "var": self.var.copy(), "count": self.count}

    def load_state_dict(self, d):
        self.mean, self.var, self.count = d["mean"].copy(), d["var"].copy(), d["count"]
