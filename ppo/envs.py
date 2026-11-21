
from gymnasium.wrappers import DtypeObservation, RescaleObservation, ResizeObservation, GrayscaleObservation, FrameStackObservation, AtariPreprocessing
from typing import List, Callable, Dict, Optional

ENV_WRAPPERS: dict[str, Callable] = {}

def register_env_wrapper(name: str):
    def deco(fn):
        ENV_WRAPPERS[name] = fn
        return fn
    return deco

@register_env_wrapper("atari")
def atari_wrappers(env):
    env = AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=True,
        grayscale_obs=True,
        scale_obs=True,
    )
    env = FrameStackObservation(env, 4)
    return env

@register_env_wrapper("pong")
def pong_wrappers(env):
    env = AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=False,
        grayscale_obs=True,
        scale_obs=True,
    )
    env = FrameStackObservation(env, 4)
    return env

@register_env_wrapper("breakout")
def breakout_wrappers(env):
    env = AtariPreprocessing(
        env,
        noop_max=30,
        frame_skip=4,
        screen_size=84,
        terminal_on_life_loss=True,
        grayscale_obs=True,
        scale_obs=True,
    )
    env = FrameStackObservation(env, 4)
    return env

def get_env_callback(env_wrappers:list[str]):
    """Creates an environment wrapper function from a list of wrappers"""
    # Validate up front: the returned function may run inside an async env worker process, where errors are harder to read
    for wrapper_str in env_wrappers:
        if wrapper_str not in ENV_WRAPPERS:
            raise KeyError(f"Unknown env wrapper '{wrapper_str}'. Registered: {list(ENV_WRAPPERS)}. "
                           "Did you import the module that registers it?")
    wrappers = [ENV_WRAPPERS[w] for w in env_wrappers]

    def f(env):
        for wrapper in wrappers:
            env = wrapper(env)
        return env
    return f
