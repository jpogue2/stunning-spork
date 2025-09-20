import numpy as np
# TODO: load VibeVoice 1.5B from HF or GitHub and synthesize
def generate(text: str, sr: int, seconds: int):
    return np.zeros(sr*seconds, dtype=np.float32)
