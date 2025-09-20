import numpy as np
# TODO: import VoxCPM pipeline per repo instructions
def generate(text: str, sr: int, seconds: int):
    # TODO: call VoxCPM TTS -> np.float32 mono @ sr
    # placeholder: return silence of correct length
    return np.zeros(sr*seconds, dtype=np.float32)
