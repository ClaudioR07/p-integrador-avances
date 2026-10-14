"""Semillas explícitas y ejecución CPU determinista cuando los paquetes existan."""
import random
import importlib.util


def set_seed(seed, torch_enabled=False):
    random.seed(seed)
    if importlib.util.find_spec("numpy"):
        import numpy as np
        np.random.seed(seed)
    if torch_enabled:
        import torch
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
