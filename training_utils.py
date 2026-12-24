"""Small runtime helpers; no dependency on the CLI or dataset."""
from contextlib import contextmanager
from copy import deepcopy
import os
import torch


def atomic_save(payload, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    temporary = path + '.tmp'
    torch.save(payload, temporary)
    os.replace(temporary, path)


class ModelEMA:
    def __init__(self, model, decay):
        if not 0 <= decay < 1:
            raise ValueError('ema_decay must be in [0, 1)')
        self.decay = decay
        self.model = deepcopy(model).eval() if decay else None
        if self.model is not None:
            self.model.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model):
        if self.model is None:
            return
        self.updates += 1
        # Bias-free fast start; a fixed .995 would lag most of a short trial.
        decay = min(self.decay, (1 + self.updates) / (10 + self.updates))
        torch._foreach_lerp_(list(self.model.parameters()), list(model.parameters()), 1 - decay)
        for target, source in zip(self.model.buffers(), model.buffers()):
            target.copy_(source)

    @contextmanager
    def apply(self, model):
        if self.model is None:
            yield
            return
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.model.state_dict())
        try:
            yield
        finally:
            model.load_state_dict(backup)


@contextmanager
def fixed_torch_seed(seed, device):
    dev = torch.device(device)
    devices = [dev.index if dev.index is not None else torch.cuda.current_device()] if dev.type == 'cuda' else []
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(dev):
                torch.cuda.manual_seed(seed)
        yield
