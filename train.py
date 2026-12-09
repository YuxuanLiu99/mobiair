import copy
import math

import torch

from utils import set_seeds


def setup_cpu(seed):
    set_seeds(seed)
    torch.set_num_threads(1)


class Trainer:
    def __init__(self, model, optimizer=None):
        self.model = model
        self.optimizer = optimizer

    def fit(self, loader, epochs, batch_loss, validation_loss, checkpoint):
        if epochs < 1:
            raise ValueError("Training requires at least one epoch")
        best_loss = math.inf
        best_state = None
        for epoch in range(1, epochs + 1):
            self.model.train()
            train_loss = 0.0
            for batch in loader:
                self.optimizer.zero_grad()
                loss = batch_loss(self.model, batch)
                if not torch.isfinite(loss):
                    raise ValueError(f"Non-finite training loss in epoch {epoch}")
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            self.model.eval()
            with torch.no_grad():
                score = float(validation_loss())
            if not math.isfinite(score):
                raise ValueError(f"Non-finite validation score in epoch {epoch}")
            if score < best_loss:
                best_loss = score
                best_state = copy.deepcopy(self.model.state_dict())
            print(f"Epoch {epoch}/{epochs} | train loss {train_loss / len(loader):.6f} | validation {score:.6f}")

        self.model.load_state_dict(best_state)
        torch.save(best_state, checkpoint)

    def predict(self, loader, forward_batch):
        self.model.eval()
        with torch.no_grad():
            return torch.cat([forward_batch(self.model, batch) for batch in loader]).cpu().numpy()
