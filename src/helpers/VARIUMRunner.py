"""Train using per-user reconstruction and reuse ReChorus ranking evaluation."""

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from helpers.BaseRunner import BaseRunner
from utils import utils


class VARIUMRunner(BaseRunner):
    def fit(self, dataset, epoch=-1):
        model = dataset.model
        if model.optimizer is None:
            model.optimizer = self._build_optimizer(model)
        model.train()

        batches = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            collate_fn=dataset.collate_batch,
            pin_memory=self.pin_memory,
        )
        total_loss = torch.zeros((), device=model.device)
        for batch in tqdm(batches, leave=False, desc=f"Epoch {epoch}", mininterval=1):
            batch = utils.batch_to_gpu(batch, model.device)
            model.optimizer.zero_grad(set_to_none=True)
            loss = model.loss(model(batch))
            loss.backward()
            model.optimizer.step()
            total_loss += loss.detach() * batch["batch_size"]
        return (total_loss / len(dataset)).item()
