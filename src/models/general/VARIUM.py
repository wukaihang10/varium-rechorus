"""VARIUM-V (Tran and Lauw, WSDM 2025) for ReChorus Top-K recommendation.

The authors' public configuration uses the VALID encoder, shared inter-user
memory, and a multinomial reconstruction objective. Each training example
contains one user's binary vector of training interactions.
"""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from models.BaseModel import GeneralModel


class InterestMemory(nn.Module):
    """Refine each user's interest factors using prototypes shared by all users."""

    def __init__(self, args):
        super().__init__()
        self.prototypes = nn.Embedding(args.memory_slots, args.emb_size)
        self.gate = nn.Sequential(
            nn.Linear(args.emb_size, args.emb_size),
            nn.LayerNorm(args.emb_size),
            nn.Sigmoid(),
        )
        self.dropout = nn.Dropout(args.dropout)
        self.steps = args.refinement_steps
        self.temperature = args.memory_temperature
        self.carry = args.memory_carry

    def attend(self, query, keys, values):
        scores = (query @ keys.transpose(-1, -2)) / self.temperature
        return F.normalize(self.dropout(scores.softmax(dim=-1)) @ values, dim=-1)

    def forward(self, interests):
        values = self.prototypes.weight
        keys = F.normalize(values, dim=-1)
        query = interests
        retrieved = []
        for _ in range(self.steps):
            memory = self.attend(query, keys, values)
            memory = self.attend(memory, memory, memory)
            retrieved.append(memory)
            gate = self.gate(memory)
            query = F.normalize(torch.lerp(query, memory, gate), dim=-1)
        shared = F.normalize(torch.stack(retrieved).mean(dim=0) + 1e-10, dim=-1)
        return F.normalize(self.carry * interests + shared, dim=-1)


class VARIUM(GeneralModel):
    reader = "BaseReader"
    runner = "VARIUMRunner"
    extra_log_args = ["emb_size", "kfac", "use_memory", "memory_slots", "refinement_steps"]

    @staticmethod
    def parse_model_args(parser):
        parser = GeneralModel.parse_model_args(parser)
        parser.set_defaults(dropout=0.5)
        parser.add_argument("--emb_size", type=int, default=64)
        parser.add_argument("--kfac", type=int, default=4, help="Number of interest factors.")
        parser.add_argument("--use_memory", type=int, choices=(0, 1), default=1)
        parser.add_argument("--memory_slots", type=int, default=64)
        parser.add_argument("--refinement_steps", type=int, default=2)
        parser.add_argument("--memory_temperature", type=float, default=0.5)
        parser.add_argument("--memory_carry", type=float, default=1.0)
        parser.add_argument("--anneal_steps", type=int, default=3000)
        return parser

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        if args.kfac < 1 or args.emb_size < 1 or args.anneal_steps < 1:
            raise ValueError("Interest count, embedding size and annealing steps must be positive")
        if args.use_memory and min(args.memory_slots, args.refinement_steps, args.memory_temperature) <= 0:
            raise ValueError("Memory size, refinement steps and temperature must be positive")
        self.anneal_steps = args.anneal_steps
        self.item_embedding = nn.Embedding(self.item_num, args.emb_size)
        self.item_prototypes = nn.Embedding(args.kfac, args.emb_size)
        self.encoder = nn.Sequential(
            nn.Linear(self.item_num, args.emb_size),
            nn.Tanh(),
            nn.Linear(args.emb_size, 2 * args.emb_size),
        )
        self.memory = InterestMemory(args) if args.use_memory else nn.Identity()
        self.apply(self.init_weights)

        # Never build the VAE input from validation or test interactions.
        train = corpus.data_df["train"]
        history = torch.zeros(self.user_num, self.item_num, dtype=torch.bool)
        history[train["user_id"].to_numpy(copy=True), train["item_id"].to_numpy(copy=True)] = True
        self.register_buffer("train_history", history, persistent=False)
        self.register_buffer("updates", torch.zeros((), dtype=torch.int64))

    @staticmethod
    def init_weights(module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.xavier_normal_(module.weight)
        if isinstance(module, nn.Linear):
            nn.init.zeros_(module.bias)

    def _assign_items(self, prototypes, items):
        scores = (prototypes @ items.T) / 0.1
        if self.training:
            return F.gumbel_softmax(scores, dim=1)
        return scores.softmax(dim=1)

    def _encode(self, history, items):
        # One per-user prototype update, followed by a stop-gradient as in VALID.
        with torch.no_grad():
            prototypes = F.normalize(self.item_prototypes.weight, dim=-1)[None]
            assignments = self._assign_items(prototypes, items)
            weighted = F.normalize(history[:, None, :] * assignments, dim=-1)
            weighted = F.dropout(weighted, self.dropout, self.training)
            prototypes = F.normalize(weighted @ items, dim=-1)

        assignments = self._assign_items(prototypes, items)
        weighted = F.normalize(history[:, None, :] * assignments, dim=-1)
        weighted = F.dropout(weighted, self.dropout, self.training)
        mean, neg_log_variance = self.encoder(weighted).chunk(2, dim=-1)
        mean = F.normalize(mean, dim=-1)
        log_variance = -neg_log_variance
        if self.training:
            noise = torch.randn_like(mean) * 0.1
            mean = F.normalize(mean + noise * (0.5 * log_variance).exp(), dim=-1)
        return mean, log_variance, assignments

    def forward(self, feed_dict):
        history = self.train_history[feed_dict["user_id"]].to(self.item_embedding.weight.dtype)
        items = F.normalize(self.item_embedding.weight, dim=-1)
        interests, log_variance, assignments = self._encode(history, items)
        interests = self.memory(interests)

        if not self.training:
            candidates = feed_dict["item_id"]
            assignments = assignments.gather(2, candidates[:, None, :].expand(-1, interests.size(1), -1))
            similarities = interests @ items[candidates].transpose(-1, -2)
        else:
            similarities = interests @ items.T

        # Cosine similarities divided by 0.1 stay in [-10, 10].
        logits = ((similarities / 0.1).exp() * assignments).sum(dim=1).log()
        return {"prediction": logits, "history": history, "log_variance": log_variance}

    @torch.no_grad()
    def inference(self, feed_dict):
        return self(feed_dict)

    def loss(self, output):
        self.updates.add_(1)
        anneal = (self.updates / self.anneal_steps).clamp(max=0.2)
        reconstruction = -(output["prediction"].log_softmax(dim=1) * output["history"]).sum(1).mean()
        log_variance = output["log_variance"]
        kl = 0.5 * (log_variance.exp() - log_variance - 1).sum(dim=(1, 2)).mean()
        return reconstruction + anneal * kl

    class Dataset(GeneralModel.Dataset):
        def __init__(self, model, corpus, phase):
            super().__init__(model, corpus, phase)
            if phase == "train":
                self.data = {"user_id": np.unique(self.data["user_id"])}

        def _get_feed_dict(self, index):
            if self.phase == "train":
                return {"user_id": self.data["user_id"][index]}
            return super()._get_feed_dict(index)

        def actions_before_epoch(self):
            # VAE reconstruction uses the complete item vocabulary.
            pass
