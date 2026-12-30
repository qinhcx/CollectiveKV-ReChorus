# -*- coding: UTF-8 -*-
"""CollectiveKV for ReChorus top-k sequential recommendation.

Faithful adaptation of:
  Li et al., "CollectiveKV: Decoupling and Sharing Collaborative Information
  in Sequential Recommendation", ICLR 2026.

Original paper: target-attention CTR models (SIM/SDIM/ETA/TWIN) and HSTU with
long histories.  This ReChorus implementation integrates the same KV-sharing
mechanism into the framework's SASRec self-attention backbone:

  user-specific K/V = low-rank projection of the sequence embedding S
  collective K/V   = rows gathered from a learnable global pool through a
                     per-position, top-1 router over S
  final K/V         = concat(user-specific, collective), then multi-head attention

Following Eq. (9)-(11) of the paper, the gathered collective vector is
multiplied by sigmoid(router max logit) during training and used directly at
inference.  A peak loss pushes those gates to 1, and a KL load-balance loss
encourages all pool rows to be used.  One shared router index is used across
attention heads; the pool row stores the concatenated per-head collective
vectors.  This is a resource-scaled adaptation, not a claim to reproduce the
paper's FuxiCTR CTR tables.
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.BaseModel import SequentialModel


class CollectiveKVMultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads, user_kv_dim, pool_size,
                 share_k=True, share_v=True, bias=True):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        assert 0 < user_kv_dim < d_model // n_heads, "invalid user_kv_dim"
        self.d_model = d_model
        self.h = n_heads
        self.head_dim = d_model // n_heads
        self.user_kv_dim = user_kv_dim
        self.global_head_dim = self.head_dim - user_kv_dim
        self.pool_size = pool_size
        self.share_k = bool(share_k)
        self.share_v = bool(share_v)

        self.q_linear = nn.Linear(d_model, d_model, bias=bias)

        if self.share_k:
            # K_u is cached per position; only its low-dimensional per-head part.
            self.k_u_linear = nn.Linear(d_model, n_heads * user_kv_dim, bias=bias)
            self.k_router = nn.Linear(d_model, pool_size, bias=True)
            self.k_pool = nn.Parameter(torch.empty(pool_size, n_heads * self.global_head_dim))
            nn.init.normal_(self.k_pool, mean=0.0, std=0.02)
        else:
            self.k_linear = nn.Linear(d_model, d_model, bias=bias)

        if self.share_v:
            self.v_u_linear = nn.Linear(d_model, n_heads * user_kv_dim, bias=bias)
            self.v_router = nn.Linear(d_model, pool_size, bias=True)
            self.v_pool = nn.Parameter(torch.empty(pool_size, n_heads * self.global_head_dim))
            nn.init.normal_(self.v_pool, mean=0.0, std=0.02)
        else:
            self.v_linear = nn.Linear(d_model, d_model, bias=bias)

    def _router_stats(self, logits, valid=None):
        """Peak loss (Eq.10) and KL load-balance loss (Eq.11)."""
        m = logits.size(-1)
        if valid is None:
            valid = torch.ones(logits.shape[:-1], dtype=torch.bool, device=logits.device)
        else:
            valid = valid.bool()
        logits_valid = logits[valid]                       # [N_tokens, m]
        max_logits = logits_valid.max(dim=-1).values
        # -log(sigmoid(x)) == softplus(-x), numerically more stable.
        peak_sum = F.softplus(-max_logits).sum()
        probs = F.softmax(logits_valid, dim=-1)
        p_bar = probs.mean(dim=0)                         # average routing prob.
        uniform = 1.0 / m
        balance = (p_bar * (p_bar.clamp_min(1e-12).log() - math.log(uniform))).sum()
        return peak_sum, balance, valid.sum()

    def _collective_kv(self, x, valid, prefix):
        u = getattr(self, prefix + '_u_linear')(x)
        u = u.view(*x.shape[:-1], self.h, self.user_kv_dim)
        router = getattr(self, prefix + '_router')
        pool = getattr(self, prefix + '_pool')
        logits = router(x)                                  # [B, L, m]
        idx = logits.argmax(dim=-1)                         # [B, L]
        c = F.embedding(idx, pool)
        c = c.view(*x.shape[:-1], self.h, self.global_head_dim)
        stats = None
        if self.training:
            # Same index is used for the gate and the gathered pool row.
            max_logits = logits.gather(-1, idx.unsqueeze(-1)).squeeze(-1)
            gate = torch.sigmoid(max_logits)
            c = c * gate.unsqueeze(-1).unsqueeze(-1)
            if getattr(self, '_need_stats', True):
                stats = self._router_stats(logits, valid)
        return torch.cat([u, c], dim=-1), stats

    def _dense_kv(self, x, linear):
        return linear(x).view(*x.shape[:-1], self.h, self.head_dim)

    def forward(self, x, mask=None, valid=None):
        batch_size, seq_len, _ = x.shape
        q = self.q_linear(x).view(batch_size, seq_len, self.h, self.head_dim)
        q = q.transpose(1, 2)                               # [B, h, L, d_head]

        stats_list = []
        if self.share_k:
            k, st = self._collective_kv(x, valid, 'k')
            if st is not None:
                stats_list.append(st)
        else:
            k = self._dense_kv(x, self.k_linear)
        if self.share_v:
            v, st = self._collective_kv(x, valid, 'v')
            if st is not None:
                stats_list.append(st)
        else:
            v = self._dense_kv(x, self.v_linear)

        k = k.transpose(1, 2)                               # [B, h, L, d_head]
        v = v.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -np.inf)
        scores = scores.softmax(dim=-1)
        scores = scores.masked_fill(torch.isnan(scores), 0)
        out = torch.matmul(scores, v)                       # [B, h, L, d_head]
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        return out, stats_list


class CollectiveKVLayer(nn.Module):
    def __init__(self, d_model, d_ff, n_heads, dropout=0.0, user_kv_dim=1,
                 pool_size=1024, share_k=True, share_v=True):
        super().__init__()
        self.masked_attn_head = CollectiveKVMultiHeadAttention(
            d_model=d_model, n_heads=n_heads, user_kv_dim=user_kv_dim,
            pool_size=pool_size, share_k=share_k, share_v=share_v,
        )
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, seq, mask=None, valid=None):
        context, stats = self.masked_attn_head(seq, mask, valid)
        context = self.layer_norm1(self.dropout1(context) + seq)
        output = self.linear1(context).relu()
        output = self.linear2(output)
        output = self.layer_norm2(self.dropout2(output) + context)
        return output, stats


class CollectiveKV(SequentialModel):
    reader = 'SeqReader'
    runner = 'BaseRunner'
    extra_log_args = [
        'emb_size', 'num_layers', 'num_heads', 'user_kv_dim', 'pool_size',
        'peak_weight', 'balance_weight', 'share_k', 'share_v',
    ]

    @staticmethod
    def parse_model_args(parser):
        parser.add_argument('--emb_size', type=int, default=64,
                            help='Size of embedding / attention vectors.')
        parser.add_argument('--num_layers', type=int, default=1,
                            help='Number of CollectiveKV self-attention layers.')
        parser.add_argument('--num_heads', type=int, default=1,
                            help='Number of attention heads (SASRec demo uses 1).')
        parser.add_argument('--user_kv_dim', type=int, default=1,
                            help='User-specific KV dimensions per head (du).')
        parser.add_argument('--pool_size', type=int, default=1024,
                            help='Number of rows m in each learnable global KV pool.')
        parser.add_argument('--peak_weight', type=float, default=0.01,
                            help='Weight of the router peak loss (paper: 0.01).')
        parser.add_argument('--balance_weight', type=float, default=1.0,
                            help='Weight of the load-balance KL loss (paper: 1.0).')
        parser.add_argument('--share_k', type=int, default=1,
                            help='1: collective keys; 0: full dense keys (ablation).')
        parser.add_argument('--share_v', type=int, default=1,
                            help='1: collective values; 0: full dense values (ablation).')
        return SequentialModel.parse_model_args(parser)

    def __init__(self, args, corpus):
        super().__init__(args, corpus)
        # CPU training of the router can otherwise hit denormal floats once
        # sigmoid gates saturate, causing a large (value-dependent) slowdown.
        if hasattr(torch, "set_flush_denormal"):
            torch.set_flush_denormal(True)
        self.emb_size = args.emb_size
        self.max_his = args.history_max
        self.num_layers = args.num_layers
        self.num_heads = args.num_heads
        self.user_kv_dim = args.user_kv_dim
        self.pool_size = args.pool_size
        self.peak_weight = args.peak_weight
        self.balance_weight = args.balance_weight
        self.share_k = bool(args.share_k)
        self.share_v = bool(args.share_v)
        assert self.num_heads > 0 and self.emb_size % self.num_heads == 0
        assert 0 < self.user_kv_dim < self.emb_size // self.num_heads
        assert self.share_k or self.share_v, "at least one of K/V must be shared"
        self.len_range = torch.from_numpy(np.arange(self.max_his)).to(self.device)
        self._define_params()
        self.apply(self.init_weights)
        # Router logits benefit from slightly larger fan-in initialisation than
        # ReChorus' global std=0.01; pools are already initialised in __init__.
        for block in self.transformer_block:
            attn = block.masked_attn_head
            for prefix in ('k', 'v'):
                if getattr(attn, prefix + '_pool', None) is not None:
                    router = getattr(attn, prefix + '_router')
                    nn.init.normal_(router.weight, mean=0.0, std=0.05)
                    nn.init.zeros_(router.bias)
        self._last_router_stats = None

    def _define_params(self):
        self.i_embeddings = nn.Embedding(self.item_num, self.emb_size)
        self.p_embeddings = nn.Embedding(self.max_his + 1, self.emb_size)
        self.transformer_block = nn.ModuleList([
            CollectiveKVLayer(
                d_model=self.emb_size, d_ff=self.emb_size, n_heads=self.num_heads,
                dropout=self.dropout, user_kv_dim=self.user_kv_dim,
                pool_size=self.pool_size, share_k=self.share_k, share_v=self.share_v,
            ) for _ in range(self.num_layers)
        ])

    def forward(self, feed_dict):
        self.check_list = []
        i_ids = feed_dict['item_id']
        history = feed_dict['history_items']
        lengths = feed_dict['lengths']
        batch_size, seq_len = history.shape
        valid_his = (history > 0).long()
        his_vectors = self.i_embeddings(history)
        position = (lengths[:, None] - self.len_range[None, :seq_len]) * valid_his
        his_vectors = his_vectors + self.p_embeddings(position)

        causality_mask = np.tril(np.ones((1, 1, seq_len, seq_len), dtype=int))
        attn_mask = torch.from_numpy(causality_mask).to(self.device)
        need_peak = self.training and self.peak_weight != 0
        need_balance = self.training and self.balance_weight != 0
        peak_total, balance_total = his_vectors.new_zeros(()), his_vectors.new_zeros(())
        peak_count, balance_count = 0, 0
        for block in self.transformer_block:
            attn = block.masked_attn_head
            attn._need_stats = need_peak or need_balance
            his_vectors, stats = block(his_vectors, attn_mask, valid_his)
            if self.training:
                for peak_sum, balance, count in stats:
                    if need_peak:
                        peak_total = peak_total + peak_sum
                        peak_count += int(count)
                    if need_balance:
                        balance_total = balance_total + balance
                        balance_count += 1
        his_vectors = his_vectors * valid_his[:, :, None].float()
        his_vector = his_vectors[torch.arange(batch_size), lengths - 1, :]
        i_vectors = self.i_embeddings(i_ids)
        prediction = (his_vector[:, None, :] * i_vectors).sum(-1)
        out_dict = {'prediction': prediction.view(batch_size, -1)}
        if need_peak or need_balance:
            aux = prediction.new_zeros(())
            if need_peak:
                aux = aux + self.peak_weight * peak_total / max(peak_count, 1)
            if need_balance:
                aux = aux + self.balance_weight * balance_total / max(balance_count, 1)
            out_dict['aux_loss'] = aux
            self._last_router_stats = (
                float((peak_total / max(peak_count, 1)).detach().cpu()),
                float((balance_total / max(balance_count, 1)).detach().cpu()),
            )
        return out_dict

    def loss(self, out_dict):
        rec_loss = super().loss(out_dict)
        return rec_loss + out_dict.get('aux_loss', rec_loss.new_zeros(()))
