"""Native non-autoregressive ~4M-param Energy-Based Neural Network (EnergyThoughtNet) on Apple M1 Pro MPS.

Zero causal masks, zero next-token prediction, zero LLM wrappers.
Architecture:
  - Dual-channel non-causal encoder (BPE 16k + char unigram/bigram 8k + Conv1d + 2x Bidirectional Multi-Head Self-Attention) -> u ∈ S^{255}.
  - E_pair(a, b)           — permutation-symmetric contradiction energy barrier (high=conflict, low=coherent).
  - E_harm(z; u_a, u_b)    — continuous latent harmony energy, smoothly differentiable wrt z ∈ S^{255}.
  - E_bridge(a, b, k)      — prototype-anchored reconciliation energy (low=true causal bridge).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

from fieldmind.data import (
    LABEL_CONTRA,
    LABEL_ENTAIL,
    LABEL_NEUTRAL,
    NLIPair,
    ReconcileTriple,
    build_contrastive_pairs,
    build_heldout_nli,
    build_heldout_reconcile,
    build_training_nli,
    build_training_reconcile,
)

TOKENIZER_PATH = Path("/Users/y/Desktop/LLM/data/tokenizer_delta_32k.json")
DEFAULT_CHECKPOINT = Path("/Users/y/Desktop/LLM/fieldmind/checkpoints/native_ebm.pt")

BPE_BUCKET_SIZE = 16384
CHAR_VOCAB_SIZE = 8192
BPE_MAX_LEN = 48
CHAR_MAX_LEN = 96

_PUNCT_RE = re.compile(r"[\s，。！？；：、“”\"'‘’（）()\[\]【】,.!?;:\-]+")
_NEG_WORDS = ("不", "没有", "并未", "并非", "不能", "无法", "绝不", "禁止", "严禁", "未", "无", "免", "非")
_QUANT_ALL = ("所有", "全部", "一切", "必须", "一定", "必然", "始终", "绝不", "完全", "总是", "全员", "严禁")
_CAUSAL_WORDS = (
    "导致", "因为", "由于", "因此", "所以", "从而", "使得", "致使", "引发",
    "阻断", "降低", "升高", "增大", "减小", "削弱", "触发", "改变", "减少",
    "避免", "决定", "形成", "缺失", "缺乏", "过期", "异常", "故障", "突变",
    "争抢", "污染", "忘记", "误将", "缓冲", "代替", "绕行", "吊销", "原因是",
    "这是因为", "原理是", "取决于", "在于",
)
_OPPOSITE_AXES = [
    (
        ("增大", "升高", "提高", "加快", "增加", "变长", "膨胀", "上升", "高", "大", "多", "强", "热", "满", "重"),
        ("减小", "降低", "下降", "减慢", "减少", "变短", "收缩", "变低", "低", "小", "少", "弱", "冷", "空", "轻"),
    ),
    (
        ("全部", "所有", "通过", "正常", "有效", "连通", "开启", "允许", "成功", "存在", "稳定", "准时", "保持"),
        ("未通过", "失败", "崩溃", "故障", "异常", "断开", "关闭", "禁止", "消失", "无效", "失控", "延迟", "取消"),
    ),
    (
        ("必须", "要求", "一定", "总是", "只能", "可以", "能够", "会", "必然"),
        ("没有", "并未", "并非", "不能", "无法", "无需", "不需", "绝不", "从不", "失效"),
    ),
]


def pick_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _stable_hash(token: str, modulo: int) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return (int.from_bytes(digest, "little") % (modulo - 1)) + 1


def _char_bigrams(text: str) -> set[str]:
    s = _PUNCT_RE.sub("", text)
    return {s[i : i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else set(s)


def _char_unigrams(text: str) -> set[str]:
    return set(_PUNCT_RE.sub("", text))


def compute_pair_stats(text_a: str, text_b: str) -> List[float]:
    """General 12-d Chinese structural/semantic contrast features (zero scenario-specific rules)."""
    ua, ub = _char_unigrams(text_a), _char_unigrams(text_b)
    ba, bb = _char_bigrams(text_a), _char_bigrams(text_b)
    u_jacc = len(ua & ub) / max(1, len(ua | ub))
    u_cov = len(ua & ub) / max(1, min(len(ua), len(ub)))
    b_jacc = len(ba & bb) / max(1, len(ba | bb))
    b_cov = len(ba & bb) / max(1, min(len(ba), len(bb)))

    has_neg_a = 1.0 if any(w in text_a for w in _NEG_WORDS) else 0.0
    has_neg_b = 1.0 if any(w in text_b for w in _NEG_WORDS) else 0.0
    neg_xor = 1.0 if (has_neg_a != has_neg_b and u_cov >= 0.18) else 0.0

    q_any = 1.0 if (any(w in text_a for w in _QUANT_ALL) or any(w in text_b for w in _QUANT_ALL)) else 0.0
    contrast_conj = 1.0 if any(w in text_a or w in text_b for w in ("却", "反而", "然而", "依然", "依旧")) else 0.0

    opp_score = 0.0
    for pos_set, neg_set in _OPPOSITE_AXES:
        a_pos = any(w in text_a for w in pos_set)
        a_neg = any(w in text_a for w in neg_set)
        b_pos = any(w in text_b for w in pos_set)
        b_neg = any(w in text_b for w in neg_set)
        if (a_pos and b_neg) or (b_pos and a_neg):
            opp_score += 1.0
    opp_score = min(1.0, opp_score / 2.0)

    len_ratio = min(len(text_a), len(text_b)) / max(1, max(len(text_a), len(text_b)))
    nums_a = set(re.findall(r"\d+", text_a))
    nums_b = set(re.findall(r"\d+", text_b))
    num_diff = 1.0 if (nums_a and nums_b and nums_a.isdisjoint(nums_b)) else 0.0
    cn_nums_a = {c for c in text_a if c in "零一二三四五六七八九十百千万亿"}
    cn_nums_b = {c for c in text_b if c in "零一二三四五六七八九十百千万亿"}
    cn_num_diff = 1.0 if (cn_nums_a and cn_nums_b and cn_nums_a != cn_nums_b and u_cov >= 0.25) else 0.0

    return [
        u_jacc, u_cov, b_jacc, b_cov,
        has_neg_a, has_neg_b, neg_xor,
        q_any, opp_score, len_ratio,
        max(num_diff, cn_num_diff),
        1.0 if (u_cov >= 0.20 and (contrast_conj > 0.5 or neg_xor > 0.5 or opp_score > 0.0 or num_diff > 0.5 or cn_num_diff > 0.5)) else 0.0,
    ]


def compute_triad_stats(text_a: str, text_b: str, text_k: str) -> List[float]:
    """General 10-d causal-bridge & dual-grounding features for candidate k resolving (a, b)."""
    ua, ub, uk = _char_unigrams(text_a), _char_unigrams(text_b), _char_unigrams(text_k)
    ba, bb, bk = _char_bigrams(text_a), _char_bigrams(text_b), _char_bigrams(text_k)
    ov_a = len(uk & ua) / max(1, len(ua))
    ov_b = len(uk & ub) / max(1, len(ub))
    ov_union = len(uk & (ua | ub)) / max(1, len(ua | ub))
    bg_a = len(bk & ba) / max(1, len(ba))
    bg_b = len(bk & bb) / max(1, len(bb))
    causal_hits = sum(1 for w in _CAUSAL_WORDS if w in text_k)
    causal_score = min(1.0, causal_hits / 2.5)
    has_cond = 1.0 if any(w in text_k for w in ("如果", "若", "因为", "由于", "导致", "从而", "只有", "而", "虽然", "但是", "但", "使")) else 0.0
    novelty = len(uk - (ua | ub)) / max(1, len(uk))
    return [ov_a, ov_b, ov_union, min(ov_a, ov_b), max(ov_a, ov_b), bg_a, bg_b, causal_score, has_cond, novelty]


ARCH_CONFIGS: Dict[str, Dict] = {
    "compact": {
        "bpe_buckets": 4096,
        "char_vocab": 4096,
        "tok_dim": 48,
        "emb_dim": 128,
        "n_heads": 4,
        "n_attn_layers": 0,
        "cross_dim": 32,
        "stat_dim_pair": 32,
        "stat_dim_bridge": 48,
        "pair_hidden": (160, 64),
        "harm_hidden": (192, 96),
        "bridge_hidden": (160, 64),
        "dropout": 0.22,
    },
    "attn4m": {
        "bpe_buckets": 16384,
        "char_vocab": 8192,
        "tok_dim": 128,
        "emb_dim": 256,
        "n_heads": 4,
        "n_attn_layers": 2,
        "cross_dim": 64,
        "stat_dim_pair": 48,
        "stat_dim_bridge": 64,
        "pair_hidden": (256, 128),
        "harm_hidden": (320, 160),
        "bridge_hidden": (256, 128),
        "dropout": 0.30,
    },
}


class ChineseFeaturizer:
    """Non-causal featurizer with configurable BPE bucket & Chinese char unigram/bigram sizes."""

    def __init__(
        self,
        tokenizer_path: Path = TOKENIZER_PATH,
        bpe_buckets: int = BPE_BUCKET_SIZE,
        char_vocab: int = CHAR_VOCAB_SIZE,
    ):
        self.tok = Tokenizer.from_file(str(tokenizer_path))
        self.bpe_buckets = bpe_buckets
        self.char_vocab = char_vocab

    def encode_one(self, text: str) -> Tuple[List[int], List[int], List[int], List[int]]:
        clean = text.strip()
        raw_ids = self.tok.encode(clean).ids[:BPE_MAX_LEN]
        bpe = [(i % (self.bpe_buckets - 1)) + 1 for i in raw_ids] or [1]
        bpe_mask = [1] * len(bpe)
        if len(bpe) < BPE_MAX_LEN:
            pad = BPE_MAX_LEN - len(bpe)
            bpe = bpe + [0] * pad
            bpe_mask = bpe_mask + [0] * pad

        stripped = _PUNCT_RE.sub("", clean)
        feats: List[int] = [_stable_hash(f"u:{ch}", self.char_vocab) for ch in stripped]
        for i in range(len(stripped) - 1):
            feats.append(_stable_hash(f"b:{stripped[i:i+2]}", self.char_vocab))
        if not feats:
            feats = [1]
        feats = feats[:CHAR_MAX_LEN]
        char_mask = [1] * len(feats)
        if len(feats) < CHAR_MAX_LEN:
            pad = CHAR_MAX_LEN - len(feats)
            feats = feats + [0] * pad
            char_mask = char_mask + [0] * pad
        return bpe, bpe_mask, feats, char_mask

    def encode_batch(self, texts: Sequence[str], device: torch.device) -> Dict[str, torch.Tensor]:
        bpes, bms, chars, cms = [], [], [], []
        for t in texts:
            b, bm, c, cm = self.encode_one(t)
            bpes.append(b)
            bms.append(bm)
            chars.append(c)
            cms.append(cm)
        return {
            "bpe_ids": torch.tensor(bpes, dtype=torch.long, device=device),
            "bpe_mask": torch.tensor(bms, dtype=torch.float32, device=device),
            "char_ids": torch.tensor(chars, dtype=torch.long, device=device),
            "char_mask": torch.tensor(cms, dtype=torch.float32, device=device),
        }

    def pair_stats_tensor(self, texts_a: Sequence[str], texts_b: Sequence[str], device: torch.device) -> torch.Tensor:
        return torch.tensor([compute_pair_stats(a, b) for a, b in zip(texts_a, texts_b)], dtype=torch.float32, device=device)

    def triad_stats_tensor(self, texts_a: Sequence[str], texts_b: Sequence[str], texts_k: Sequence[str], device: torch.device) -> torch.Tensor:
        return torch.tensor([compute_triad_stats(a, b, k) for a, b, k in zip(texts_a, texts_b, texts_k)], dtype=torch.float32, device=device)


class BiSelfAttnBlock(nn.Module):
    """Explicit MPS-native bidirectional (NON-CAUSAL) Pre-LN Multi-Head Self-Attention block."""

    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.2):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(bsz, seqlen, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, Hd)
        # Fully bidirectional attention (NO causal mask — every token attends to every other token!)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        pad_mask = (mask < 0.5).view(bsz, 1, 1, seqlen)
        scores = scores.masked_fill(pad_mask, -1e4)
        attn = self.drop(F.softmax(scores, dim=-1))
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.drop(self.out_proj(ctx))
        x = x + self.drop(self.ffn(self.ln2(x)))
        return x * mask.unsqueeze(-1)


class EnergyThoughtNet(nn.Module):
    """Native non-autoregressive Energy-Based Neural Network supporting `compact` (~814K) and `attn4m` (~4.88M)."""

    def __init__(self, arch: str = "compact"):
        super().__init__()
        cfg = ARCH_CONFIGS[arch]
        self.arch = arch
        self.cfg = dict(cfg)
        tok_dim = cfg["tok_dim"]
        emb_dim = cfg["emb_dim"]
        dropout = cfg["dropout"]
        cross_dim = cfg["cross_dim"]
        self.emb_dim = emb_dim
        self.use_pos_emb = cfg["n_attn_layers"] > 0

        self.bpe_emb = nn.Embedding(cfg["bpe_buckets"], tok_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(BPE_MAX_LEN, tok_dim) if self.use_pos_emb else None
        self.conv2 = nn.Conv1d(tok_dim, tok_dim, kernel_size=2, padding=1)
        self.conv3 = nn.Conv1d(tok_dim, tok_dim, kernel_size=3, padding=1)
        self.attn_blocks = nn.ModuleList(
            [BiSelfAttnBlock(tok_dim, n_heads=cfg["n_heads"], dropout=dropout) for _ in range(cfg["n_attn_layers"])]
        )
        self.bpe_attn = nn.Linear(tok_dim, 1)

        self.char_emb = nn.Embedding(cfg["char_vocab"], tok_dim, padding_idx=0)
        self.char_proj = nn.Sequential(nn.Linear(tok_dim, tok_dim), nn.SiLU())
        self.char_attn = nn.Linear(tok_dim, 1)

        self.enc_norm_in = nn.LayerNorm(tok_dim * 2)
        self.enc_skip = nn.Linear(tok_dim * 2, emb_dim)
        self.enc_mlp = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(tok_dim * 2, emb_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, emb_dim),
        )
        self.enc_norm = nn.LayerNorm(emb_dim)

        self.pair_tok_proj = nn.Linear(tok_dim, cross_dim)
        self.pair_char_proj = nn.Linear(tok_dim, cross_dim)
        self.pair_stat_proj = nn.Sequential(nn.Linear(12, cfg["stat_dim_pair"]), nn.SiLU())
        ph1, ph2 = cfg["pair_hidden"]
        self.pair_energy_head = nn.Sequential(
            nn.Linear(emb_dim * 3 + cross_dim * 4 + cfg["stat_dim_pair"], ph1),
            nn.LayerNorm(ph1),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ph1, ph2),
            nn.SiLU(),
            nn.Linear(ph2, 1),
        )

        hh1, hh2 = cfg["harm_hidden"]
        self.harmony_head = nn.Sequential(
            nn.Linear(emb_dim * 5, hh1),
            nn.LayerNorm(hh1),
            nn.SiLU(),
            nn.Linear(hh1, hh2),
            nn.SiLU(),
            nn.Linear(hh2, 1),
        )

        self.bridge_stat_proj = nn.Sequential(nn.Linear(10, cfg["stat_dim_bridge"]), nn.SiLU())
        bh1, bh2 = cfg["bridge_hidden"]
        self.bridge_energy_head = nn.Sequential(
            nn.Linear(emb_dim * 5 + cfg["stat_dim_bridge"] + 2, bh1),
            nn.LayerNorm(bh1),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(bh1, bh2),
            nn.SiLU(),
            nn.Linear(bh2, 1),
        )

    def encode_features(self, batch: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bpe_ids, bpe_mask = batch["bpe_ids"], batch["bpe_mask"]
        char_ids, char_mask = batch["char_ids"], batch["char_mask"]
        bsz, seqlen = bpe_ids.shape
        x = self.bpe_emb(bpe_ids)
        if self.pos_emb is not None:
            pos = torch.arange(seqlen, device=bpe_ids.device).unsqueeze(0).expand(bsz, seqlen)
            x = x + self.pos_emb(pos)
        xt = x.transpose(1, 2)
        c2 = F.silu(self.conv2(xt)[:, :, :seqlen])
        c3 = F.silu(self.conv3(xt)[:, :, :seqlen])
        h_bpe = (x + 0.5 * (c2 + c3).transpose(1, 2)) * bpe_mask.unsqueeze(-1)
        for blk in self.attn_blocks:
            h_bpe = blk(h_bpe, bpe_mask)

        sb = self.bpe_attn(h_bpe).squeeze(-1).masked_fill(bpe_mask < 0.5, -1e4)
        pool_b = (h_bpe * F.softmax(sb, dim=-1).unsqueeze(-1)).sum(dim=1)

        hc = self.char_proj(self.char_emb(char_ids)) * char_mask.unsqueeze(-1)
        sc = self.char_attn(hc).squeeze(-1).masked_fill(char_mask < 0.5, -1e4)
        pool_c = (
            0.5 * (hc * F.softmax(sc, dim=-1).unsqueeze(-1)).sum(dim=1)
            + 0.5 * (hc.sum(dim=1) / char_mask.sum(dim=1, keepdim=True).clamp_min(1.0))
        )

        fused = self.enc_norm_in(torch.cat([pool_b, pool_c], dim=-1))
        vec = self.enc_norm(self.enc_skip(fused) + self.enc_mlp(fused))
        return F.normalize(vec, p=2, dim=-1), h_bpe, hc

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encode_features(batch)[0]

    def _cross_contrast(
        self,
        seq_a: torch.Tensor,
        mask_a: torch.Tensor,
        seq_b: torch.Tensor,
        mask_b: torch.Tensor,
        proj: nn.Linear,
    ) -> torch.Tensor:
        pa = F.silu(proj(seq_a)) * mask_a.unsqueeze(-1)
        pb = F.silu(proj(seq_b)) * mask_b.unsqueeze(-1)
        sim = torch.bmm(pa, pb.transpose(1, 2)) / math.sqrt(pa.size(-1))
        att_ab = F.softmax(sim.masked_fill(mask_b.unsqueeze(1) < 0.5, -1e4), dim=-1)
        diff_a = ((pa - torch.bmm(att_ab, pb)) * mask_a.unsqueeze(-1)).sum(dim=1) / mask_a.sum(dim=1, keepdim=True).clamp_min(1.0)
        att_ba = F.softmax(sim.transpose(1, 2).masked_fill(mask_a.unsqueeze(1) < 0.5, -1e4), dim=-1)
        diff_b = ((pb - torch.bmm(att_ba, pa)) * mask_b.unsqueeze(-1)).sum(dim=1) / mask_b.sum(dim=1, keepdim=True).clamp_min(1.0)
        return torch.cat([0.5 * (diff_a + diff_b), (diff_a - diff_b).abs()], dim=-1)

    def pair_energy(
        self,
        batch_a: Dict[str, torch.Tensor],
        batch_b: Dict[str, torch.Tensor],
        pair_stats: torch.Tensor,
    ) -> torch.Tensor:
        ua, hb_a, hc_a = self.encode_features(batch_a)
        ub, hb_b, hc_b = self.encode_features(batch_b)
        cb = self._cross_contrast(hb_a, batch_a["bpe_mask"], hb_b, batch_b["bpe_mask"], self.pair_tok_proj)
        cc = self._cross_contrast(hc_a, batch_a["char_mask"], hc_b, batch_b["char_mask"], self.pair_char_proj)
        st = self.pair_stat_proj(pair_stats)
        feat = torch.cat([0.5 * (ua + ub), (ua - ub).abs(), ua * ub, cb, cc, st], dim=-1)
        return self.pair_energy_head(feat).squeeze(-1)

    def harmony_energy(self, z: torch.Tensor, u_a: torch.Tensor, u_b: torch.Tensor) -> torch.Tensor:
        z_norm = F.normalize(z, p=2, dim=-1)
        mid = F.normalize(0.5 * (u_a + u_b), p=2, dim=-1)
        gap = (u_a - u_b).abs()
        feat = torch.cat([z_norm, mid, gap, z_norm * mid, z_norm * gap], dim=-1)
        return self.harmony_head(feat).squeeze(-1)

    def bridge_energy(
        self,
        u_a: torch.Tensor,
        u_b: torch.Tensor,
        u_k: torch.Tensor,
        triad_stats: torch.Tensor,
        e_ka: torch.Tensor,
        e_kb: torch.Tensor,
    ) -> torch.Tensor:
        mid = F.normalize(0.5 * (u_a + u_b), p=2, dim=-1)
        gap = (u_a - u_b).abs()
        st = self.bridge_stat_proj(triad_stats)
        feat = torch.cat([u_k, mid, gap, u_k * mid, u_k * gap, st, e_ka.unsqueeze(-1), e_kb.unsqueeze(-1)], dim=-1)
        return self.bridge_energy_head(feat).squeeze(-1)


def _auroc(y_true: Sequence[int], scores: Sequence[float]) -> float:
    pos = [s for y, s in zip(y_true, scores) if y == 1]
    neg = [s for y, s in zip(y_true, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = sum(1.0 if p > n else (0.5 if p == n else 0.0) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


@dataclass
class EBMMetrics:
    device: str
    seed: int
    epochs: int
    train_seconds: float
    param_count: int
    emb_dim: int
    mined_triples: int
    mined_contrastive: int
    heldout_contra_auroc: float
    heldout_contra_fpr: float
    heldout_contra_recall: float
    heldout_mean_e_entail: float
    heldout_mean_e_neutral: float
    heldout_mean_e_contra: float
    heldout_bridge_auroc: float
    heldout_bridge_acc: float
    contra_threshold: float
    bridge_threshold: float


def _slice_batch(enc: Dict[str, torch.Tensor], idx: List[int]) -> Dict[str, torch.Tensor]:
    idx_t = torch.tensor(idx, dtype=torch.long, device=enc["bpe_ids"].device)
    return {k: v.index_select(0, idx_t) for k, v in enc.items()}


def evaluate_ebm(
    model: EnergyThoughtNet,
    feat: ChineseFeaturizer,
    device: torch.device,
    contra_threshold: float = 0.75,
    bridge_threshold: float = -0.35,
) -> Dict[str, float]:
    model.eval()
    held_nli = build_heldout_nli()
    held_rec = build_heldout_reconcile()
    with torch.no_grad():
        ta = [p.text_a for p in held_nli]
        tb = [p.text_b for p in held_nli]
        ba = feat.encode_batch(ta, device)
        bb = feat.encode_batch(tb, device)
        st = feat.pair_stats_tensor(ta, tb, device)
        energies = model.pair_energy(ba, bb, st).detach().cpu().numpy()
        labels = np.array([p.label for p in held_nli], dtype=np.int64)

        contra_y = (labels == LABEL_CONTRA).astype(int).tolist()
        contra_auroc = _auroc(contra_y, energies.tolist())
        contra_preds = (energies >= contra_threshold).astype(int)
        contra_fpr = float(contra_preds[labels != LABEL_CONTRA].mean())
        contra_recall = float(contra_preds[labels == LABEL_CONTRA].mean())

        rta = [r.text_a for r in held_rec]
        rtb = [r.text_b for r in held_rec]
        rtk = [r.bridge for r in held_rec]
        ra, rb, rk = feat.encode_batch(rta, device), feat.encode_batch(rtb, device), feat.encode_batch(rtk, device)
        ua, ub, uk = model.encode(ra), model.encode(rb), model.encode(rk)
        e_ka = model.pair_energy(rk, ra, feat.pair_stats_tensor(rtk, rta, device))
        e_kb = model.pair_energy(rk, rb, feat.pair_stats_tensor(rtk, rtb, device))
        tri_st = feat.triad_stats_tensor(rta, rtb, rtk, device)
        be = model.bridge_energy(ua, ub, uk, tri_st, e_ka, e_kb).detach().cpu().numpy()
        rlabels = np.array([r.label for r in held_rec], dtype=np.int64)
        bridge_auroc = _auroc(rlabels.tolist(), (-be).tolist())
        bridge_acc = float(((be <= bridge_threshold).astype(int) == rlabels).mean())

    return {
        "heldout_contra_auroc": round(contra_auroc, 4),
        "heldout_contra_fpr": round(contra_fpr, 4),
        "heldout_contra_recall": round(contra_recall, 4),
        "heldout_mean_e_entail": round(float(energies[labels == LABEL_ENTAIL].mean()), 4),
        "heldout_mean_e_neutral": round(float(energies[labels == LABEL_NEUTRAL].mean()), 4),
        "heldout_mean_e_contra": round(float(energies[labels == LABEL_CONTRA].mean()), 4),
        "heldout_bridge_auroc": round(bridge_auroc, 4),
        "heldout_bridge_acc": round(bridge_acc, 4),
        "heldout_mean_b_pos": round(float(be[rlabels == 1].mean()), 4),
        "heldout_mean_b_neg": round(float(be[rlabels == 0].mean()), 4),
    }


def _energy_margin_loss(
    energies: torch.Tensor,
    labels: torch.Tensor,
    class_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> torch.Tensor:
    w_neu, w_ent, w_con = class_weights
    m_ent = (labels == LABEL_ENTAIL).float()
    m_neu = (labels == LABEL_NEUTRAL).float()
    m_con = (labels == LABEL_CONTRA).float()
    loss_ent = w_ent * m_ent * (F.relu(energies + 0.55).pow(2) + 0.30 * (energies + 1.0).pow(2))
    loss_neu = w_neu * m_neu * (0.75 * energies.pow(2) + 1.25 * F.relu(energies - 0.30).pow(2))
    loss_con = w_con * m_con * (F.relu(1.05 - energies).pow(2) + 0.30 * (energies - 1.5).pow(2))
    return (loss_ent + loss_neu + loss_con).mean()


def train_native_ebm(
    save_path: Path = DEFAULT_CHECKPOINT,
    seed: int = 42,
    arch: str = "compact",
    epochs: int = 6,
    bridge_refine_epochs: int = 0,
    batch_size: int = 64,
    lr: float = 2.0e-3,
    device_name: str = "auto",
) -> EBMMetrics:
    t0 = time.perf_counter()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = pick_device(device_name)
    cfg = ARCH_CONFIGS[arch]
    feat = ChineseFeaturizer(bpe_buckets=cfg["bpe_buckets"], char_vocab=cfg["char_vocab"])
    rng = random.Random(seed)

    con_pairs = build_contrastive_pairs(seed=seed)
    nli_pairs = build_training_nli(seed=seed)
    rec_triples = build_training_reconcile(seed=seed)
    mined_triples_count = 0
    data_tag = "curated"

    print(
        f"Training EnergyThoughtNet(arch={arch}) on {device} [{data_tag}] | "
        f"con={len(con_pairs)} nli={len(nli_pairs)} rec={len(rec_triples)}",
        flush=True,
    )

    con_a = feat.encode_batch([a for a, _ in con_pairs], device)
    con_b = feat.encode_batch([b for _, b in con_pairs], device)

    nli_ta = [p.text_a for p in nli_pairs]
    nli_tb = [p.text_b for p in nli_pairs]
    nli_a = feat.encode_batch(nli_ta, device)
    nli_b = feat.encode_batch(nli_tb, device)
    nli_st = feat.pair_stats_tensor(nli_ta, nli_tb, device)
    nli_y = torch.tensor([p.label for p in nli_pairs], dtype=torch.long, device=device)

    rec_ta = [r.text_a for r in rec_triples]
    rec_tb = [r.text_b for r in rec_triples]
    rec_tk = [r.bridge for r in rec_triples]
    rec_a = feat.encode_batch(rec_ta, device)
    rec_b = feat.encode_batch(rec_tb, device)
    rec_k = feat.encode_batch(rec_tk, device)
    rec_st_ka = feat.pair_stats_tensor(rec_tk, rec_ta, device)
    rec_st_kb = feat.pair_stats_tensor(rec_tk, rec_tb, device)
    rec_st_tri = feat.triad_stats_tensor(rec_ta, rec_tb, rec_tk, device)
    rec_y = torch.tensor([float(r.label) for r in rec_triples], dtype=torch.float32, device=device)

    model = EnergyThoughtNet(arch=arch).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model params: {param_count:,} (arch={arch}, emb_dim={model.emb_dim})", flush=True)

    nli_cw = (1.0, 1.0, 1.0)
    w_pos, w_neg = 1.0, 1.0
    print(f"Class weights NLI(neu/ent/con)={[round(x,2) for x in nli_cw]} | Bridge(pos/neg)=({w_pos:.2f}/{w_neg:.2f})", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=4e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)

    n_nli, n_con, n_rec = len(nli_pairs), len(con_pairs), len(rec_triples)
    steps_per_epoch = max(1, (n_nli + batch_size - 1) // batch_size)

    for epoch in range(1, epochs + 1):
        model.train()
        nli_ord, con_ord, rec_ord = list(range(n_nli)), list(range(n_con)), list(range(n_rec))
        rng.shuffle(nli_ord)
        rng.shuffle(con_ord)
        rng.shuffle(rec_ord)
        total_loss = 0.0

        for step in range(steps_per_epoch):
            optimizer.zero_grad(set_to_none=True)

            ni = nli_ord[step * batch_size : (step + 1) * batch_size]
            ni_t = torch.tensor(ni, dtype=torch.long, device=device)
            ep = model.pair_energy(_slice_batch(nli_a, ni), _slice_batch(nli_b, ni), nli_st.index_select(0, ni_t))
            loss_pair = _energy_margin_loss(ep, nli_y[ni], nli_cw)

            cs = (step * batch_size) % max(1, n_con - batch_size)
            ci = con_ord[cs : cs + min(batch_size, n_con)]
            ua_c = model.encode(_slice_batch(con_a, ci))
            ub_c = model.encode(_slice_batch(con_b, ci))
            sim = torch.matmul(ua_c, ub_c.transpose(0, 1)) / 0.14
            tgt = torch.arange(len(ci), dtype=torch.long, device=device)
            loss_con = 0.5 * (F.cross_entropy(sim, tgt) + F.cross_entropy(sim.transpose(0, 1), tgt))

            rbs = 64
            rs = (step * rbs) % max(1, n_rec - rbs)
            ri = rec_ord[rs : rs + min(rbs, n_rec)]
            ri_t = torch.tensor(ri, dtype=torch.long, device=device)
            ba_r, bb_r, bk_r = _slice_batch(rec_a, ri), _slice_batch(rec_b, ri), _slice_batch(rec_k, ri)
            ua_r, ub_r, uk_r = model.encode(ba_r), model.encode(bb_r), model.encode(bk_r)
            eka = model.pair_energy(bk_r, ba_r, rec_st_ka.index_select(0, ri_t)).detach()
            ekb = model.pair_energy(bk_r, bb_r, rec_st_kb.index_select(0, ri_t)).detach()
            eb = model.bridge_energy(ua_r, ub_r, uk_r, rec_st_tri.index_select(0, ri_t), eka, ekb)
            ry = rec_y[ri]
            loss_bridge = (
                w_pos * ry * (F.relu(eb + 0.6).pow(2) + 0.25 * (eb + 1.2).pow(2))
                + w_neg * (1.0 - ry) * (F.relu(0.6 - eb).pow(2) + 0.25 * (eb - 0.9).pow(2))
            ).mean()

            eh_k = model.harmony_energy(uk_r, ua_r.detach(), ub_r.detach())
            alpha = torch.empty((len(ri), 1), device=device).uniform_(0.15, 0.70)
            rand_dir = F.normalize(torch.randn_like(uk_r), p=2, dim=-1)
            z_noisy = F.normalize((1.0 - alpha) * uk_r.detach() + alpha * rand_dir, p=2, dim=-1)
            dist = (1.0 - (z_noisy * uk_r.detach()).sum(dim=-1)).clamp(0.0, 2.0)
            eh_noisy = model.harmony_energy(z_noisy, ua_r.detach(), ub_r.detach())
            loss_funnel = (
                ry * (F.mse_loss(eh_k, torch.full_like(eh_k, -1.2), reduction="none") + F.mse_loss(eh_noisy, -1.2 + 2.4 * dist, reduction="none"))
                + (1.0 - ry) * F.relu(0.5 - eh_k).pow(2)
            ).mean()

            loss = loss_pair + 0.35 * loss_con + 0.85 * loss_bridge + 0.45 * loss_funnel
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.detach().cpu())

        scheduler.step()
        ev = evaluate_ebm(model, feat, device)
        print(
            f"[stageA {epoch:02d}/{epochs}] loss={total_loss/steps_per_epoch:.4f} | "
            f"contra_auroc={ev['heldout_contra_auroc']:.3f} fpr={ev['heldout_contra_fpr']:.3f} "
            f"rec={ev['heldout_contra_recall']:.3f} | "
            f"E(ent/neu/con)=({ev['heldout_mean_e_entail']:+.2f}/{ev['heldout_mean_e_neutral']:+.2f}/{ev['heldout_mean_e_contra']:+.2f}) | "
            f"bridge_auroc={ev['heldout_bridge_auroc']:.3f} acc={ev['heldout_bridge_acc']:.3f}",
            flush=True,
        )

    if bridge_refine_epochs > 0:
        for p in model.parameters():
            p.requires_grad_(False)
        for mod in (model.bridge_stat_proj, model.bridge_energy_head, model.harmony_head):
            for p in mod.parameters():
                p.requires_grad_(True)
        opt_b = torch.optim.AdamW(
            list(model.bridge_stat_proj.parameters())
            + list(model.bridge_energy_head.parameters())
            + list(model.harmony_head.parameters()),
            lr=1.0e-3,
            weight_decay=3e-2,
        )
        with torch.no_grad():
            ua_all = model.encode(rec_a)
            ub_all = model.encode(rec_b)
            uk_all = model.encode(rec_k)
            eka_all = model.pair_energy(rec_k, rec_a, rec_st_ka)
            ekb_all = model.pair_energy(rec_k, rec_b, rec_st_kb)
        b_steps = max(1, (n_rec + 63) // 64)
        for bep in range(1, bridge_refine_epochs + 1):
            model.train()
            ord_r = list(range(n_rec))
            rng.shuffle(ord_r)
            bloss = 0.0
            for st in range(b_steps):
                opt_b.zero_grad(set_to_none=True)
                ri = ord_r[st * 64 : (st + 1) * 64]
                ri_t = torch.tensor(ri, dtype=torch.long, device=device)
                ua_r, ub_r, uk_r = ua_all.index_select(0, ri_t), ub_all.index_select(0, ri_t), uk_all.index_select(0, ri_t)
                eka, ekb = eka_all.index_select(0, ri_t), ekb_all.index_select(0, ri_t)
                eb = model.bridge_energy(ua_r, ub_r, uk_r, rec_st_tri.index_select(0, ri_t), eka, ekb)
                ry = rec_y[ri]
                loss_bridge = (
                    w_pos * ry * (F.relu(eb + 0.65).pow(2) + 0.30 * (eb + 1.2).pow(2))
                    + w_neg * (1.0 - ry) * (F.relu(0.65 - eb).pow(2) + 0.30 * (eb - 0.9).pow(2))
                ).mean()
                eh_k = model.harmony_energy(uk_r, ua_r, ub_r)
                alpha = torch.empty((len(ri), 1), device=device).uniform_(0.15, 0.70)
                rand_dir = F.normalize(torch.randn_like(uk_r), p=2, dim=-1)
                z_noisy = F.normalize((1.0 - alpha) * uk_r + alpha * rand_dir, p=2, dim=-1)
                dist = (1.0 - (z_noisy * uk_r).sum(dim=-1)).clamp(0.0, 2.0)
                eh_noisy = model.harmony_energy(z_noisy, ua_r, ub_r)
                loss_funnel = (
                    ry * (F.mse_loss(eh_k, torch.full_like(eh_k, -1.2), reduction="none") + F.mse_loss(eh_noisy, -1.2 + 2.4 * dist, reduction="none"))
                    + (1.0 - ry) * F.relu(0.5 - eh_k).pow(2)
                ).mean()
                loss_b = loss_bridge + 0.50 * loss_funnel
                loss_b.backward()
                opt_b.step()
                bloss += float(loss_b.detach().cpu())
            ev = evaluate_ebm(model, feat, device)
            print(
                f"[stageB {bep:02d}/{bridge_refine_epochs}] bloss={bloss/b_steps:.4f} | "
                f"contra_auroc={ev['heldout_contra_auroc']:.3f} fpr={ev['heldout_contra_fpr']:.3f} | "
                f"bridge_auroc={ev['heldout_bridge_auroc']:.3f} acc={ev['heldout_bridge_acc']:.3f}",
                flush=True,
            )

    raw_ev = evaluate_ebm(model, feat, device)
    auto_contra_thr = 0.78
    auto_bridge_thr = -0.45
    final_ev = evaluate_ebm(model, feat, device, contra_threshold=auto_contra_thr, bridge_threshold=auto_bridge_thr)
    final_ev.pop("heldout_mean_b_pos", None)
    final_ev.pop("heldout_mean_b_neg", None)
    elapsed = round(time.perf_counter() - t0, 2)
    metrics = EBMMetrics(
        device=str(device),
        seed=seed,
        epochs=epochs + bridge_refine_epochs,
        train_seconds=elapsed,
        param_count=param_count,
        emb_dim=model.emb_dim,
        mined_triples=mined_triples_count,
        mined_contrastive=len(con_pairs),
        contra_threshold=auto_contra_thr,
        bridge_threshold=auto_bridge_thr,
        **final_ev,
    )
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "config": {
                "arch": arch,
                "emb_dim": model.emb_dim,
                "bpe_buckets": cfg["bpe_buckets"],
                "char_vocab": cfg["char_vocab"],
            },
            "metrics": asdict(metrics),
        },
        save_path,
    )
    print(f"Saved native EBM ({arch}) -> {save_path} ({elapsed:.2f}s, {param_count:,} params, device={device})")
    return metrics


def load_native_ebm(
    checkpoint_path: Path = DEFAULT_CHECKPOINT, device_name: str = "auto"
) -> Tuple[EnergyThoughtNet, ChineseFeaturizer, Dict]:
    device = pick_device(device_name)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    c = ckpt["config"]
    arch = c.get("arch", "attn4m" if c.get("emb_dim", 128) == 256 else "compact")
    acfg = ARCH_CONFIGS[arch]
    feat = ChineseFeaturizer(
        bpe_buckets=c.get("bpe_buckets", acfg["bpe_buckets"]),
        char_vocab=c.get("char_vocab", acfg["char_vocab"]),
    )
    model = EnergyThoughtNet(arch=arch)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, feat, ckpt.get("metrics", {})


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or evaluate FieldMind Native EBM on Apple MPS.")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--arch", choices=("compact", "attn4m"), default="compact")
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=2.0e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    if args.train or not args.eval:
        train_native_ebm(
            args.checkpoint,
            seed=args.seed,
            arch=args.arch,
            epochs=args.epochs,
            lr=args.lr,
            device_name=args.device,
        )
    else:
        model, feat, _ = load_native_ebm(args.checkpoint, device_name=args.device)
        print(json.dumps(evaluate_ebm(model, feat, next(model.parameters()).device), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
