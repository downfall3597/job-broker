"""Tokenization and domain-term expansion for the lexical (BM25) index.

Logs and queries describe the same failures at different vocabulary levels:
a log says ``CUDA error: out of memory``, a user asks about a job that
"ran out of GPU memory"; a log says ``No space left on device``, a user
asks why their job "crashed, disk is full". A bi-encoder/cross-encoder
already bridges that gap via learned semantics, but a hand-rolled lexical
index like BM25 only ever matches literal tokens — so we help it by
expanding well-known ML/infra acronyms and abbreviations into the words
they stand for, and adding a couple of the reverse direction too, as
*extra* tokens alongside the originals (never replacing them).

This list is built from general ML-infra vocabulary, not reverse-engineered
from the sample queries/logs in ``data/`` — it's meant to generalize to
failure logs this project has never seen.
"""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+")

# acronym/abbreviation -> expansion, added as additional tokens when the
# left-hand form appears. Keys are already-lowercased, token-matched (so
# "oom" matches but "boom" does not — see _expand_token).
_EXPANSIONS: dict[str, tuple[str, ...]] = {
    "oom": ("out", "of", "memory"),
    "cuda": ("gpu", "nvidia"),
    "nccl": ("collective", "communication", "distributed"),
    "nan": ("not", "a", "number"),
    "inf": ("infinity",),
    "ckpt": ("checkpoint",),
    "lr": ("learning", "rate"),
    "fp16": ("half", "precision", "float"),
    "fp32": ("single", "precision", "float"),
    "bf16": ("half", "precision", "float"),
    "gpu": ("graphics", "processing", "unit"),
    "gpus": ("graphics", "processing", "unit"),
    "cpu": ("central", "processing", "unit"),
    "dataloader": ("data", "loader"),
    "errno": ("error", "number"),
    "enospc": ("no", "space", "left", "disk", "full"),
    "oserror": ("os", "error"),
    "filenotfounderror": ("file", "not", "found"),
    "permissiondenied": ("permission", "denied"),
    "timeout": ("time", "out"),
    "nvlink": ("gpu", "interconnect"),
    "ib": ("infiniband", "network"),
    "pid": ("process", "id"),
    "sigkill": ("signal", "killed"),
    "sigterm": ("signal", "terminated"),
    "rc": ("return", "code"),
    "ddp": ("distributed", "data", "parallel"),
    "comm": ("communicator",),
    "ckpt_dir": ("checkpoint", "directory"),
    "disk": ("storage",),
    "vram": ("gpu", "memory"),
}


def tokenize(text: str) -> list[str]:
    """Lowercase, alnum-only tokens, each immediately followed by its
    domain-term expansion (if any). Order is preserved; expansions are
    appended right after the token they expand, not deduplicated — BM25's
    term-frequency counting is fine with (and even benefits a little from)
    an expansion appearing more than once across a long log line.
    """
    tokens: list[str] = []
    for tok in _TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        expansion = _EXPANSIONS.get(tok)
        if expansion:
            tokens.extend(expansion)
    return tokens
