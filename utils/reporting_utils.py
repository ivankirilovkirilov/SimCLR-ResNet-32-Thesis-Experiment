from __future__ import annotations

import json
import os
import fnmatch
from pathlib import Path
from typing import Iterable, Optional, Any


def safe_load_json(path: Path | str) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    try:
        with p.open('r', encoding='utf-8') as f:
            return json.load(f) or {}
    except Exception:
        return {}


def _iter_dict_strings(d: Any):
    if isinstance(d, dict):
        for k, v in d.items():
            if isinstance(v, str):
                yield (d, k, v)
            else:
                yield from _iter_dict_strings(v)
    elif isinstance(d, list):
        for item in d:
            yield from _iter_dict_strings(item)


def ensure_relative_paths(state: dict, base_dir: Path) -> dict:
    base_dir = Path(base_dir).resolve()
    out = dict(state) if isinstance(state, dict) else {}
    for parent, key, val in _iter_dict_strings(out):
        try:
            p = Path(val)
            if p.is_absolute():
                try:
                    rel = p.resolve().relative_to(base_dir)
                    parent[key] = str(rel)
                except Exception:
                    parent[key] = str(p.name)
        except Exception:
            continue
    return out


def find_artifact(state: dict | None, name_patterns: Iterable[str], search_dirs: Iterable[Path] | None = None) -> Optional[Path]:
    if search_dirs is None:
        search_dirs = []
    else:
        search_dirs = list(search_dirs)

    patterns = list(name_patterns)

    if state:
        for _, _, s in _iter_dict_strings(state):
            if not isinstance(s, str):
                continue
            s_lower = s.lower()
            for pat in patterns:
                pat_lower = pat.lower()
                if pat_lower in s_lower or fnmatch.fnmatch(os.path.basename(s_lower), pat_lower):
                    cand = Path(s)
                    if cand.exists():
                        return cand

    for d in search_dirs:
        d = Path(d)
        if not d.exists():
            continue
        for pat in patterns:
            for match in d.rglob(f"*{pat}*"):
                if match.exists():
                    return match
            for f in d.iterdir():
                if fnmatch.fnmatch(f.name.lower(), pat.lower()) or pat.lower() in f.name.lower():
                    return f
    return None


def load_checkpoint_safe(path: Path | str) -> dict | None:
    p = Path(path)
    if not p.exists():
        return None
    try:
        import torch
    except Exception:
        return {'_note': 'torch_missing', 'path': str(p)}
    try:
        ckpt = torch.load(str(p), map_location='cpu')
        meta = {}
        if isinstance(ckpt, dict):
            meta['_keys'] = list(ckpt.keys())
            for k in ('epoch', 'best_acc', 'state_dict', 'optimizer', 'args'):
                if k in ckpt:
                    try:
                        meta[k] = ckpt[k]
                    except Exception:
                        meta[k] = str(type(ckpt[k]))
        return meta
    except Exception:
        return None
