"""Inventory of the models downloaded on this computer, for the portal's Model Switcher page (GET /api/local-models).

Scans, without loading anything:
  * LLAMA_MODELS_DIR (K13_DATA_DIR\\gguf): GGUF chat models downloaded by a switch, plus any .gguf you dropped in.
  * EXTRA_MODEL_DIRS (.env, ';'-separated): other folders with .gguf files or OpenVINO IR models.
  * llama.cpp's own download cache (LLAMA_CACHE, default %LOCALAPPDATA%\\llama.cpp).
  * The Hugging Face cache (HF_HUB_CACHE / HF_HOME\\hub / ~\\.cache\\huggingface\\hub): GGUF files and other repos.
  * MODELS_DIR (K13_DATA_DIR\\openvino): OpenVINO IR models (embedding models exported for the NPU).

Each entry says how to switch to it: `switch_id` is the id to POST to /api/switch-model (chat) or
/api/switch-embed-model (embedding), or None when the K13 server cannot run that model.
Pure standard library; GGUF headers are read directly (name, architecture, trained context, quantization).
"""
from __future__ import annotations

import json
import os
import re
import struct
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

SPLIT_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
QUANT_RE = re.compile(r"(?:^|[-_.])((?:UD-)?(?:I?Q\d(?:_[A-Z0-9]+)*|F16|BF16|F32|MXFP4(?:_MOE)?))(?=[-_.]|$)", re.IGNORECASE)

# GGUF general.file_type -> quantization name (llama.cpp's LLAMA_FTYPE_*)
FILE_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 7: "Q8_0", 8: "Q5_0", 9: "Q5_1", 10: "Q2_K", 11: "Q3_K_S",
              12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S", 15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K",
              19: "IQ2_XXS", 20: "IQ2_XS", 21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL",
              26: "IQ3_S", 27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
              36: "TQ1_0", 37: "TQ2_0", 38: "MXFP4_MOE"}

# Architectures that are text-embedding / encoder models (anything else with "ForCausalLM" etc. is a chat model)
EMBED_ARCH_HINTS = ("bert", "roberta", "xlmroberta", "mpnet", "nomic", "e5", "gte", "minilm", "electra", "deberta",
                    "distilbert", "modernbert")


# ------------------------------------------------------------------------------ helpers
def _norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def _dir_size(path: str) -> int:
    total = 0
    for root, _, names in os.walk(path):
        for n in names:
            try:
                total += os.path.getsize(os.path.join(root, n))   # follows HF-cache symlinks to the blobs
            except OSError:
                pass
    return total


def _mtime(path: str) -> Optional[float]:
    try:
        return os.path.getmtime(path)
    except OSError:
        return None


def default_hf_cache() -> str:
    if os.getenv("HF_HUB_CACHE"):
        return os.environ["HF_HUB_CACHE"]
    home = os.getenv("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface")
    return os.path.join(home, "hub")


def default_llama_cache() -> str:
    if os.getenv("LLAMA_CACHE"):
        return os.environ["LLAMA_CACHE"]
    if os.name == "nt":
        return os.path.join(os.getenv("LOCALAPPDATA") or os.path.expanduser("~"), "llama.cpp")
    return os.path.join(os.getenv("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "llama.cpp")


def extra_dirs() -> List[str]:
    return [os.path.expandvars(d.strip().strip('"')) for d in (os.getenv("EXTRA_MODEL_DIRS") or "").split(";") if d.strip()]


# ------------------------------------------------------------------------------ GGUF header reader
_GGUF_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_gguf_cache: Dict[Tuple[str, float, int], Dict[str, Any]] = {}
_gguf_lock = threading.Lock()


def read_gguf_meta(path: str, max_keys: int = 64) -> Dict[str, Any]:
    """A few header fields of a .gguf file: general.name, general.architecture, general.file_type,
    general.size_label, <arch>.context_length. Stops before the (large) tokenizer arrays. {} on any error."""
    try:
        st = os.stat(path)
    except OSError:
        return {}
    key = (_norm(path), st.st_mtime, st.st_size)
    with _gguf_lock:
        if key in _gguf_cache:
            return _gguf_cache[key]
    meta: Dict[str, Any] = {}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return {}
            version, = struct.unpack("<I", f.read(4))
            if version < 2:
                return {}
            _n_tensors, n_kv = struct.unpack("<QQ", f.read(16))

            def rstr() -> str:
                n, = struct.unpack("<Q", f.read(8))
                if n > 1 << 20:
                    raise ValueError("string too long")
                return f.read(n).decode("utf-8", "replace")

            def rval(t: int):
                if t in _GGUF_SCALARS:
                    fmt = "<" + _GGUF_SCALARS[t]
                    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
                if t == 8:
                    return rstr()
                if t == 9:
                    et, n = struct.unpack("<IQ", f.read(12))
                    if et in _GGUF_SCALARS:   # skip numeric arrays without reading them
                        f.seek(n * struct.calcsize("<" + _GGUF_SCALARS[et]), 1)
                    else:
                        for _ in range(n):
                            rval(et)
                    return None
                raise ValueError(f"unknown GGUF type {t}")

            for _ in range(min(n_kv, max_keys)):
                k = rstr()
                t, = struct.unpack("<I", f.read(4))
                if k.startswith("tokenizer."):
                    break                       # the tokenizer block comes last and is huge
                v = rval(t)
                if k.startswith("general.") or k.endswith(".context_length") or k.endswith(".embedding_length"):
                    meta[k] = v
    except Exception:
        pass
    with _gguf_lock:
        _gguf_cache[key] = meta
    return meta


def _quant_from_name(fname: str) -> Optional[str]:
    m = QUANT_RE.search(SPLIT_RE.sub(".gguf", os.path.basename(fname))[:-5])
    return m.group(1).upper() if m else None


# ------------------------------------------------------------------------------ scanners
def _gguf_groups(files: Iterable[str]) -> List[Tuple[str, List[str]]]:
    """[(first file, all parts)] for a list of .gguf paths; split models (-00001-of-00003) become one entry.
    Vision projectors (mmproj) are skipped: llama.cpp cannot run them as a chat model."""
    singles, splits = [], {}
    for p in files:
        name = os.path.basename(p)
        if not name.lower().endswith(".gguf") or "mmproj" in name.lower():
            continue
        m = SPLIT_RE.search(name)
        if m:
            splits.setdefault(SPLIT_RE.sub("", p), []).append(p)
        else:
            singles.append(p)
    out = [(p, [p]) for p in singles]
    for parts in splits.values():
        parts.sort()
        out.append((parts[0], parts))
    return out


def _walk_gguf(root: str, skip: Iterable[str] = ()) -> List[str]:
    skip = {_norm(s) for s in skip}
    found = []
    if not os.path.isdir(root):
        return found
    for r, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if _norm(os.path.join(r, d)) not in skip and d not in (".cache", ".git")]
        found += [os.path.join(r, n) for n in names if n.lower().endswith(".gguf")]
    return found


def _gguf_entry(first: str, parts: List[str], source: str, switch_id: str, repo: Optional[str] = None) -> Dict[str, Any]:
    meta = read_gguf_meta(first)
    arch = meta.get("general.architecture")
    ftype = meta.get("general.file_type")
    quant = FILE_TYPES.get(ftype) if isinstance(ftype, int) else None
    size = sum(os.path.getsize(p) for p in parts if os.path.exists(p))
    fname = os.path.basename(first)
    return {
        "name": meta.get("general.name") or SPLIT_RE.sub(".gguf", fname)[:-5],
        "kind": "chat",
        "format": "GGUF",
        "source": source,
        "repo": repo,
        "file": fname if len(parts) == 1 else f"{fname} (+{len(parts) - 1} parts)",
        "path": first,
        "size_bytes": size,
        "quant": _quant_from_name(fname) or quant,
        "architecture": arch,
        "params": meta.get("general.size_label"),
        "trained_context": meta.get(f"{arch}.context_length") if arch else None,
        "modified": _mtime(first),
        "switch_id": switch_id,
    }


def _known_id_for(path: str, gguf_root: str, known_ids: Iterable[str], local_dir_for, pick_files) -> Optional[str]:
    """The '<repo>:<quant>' id whose download folder and quant match this file (so it keeps its tuned context)."""
    d = _norm(os.path.dirname(path))
    for mid in known_ids:
        if not mid or mid.lower().endswith(".gguf"):
            continue
        try:
            if _norm(local_dir_for(mid)) != d:
                continue
            quant = mid.partition(":")[2] or "Q4_K_M"
            if pick_files([os.path.basename(path)], quant):
                return mid
        except Exception:
            continue
    return None


def scan_llama_dir(gguf_root: str, known_ids: Iterable[str], local_dir_for, pick_files) -> List[Dict[str, Any]]:
    out = []
    known_ids = list(known_ids)
    for first, parts in _gguf_groups(_walk_gguf(gguf_root)):
        mid = _known_id_for(first, gguf_root, known_ids, local_dir_for, pick_files)
        out.append(_gguf_entry(first, parts, "K13 GGUF folder", mid or os.path.abspath(first),
                               repo=mid.partition(":")[0] if mid else None))
    return out


def scan_gguf_folder(root: str, source: str) -> List[Dict[str, Any]]:
    return [_gguf_entry(first, parts, source, os.path.abspath(first)) for first, parts in _gguf_groups(_walk_gguf(root))]


def _hf_repo_id(folder: str) -> Optional[Tuple[str, str]]:
    """'models--Qwen--Qwen3-8B-GGUF' -> ('model', 'Qwen/Qwen3-8B-GGUF')."""
    kind, _, rest = folder.partition("--")
    if kind not in ("models", "datasets", "spaces") or not rest:
        return None
    return kind[:-1], rest.replace("--", "/")


def _looks_like_embedding(cfg: Dict[str, Any]) -> bool:
    archs = " ".join(cfg.get("architectures") or []).lower()
    mtype = str(cfg.get("model_type", "")).lower()
    if any(x in archs for x in ("causallm", "conditionalgeneration", "seq2seq")):
        return False
    return any(h in archs or h in mtype for h in EMBED_ARCH_HINTS) or "sentence" in archs


def _read_json(path: str) -> Dict[str, Any]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def scan_hf_cache(cache: str) -> List[Dict[str, Any]]:
    """GGUF files (switchable chat models) and other model repos (listed, not switchable) in the HF cache."""
    out = []
    if not os.path.isdir(cache):
        return out
    for folder in sorted(os.listdir(cache)):
        rid = _hf_repo_id(folder)
        if not rid or rid[0] != "model":
            continue
        repo = rid[1]
        snaps = os.path.join(cache, folder, "snapshots")
        if not os.path.isdir(snaps):
            continue
        ggufs = _walk_gguf(snaps)
        if ggufs:
            seen = set()
            for first, parts in _gguf_groups(ggufs):
                fname = os.path.basename(first)
                if fname in seen:     # the same file in an older snapshot
                    continue
                seen.add(fname)
                out.append(_gguf_entry(first, parts, "Hugging Face cache", os.path.abspath(first), repo=repo))
            continue
        # A non-GGUF repo: source weights / tokenizers (e.g. what the embedding export downloaded)
        cfg = {}
        for s in os.listdir(snaps):
            cfg = _read_json(os.path.join(snaps, s, "config.json"))
            if cfg:
                break
        out.append({
            "name": repo.split("/")[-1], "kind": "embedding" if _looks_like_embedding(cfg) else ("other" if not cfg else "chat"),
            "format": "HF (safetensors / PyTorch)", "source": "Hugging Face cache", "repo": repo, "file": None,
            "path": os.path.join(cache, folder), "size_bytes": _dir_size(os.path.join(cache, folder, "blobs")),
            "quant": str(cfg.get("torch_dtype") or cfg.get("dtype") or "") or None,
            "architecture": ", ".join(cfg.get("architectures") or []) or cfg.get("model_type"),
            "params": None, "trained_context": cfg.get("max_position_embeddings"),
            "dims": cfg.get("hidden_size") if _looks_like_embedding(cfg) else None,
            "modified": _mtime(os.path.join(cache, folder)),
            # embedding repos can be exported to OpenVINO by a switch; HF chat weights cannot run in llama.cpp
            "switch_id": repo if _looks_like_embedding(cfg) else None,
        })
    return out


def scan_openvino_dir(models_dir: str, known_embed_ids: Iterable[str], switchable: bool = True) -> List[Dict[str, Any]]:
    """OpenVINO IR models (subfolders with openvino_model.xml), normally the NPU embedding models."""
    out = []
    if not os.path.isdir(models_dir):
        return out
    by_folder = {m.split("/")[-1].lower(): m for m in known_embed_ids if m}
    for root, dirs, names in os.walk(models_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        if "openvino_model.xml" not in names:
            continue
        dirs[:] = []
        folder = os.path.basename(root)
        cfg = _read_json(os.path.join(root, "config.json"))
        is_embed = _looks_like_embedding(cfg) if cfg else True
        orig = str(cfg.get("_name_or_path") or "")
        if folder.lower() in by_folder:
            repo = by_folder[folder.lower()]
        elif "/" in orig and orig.split("/")[-1].lower() == folder.lower():
            repo = orig
        else:
            repo = f"local/{folder}"   # load_embed_model finds it by folder name (the part after '/')
        # the server loads embedding models from MODELS_DIR\<folder>, so only direct children are switchable
        direct = switchable and _norm(os.path.dirname(root)) == _norm(models_dir)
        out.append({
            "name": folder, "kind": "embedding" if is_embed else "chat", "format": "OpenVINO IR",
            "source": "OpenVINO models folder", "repo": None if repo.startswith("local/") else repo,
            "file": "openvino_model.xml", "path": root, "size_bytes": _dir_size(root),
            "quant": str(cfg.get("torch_dtype") or cfg.get("dtype") or "") or None,
            "architecture": ", ".join(cfg.get("architectures") or []) or cfg.get("model_type"),
            "params": None, "trained_context": cfg.get("max_position_embeddings"),
            "dims": cfg.get("hidden_size") if is_embed else None,
            "modified": _mtime(os.path.join(root, "openvino_model.xml")),
            "switch_id": repo if (is_embed and direct) else None,
        })
    return out


def scan_all(gguf_root: str, ov_models_dir: str, known_chat_ids: Iterable[str], known_embed_ids: Iterable[str],
             local_dir_for, pick_files) -> Dict[str, Any]:
    """Everything above, de-duplicated by path, plus the folders that were scanned."""
    entries: List[Dict[str, Any]] = []
    errors: List[str] = []
    scanned: List[Dict[str, Any]] = []

    def run(label: str, path: str, fn):
        scanned.append({"label": label, "path": path, "exists": os.path.isdir(path)})
        try:
            entries.extend(fn())
        except Exception as e:  # one unreadable folder must not hide the rest
            errors.append(f"{label} ({path}): {e}")

    run("K13 GGUF folder", gguf_root, lambda: scan_llama_dir(gguf_root, known_chat_ids, local_dir_for, pick_files))
    run("OpenVINO models folder", ov_models_dir, lambda: scan_openvino_dir(ov_models_dir, known_embed_ids))
    llama_cache = default_llama_cache()
    run("llama.cpp cache", llama_cache, lambda: scan_gguf_folder(llama_cache, "llama.cpp cache"))
    hf = default_hf_cache()
    run("Hugging Face cache", hf, lambda: scan_hf_cache(hf))
    for d in extra_dirs():
        run("EXTRA_MODEL_DIRS", d, lambda d=d: scan_gguf_folder(d, "Extra folder") + scan_openvino_dir(d, known_embed_ids, switchable=False))

    seen, unique = set(), []
    for e in entries:
        k = _norm(e["path"])
        if k in seen:
            continue
        seen.add(k)
        unique.append(e)
    return {"models": unique, "scanned": scanned, "errors": errors}
