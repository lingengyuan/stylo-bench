"""v0.7.0 GPU neural-stylometry forensic pipeline for stylo-bench.

Designed to run on Colab GPU (T4/A100, 4-bit NF4 QLoRA) or Apple Silicon MPS
(frozen hidden-state probing), while keeping all split, masking, chunking,
checkpoint, and schema helpers pure-Python/NumPy for local unit testing.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_LAYERS = (4, 8, 12, 16, 20, 24, 28)

# Unambiguous Hongloumeng character names & kin appellations for anti-leakage masking.
# Deliberately excludes ordinary nouns (e.g., 桂花/珍珠/翡翠/玻璃).
_RAW_CHARACTER_NAMES = (
    "贾宝玉", "林黛玉", "薛宝钗", "史湘云", "贾探春", "贾迎春", "贾惜春", "贾元春",
    "贾巧姐", "王熙凤", "林如海", "薛姨妈", "薛宝琴", "王夫人", "邢夫人", "尤二姐",
    "尤三姐", "秦可卿", "贾雨村", "甄士隐", "甄宝玉", "妙玉", "李纨", "柳湘莲",
    "蒋玉菡", "北静王", "刘姥姥", "王善保家的", "周瑞家的", "傻大姐", "赵姨娘",
    "周姨娘", "夏金桂", "宝二爷", "林姑娘", "宝姑娘", "薛姑娘", "凤丫头", "林妹妹",
    "宝姐姐", "琏二爷", "珍大爷", "冯紫英", "冷子兴", "张道士", "王子腾", "夏守忠",
    "多姑娘", "马道婆",
    "宝玉", "黛玉", "宝钗", "宝琴", "湘云", "探春", "迎春", "惜春", "元春", "巧姐",
    "凤姐", "熙凤", "可卿", "贾母", "贾敬", "贾赦", "贾政", "贾珍", "贾琏", "贾蓉",
    "贾兰", "贾环", "贾芸", "贾蔷", "贾瑞", "薛蟠", "尤氏", "秦钟", "袭人", "晴雯",
    "平儿", "紫鹃", "麝月", "鸳鸯", "小红", "司棋", "香菱", "英莲", "秋纹", "碧痕",
    "金钏", "玉钏", "彩云", "彩霞", "侍书", "入画", "莺儿", "雪雁", "芳官", "藕官",
    "蕊官", "龄官", "抱琴", "翠缕", "素云", "茗烟", "焙茗", "兴儿", "焦大", "赖大",
    "秋桐", "宝蟾", "鲍二", "戴权", "水溶",
)
DEFAULT_CHARACTER_NAMES: Tuple[str, ...] = tuple(
    sorted(set(_RAW_CHARACTER_NAMES), key=len, reverse=True)
)
_CHARACTER_REGEX = re.compile("|".join(re.escape(n) for n in DEFAULT_CHARACTER_NAMES))


def mask_person_entities(
    text: str,
    placeholder: str = "<PERSON>",
    names: Optional[Sequence[str]] = None,
) -> Tuple[str, int]:
    """Replace character names/appellations with a neutral placeholder.

    Returns (masked_text, replacement_count). Longest names match first so
    full names (e.g. '贾宝玉') are not partially consumed ('宝玉').
    """
    if names is None:
        return _CHARACTER_REGEX.subn(placeholder, text)
    ordered = sorted(set(names), key=len, reverse=True)
    if not ordered:
        return text, 0
    pattern = re.compile("|".join(re.escape(n) for n in ordered))
    return pattern.subn(placeholder, text)


def compute_chunk_ranges(
    seq_len: int,
    max_len: int = 1024,
    stride: Optional[int] = None,
    max_chunks: int = 6,
) -> List[Tuple[int, int]]:
    """Return evenly distributed (start, end) slices covering the full sequence."""
    if seq_len <= 0:
        return []
    if max_len <= 0:
        raise ValueError("max_len must be positive")
    if seq_len <= max_len:
        return [(0, seq_len)]

    step = stride if (stride is not None and stride > 0) else max_len
    starts = list(range(0, seq_len - max_len + 1, step))
    last_start = seq_len - max_len
    if starts[-1] != last_start:
        starts.append(last_start)

    if max_chunks > 0 and len(starts) > max_chunks:
        pick = np.linspace(0, len(starts) - 1, max_chunks).round().astype(int)
        starts = [starts[i] for i in dict.fromkeys(pick.tolist())]

    return [(s, s + max_len) for s in starts]


def make_fold_seed(base_seed: int, fold: int, arm: str) -> int:
    """Deterministic cross-process seed unique to (base_seed, fold, arm)."""
    digest = hashlib.blake2b(f"{base_seed}:{fold}:{arm}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") % (2**31 - 1)


def stratified_kfold_indices(
    labels: Sequence[int],
    n_splits: int = 5,
    seed: int = 42,
) -> List[Tuple[List[int], List[int]]]:
    """Pure-NumPy stratified K-fold returning (train_indices, val_indices)."""
    y = np.asarray(labels)
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    classes = np.unique(y)
    rng = np.random.default_rng(seed)

    per_fold_val: List[List[int]] = [[] for _ in range(n_splits)]
    for cls in classes:
        idx = np.where(y == cls)[0]
        if len(idx) < n_splits:
            raise ValueError(f"class {cls} has {len(idx)} samples < n_splits={n_splits}")
        rng.shuffle(idx)
        for fold_i, chunk in enumerate(np.array_split(idx, n_splits)):
            per_fold_val[fold_i].extend(int(x) for x in chunk.tolist())

    all_idx = set(range(len(y)))
    splits: List[Tuple[List[int], List[int]]] = []
    for val in per_fold_val:
        val_sorted = sorted(val)
        val_set = set(val_sorted)
        tr_sorted = sorted(all_idx - val_set)
        splits.append((tr_sorted, val_sorted))
    return splits


def resolve_layer_indices(
    num_hidden_layers: int,
    requested: Optional[Sequence[int]] = None,
) -> List[int]:
    """Filter layer indices to valid Transformer block outputs [1, num_hidden_layers]."""
    cand = requested if requested is not None else DEFAULT_LAYERS
    valid = sorted({int(l) for l in cand if 1 <= int(l) <= num_hidden_layers})
    if not valid:
        mid = max(1, num_hidden_layers // 2)
        return [mid]
    return valid


def save_checkpoint_atomic(path: Path, data: Dict[str, Any]) -> None:
    """Atomically write JSON checkpoint so Colab disconnects never corrupt progress."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_checkpoint(path: Path) -> Dict[str, Any]:
    """Load an existing JSON checkpoint or return an empty dict."""
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def summarize_delta_nll_curve(
    delta_nll: Sequence[float],
    split: int = 80,
) -> Dict[str, Any]:
    """Summarize ΔNLL = NLL(Pre80) - NLL(Post80) (>0 means leans Post-80)."""
    arr = np.asarray(delta_nll, dtype=float)
    n = len(arr)
    y = np.array([0] * split + [1] * (n - split))
    acc = float(np.mean((arr > 0.0) == (y == 1)))
    p1 = arr[:split]
    p2 = arr[split:]
    p1_mu = float(np.mean(p1))
    p1_sd = float(np.std(p1)) or 1e-9

    def _z(idx: int) -> float:
        return round((float(arr[idx]) - p1_mu) / p1_sd, 2)

    out: Dict[str, Any] = {
        "accuracy": round(acc, 4),
        "p1_mean": round(p1_mu, 4),
        "p1_std": round(p1_sd, 4),
        "p2_mean": round(float(np.mean(p2)), 4),
        "delta_nll_120": [round(float(x), 4) for x in arr.tolist()],
    }
    if n == 120:
        out.update({
            "ch64_delta_nll": round(float(arr[63]), 4),
            "ch67_delta_nll": round(float(arr[66]), 4),
            "ch80_delta_nll": round(float(arr[79]), 4),
            "ch81_delta_nll": round(float(arr[80]), 4),
            "ch64_z": _z(63),
            "ch67_z": _z(66),
            "ch80_z": _z(79),
            "ch81_z": _z(80),
        })
    return out


def build_v07_payload(
    *,
    model_id: str,
    layer_sweep: List[Dict[str, Any]],
    qlora_nll_curve: Optional[Dict[str, Any]] = None,
    masked_person_nll_curve: Optional[Dict[str, Any]] = None,
    ch67_liezang_vs_chengyi_nll: Optional[Dict[str, Any]] = None,
    masked_layer_sweep: Optional[List[Dict[str, Any]]] = None,
    federalist_gpu: Optional[Dict[str, Any]] = None,
    henry_viii_gpu: Optional[Dict[str, Any]] = None,
    n_folds: int = 5,
    notes: str = "",
) -> Dict[str, Any]:
    """Assemble the canonical hongloumeng.v07_gpu_neural schema."""
    best_layer = max(layer_sweep, key=lambda r: (r["cv_accuracy"], r.get("roc_auc", 0.0))) if layer_sweep else None
    payload: Dict[str, Any] = {
        "model": model_id,
        "n_folds_qlora": n_folds,
        "best_probe_layer": best_layer["layer"] if best_layer else None,
        "best_probe_accuracy": best_layer["cv_accuracy"] if best_layer else None,
        "layer_sweep": layer_sweep,
        "masked_layer_sweep": masked_layer_sweep or [],
        "qlora_nll_curve": qlora_nll_curve or {},
        "masked_person_nll_curve": masked_person_nll_curve or {},
        "ch67_liezang_vs_chengyi_nll": ch67_liezang_vs_chengyi_nll or {},
        "cross_lingual": {
            "federalist": federalist_gpu or {},
            "henry_viii": henry_viii_gpu or {},
        },
        "notes": notes,
    }
    return payload


def merge_v07_into_benchmark(
    benchmark_path: Path,
    v07_result: Dict[str, Any],
    out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Merge v07_gpu_neural into results/benchmark_results.json and return updated dict."""
    bm = json.loads(benchmark_path.read_text(encoding="utf-8"))
    bm["hongloumeng"]["v07_gpu_neural"] = v07_result

    cross = v07_result.get("cross_lingual") or {}
    if cross.get("federalist"):
        bm["federalist"]["gpu_neural"] = cross["federalist"]
    if cross.get("henry_viii"):
        bm["henry_viii"]["gpu_neural"] = cross["henry_viii"]

    if v07_result.get("layer_sweep") and v07_result.get("qlora_nll_curve"):
        bm["version"] = "0.7.0"

    target = out_path if out_path is not None else benchmark_path
    target.write_text(json.dumps(bm, ensure_ascii=False, indent=2), encoding="utf-8")
    return bm


def load_ch67_variants(repo_root: Path) -> Dict[str, str]:
    """Load the three Ch.67 editions (Liezang, Wiki Cheng-Gao, Pure Cheng-Yi)."""
    from .corpora import load_hongloumeng_chengyi

    raw_dir = repo_root / "data" / "raw"
    cy_docs = load_hongloumeng_chengyi(raw_dir / "hlm_edition3.txt")
    variants: Dict[str, str] = {"chengyi": cy_docs[66].text}

    zy_raw = raw_dir / "zhiyan_wikisource_80_raw.json"
    zy_clean = raw_dir / "zhiyan_wikisource_80_clean.json"
    if zy_raw.exists():
        from .zhiyan_forensics import parse_zhiyan_wikisource_80

        cleaned, ch67_cg = parse_zhiyan_wikisource_80(zy_raw, clean_out_path=None)
        variants["liezang"] = cleaned[66]["main_text"]
        if ch67_cg:
            variants["wiki_chenggao"] = ch67_cg
    elif zy_clean.exists():
        cleaned = json.loads(zy_clean.read_text(encoding="utf-8"))
        variants["liezang"] = cleaned[66]["main_text"]
    return variants


# ---------------------------------------------------------------------------
# GPU / PyTorch / Transformers / PEFT runtime (lazy imports)
# ---------------------------------------------------------------------------

def _pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_causal_lm(
    model_id: str,
    load_in_4bit: bool = True,
    prepare_kbit: bool = False,
) -> Tuple[Any, Any, str]:
    """Load tokenizer and CausalLM for CUDA (4-bit NF4) or MPS/CPU (fp16/fp32)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = _pick_device()
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if device == "cuda" and load_in_4bit:
        from transformers import BitsAndBytesConfig

        compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        if prepare_kbit:
            from peft import prepare_model_for_kbit_training

            # Run exactly ONCE on the base model; never inside the fold loop.
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
    else:
        torch_dtype = torch.float16 if device in ("cuda", "mps") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype)
        model.to(device)

    model.eval()
    return model, tokenizer, device


def extract_multilayer_embeddings(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    layers: Sequence[int],
    max_len: int = 1024,
    max_chunks: int = 4,
) -> Dict[int, np.ndarray]:
    """Extract mean-pooled hidden states across evenly spaced chunks in one forward pass per chunk."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    per_layer: Dict[int, List[np.ndarray]] = {int(l): [] for l in layers}

    with torch.no_grad():
        for txt in texts:
            ids = tokenizer(txt, return_tensors="pt", truncation=False, add_special_tokens=True)["input_ids"][0]
            ranges = compute_chunk_ranges(len(ids), max_len=max_len, max_chunks=max_chunks)
            layer_sums: Dict[int, np.ndarray] = {}
            layer_weights = 0.0
            for s, e in ranges:
                inp = ids[s:e].unsqueeze(0).to(device)
                out = model(inp, output_hidden_states=True, use_cache=False)
                w = float(e - s)
                for l in layers:
                    li = int(l)
                    vec = out.hidden_states[li][0].float().mean(dim=0).cpu().numpy()
                    if li in layer_sums:
                        layer_sums[li] += vec * w
                    else:
                        layer_sums[li] = vec * w
                layer_weights += w
            denom = max(layer_weights, 1.0)
            for l in layers:
                li = int(l)
                per_layer[li].append(layer_sums[li] / denom)

    return {l: np.vstack(vecs) for l, vecs in per_layer.items()}


def run_linear_probe_cv(
    X: np.ndarray,
    y: Sequence[int],
    *,
    n_splits: int = 10,
    seed: int = 42,
    C: float = 0.5,
    loo: bool = False,
) -> Dict[str, Any]:
    """Balanced LogisticRegression CV on frozen layer embeddings."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y_arr = np.asarray(y, dtype=int)
    n = len(y_arr)
    if loo:
        splits = [([j for j in range(n) if j != i], [i]) for i in range(n)]
    else:
        splits = stratified_kfold_indices(y_arr, n_splits=n_splits, seed=seed)

    oof_prob = np.zeros(n, dtype=float)
    for tr, va in splits:
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=C, class_weight="balanced", max_iter=1000),
        )
        clf.fit(X[tr], y_arr[tr])
        oof_prob[va] = clf.predict_proba(X[va])[:, 1]

    acc = float(np.mean((oof_prob >= 0.5) == y_arr))
    auc = float(roc_auc_score(y_arr, oof_prob)) if len(np.unique(y_arr)) == 2 else 0.0
    out: Dict[str, Any] = {
        "cv_accuracy": round(acc, 4),
        "roc_auc": round(auc, 4),
        "oof_probs": [round(float(p), 4) for p in oof_prob.tolist()],
    }
    if n == 120:
        out.update({
            "ch64_prob_p2": round(float(oof_prob[63]), 4),
            "ch67_prob_p2": round(float(oof_prob[66]), 4),
            "ch80_prob_p2": round(float(oof_prob[79]), 4),
            "ch81_prob_p2": round(float(oof_prob[80]), 4),
        })
    return out


def run_layer_sweep(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    labels: Sequence[int],
    *,
    requested_layers: Optional[Sequence[int]] = None,
    max_len: int = 1024,
    max_chunks: int = 4,
    n_splits: int = 10,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Run multi-layer frozen hidden-state linear probe sweep."""
    layers = resolve_layer_indices(model.config.num_hidden_layers, requested_layers)
    embs = extract_multilayer_embeddings(model, tokenizer, texts, layers, max_len=max_len, max_chunks=max_chunks)
    rows: List[Dict[str, Any]] = []
    for l in layers:
        res = run_linear_probe_cv(embs[l], labels, n_splits=n_splits, seed=seed)
        res["layer"] = l
        rows.append(res)
    return rows


def eval_nll_bits_per_token(
    model: Any,
    tokenizer: Any,
    text: str,
    *,
    max_len: int = 1024,
    stride: Optional[int] = None,
    max_chunks: int = 6,
) -> float:
    """Token-weighted average cross-entropy (bits/token) across chunks covering the text."""
    import torch

    model.eval()
    device = next(model.parameters()).device
    ids = tokenizer(text, return_tensors="pt", truncation=False, add_special_tokens=True)["input_ids"][0]
    if len(ids) < 2:
        return 0.0
    ranges = compute_chunk_ranges(len(ids), max_len=max_len, stride=stride, max_chunks=max_chunks)

    total_nll_nats = 0.0
    total_pred_tokens = 0
    with torch.no_grad():
        for s, e in ranges:
            n_pred = (e - s) - 1
            if n_pred <= 0:
                continue
            inp = ids[s:e].unsqueeze(0).to(device)
            loss = float(model(inp, labels=inp, use_cache=False).loss.item())
            total_nll_nats += loss * n_pred
            total_pred_tokens += n_pred

    if total_pred_tokens == 0:
        return 0.0
    return (total_nll_nats / total_pred_tokens) / math.log(2.0)


def _train_and_score_lora_arm(
    base_model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    train_indices: Sequence[int],
    val_indices: Sequence[int],
    extra_texts: Optional[Dict[str, str]],
    *,
    lora_r: int = 8,
    lora_alpha: int = 16,
    lora_dropout: float = 0.05,
    steps: int = 60,
    grad_accum: int = 4,
    train_seq_len: int = 512,
    eval_max_len: int = 1024,
    eval_max_chunks: int = 6,
    lr: float = 2e-4,
    seed: int = 42,
) -> Tuple[Dict[int, float], Dict[str, float], Any]:
    """Mount a fresh LoRA adapter, train, score val + extra texts, then cleanly unload."""
    import torch
    from peft import LoraConfig, get_peft_model

    device = next(base_model.parameters()).device
    prev_use_cache = getattr(base_model.config, "use_cache", True)
    base_model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=lora_dropout,
        task_type="CAUSAL_LM",
    )
    peft_model = get_peft_model(base_model, lora_cfg)
    try:
        opt = torch.optim.AdamW(
            (p for p in peft_model.parameters() if p.requires_grad),
            lr=lr,
        )
        rng = np.random.default_rng(seed)

        # Pre-tokenize training chapters once per arm to avoid repeated tokenization overhead.
        tok_cache = {
            int(i): tokenizer(texts[i], return_tensors="pt", truncation=False, add_special_tokens=True)["input_ids"][0]
            for i in train_indices
        }
        order: List[int] = []
        peft_model.train()
        opt.zero_grad(set_to_none=True)

        for step in range(steps):
            for _ in range(grad_accum):
                if not order:
                    order = [int(i) for i in train_indices]
                    rng.shuffle(order)
                idx = order.pop()
                ids = tok_cache[idx]
                if len(ids) > train_seq_len:
                    st = int(rng.integers(0, len(ids) - train_seq_len + 1))
                    inp = ids[st: st + train_seq_len].unsqueeze(0).to(device)
                else:
                    inp = ids.unsqueeze(0).to(device)
                loss = peft_model(inp, labels=inp, use_cache=False).loss / grad_accum
                loss.backward()
            torch.nn.utils.clip_grad_norm_(peft_model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        peft_model.eval()
        val_nll = {
            int(i): round(
                eval_nll_bits_per_token(
                    peft_model, tokenizer, texts[i],
                    max_len=eval_max_len, max_chunks=eval_max_chunks,
                ),
                5,
            )
            for i in val_indices
        }
        extra_nll: Dict[str, float] = {}
        if extra_texts:
            for k, txt in extra_texts.items():
                extra_nll[k] = round(
                    eval_nll_bits_per_token(
                        peft_model, tokenizer, txt,
                        max_len=eval_max_len, max_chunks=eval_max_chunks,
                    ),
                    5,
                )
    finally:
        # Unload cleanly so the shared base_model has zero adapter carryover across folds.
        base_model = peft_model.unload()
        base_model.config.use_cache = prev_use_cache
        base_model.eval()
        del peft_model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return val_nll, extra_nll, base_model


def run_qlora_cv_experiment(
    base_model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    labels: Sequence[int],
    *,
    checkpoint_path: Path,
    tag: str = "raw",
    n_folds: int = 5,
    seed: int = 42,
    steps: int = 60,
    grad_accum: int = 4,
    lr: float = 2e-4,
    lora_r: int = 8,
    train_seq_len: int = 512,
    eval_max_len: int = 1024,
    eval_max_chunks: int = 6,
    ch67_variants: Optional[Dict[str, str]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Any]:
    """Run leak-free stratified K-fold QLoRA ΔNLL with per-fold atomic checkpointing."""
    y = np.asarray(labels, dtype=int)
    splits = stratified_kfold_indices(y, n_splits=n_folds, seed=seed)
    ckpt = load_checkpoint(checkpoint_path)
    section = ckpt.setdefault(tag, {})

    for fold_i, (tr, va) in enumerate(splits):
        fkey = f"fold_{fold_i}"
        if fkey in section:
            print(f"[{tag}] skip completed {fkey}")
            continue

        tr_pre = [i for i in tr if y[i] == 0]
        tr_post = [i for i in tr if y[i] == 1]
        # Score Ch.67 alternative manuscripts ONLY on the fold where Ch.67 (idx 66) is held out.
        extras = ch67_variants if (ch67_variants and 66 in va) else None

        print(f"[{tag}] {fkey}: training Pre80 ({len(tr_pre)} ch) & Post80 ({len(tr_post)} ch), eval {len(va)} ch...")
        nll_pre, extra_pre, base_model = _train_and_score_lora_arm(
            base_model, tokenizer, texts, tr_pre, va, extras,
            lora_r=lora_r, steps=steps, grad_accum=grad_accum,
            train_seq_len=train_seq_len, eval_max_len=eval_max_len,
            eval_max_chunks=eval_max_chunks, lr=lr,
            seed=make_fold_seed(seed, fold_i, f"{tag}_pre"),
        )
        nll_post, extra_post, base_model = _train_and_score_lora_arm(
            base_model, tokenizer, texts, tr_post, va, extras,
            lora_r=lora_r, steps=steps, grad_accum=grad_accum,
            train_seq_len=train_seq_len, eval_max_len=eval_max_len,
            eval_max_chunks=eval_max_chunks, lr=lr,
            seed=make_fold_seed(seed, fold_i, f"{tag}_post"),
        )
        section[fkey] = {
            "val_indices": va,
            "nll_pre80": {str(k): v for k, v in nll_pre.items()},
            "nll_post80": {str(k): v for k, v in nll_post.items()},
            "ch67_extra_pre80": extra_pre,
            "ch67_extra_post80": extra_post,
        }
        save_checkpoint_atomic(checkpoint_path, ckpt)

    n = len(texts)
    delta_nll = [0.0] * n
    nll_pre_all = [0.0] * n
    nll_post_all = [0.0] * n
    ch67_extra: Dict[str, Any] = {}
    for fold_i in range(n_folds):
        f = section[f"fold_{fold_i}"]
        for idx_s, pre_v in f["nll_pre80"].items():
            idx = int(idx_s)
            post_v = f["nll_post80"][idx_s]
            nll_pre_all[idx] = float(pre_v)
            nll_post_all[idx] = float(post_v)
            delta_nll[idx] = float(pre_v) - float(post_v)
        if f.get("ch67_extra_pre80"):
            for k, pre_v in f["ch67_extra_pre80"].items():
                post_v = f["ch67_extra_post80"][k]
                ch67_extra[k] = {
                    "nll_pre80": round(float(pre_v), 5),
                    "nll_post80": round(float(post_v), 5),
                    "delta_nll": round(float(pre_v) - float(post_v), 5),
                }

    summary = summarize_delta_nll_curve(delta_nll, split=int(np.sum(y == 0)))
    summary["nll_pre80_120"] = [round(x, 5) for x in nll_pre_all]
    summary["nll_post80_120"] = [round(x, 5) for x in nll_post_all]
    summary["tag"] = tag
    summary["n_folds"] = n_folds
    summary["steps_per_arm"] = steps
    return summary, ch67_extra, base_model


def run_cross_lingual_gpu_benchmarks(
    model: Any,
    tokenizer: Any,
    repo_root: Path,
    *,
    layer: int,
    max_len: int = 1024,
    max_chunks: int = 4,
    seed: int = 42,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Run frozen hidden-state probes on Federalist Papers and Henry VIII."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from .corpora import load_federalist
    from .extreme import parse_henry_viii_scenes

    raw_dir = repo_root / "data" / "raw"

    # 1. Federalist Papers: 51 Hamilton (0) vs 14 Madison (1), then predict 12 disputed
    fed_docs = load_federalist(raw_dir / "pg1404_federalist.txt")
    hm_docs = [d for d in fed_docs if d.author in ("Hamilton", "Madison")]
    disp_docs = [d for d in fed_docs if d.author == "Disputed"]
    hm_texts = [d.text for d in hm_docs]
    hm_y = [0 if d.author == "Hamilton" else 1 for d in hm_docs]
    disp_texts = [d.text for d in disp_docs]

    all_fed_embs = extract_multilayer_embeddings(
        model, tokenizer, hm_texts + disp_texts, [layer], max_len=max_len, max_chunks=max_chunks
    )[layer]
    X_hm = all_fed_embs[: len(hm_docs)]
    X_disp = all_fed_embs[len(hm_docs):]

    hm_cv = run_linear_probe_cv(X_hm, hm_y, n_splits=10, seed=seed)
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000))
    clf.fit(X_hm, hm_y)
    disp_probs = clf.predict_proba(X_disp)[:, 1]
    disp_madison_cnt = int(np.sum(disp_probs >= 0.5))
    fed_gpu = {
        "layer": layer,
        "hm_10fold_cv_accuracy": hm_cv["cv_accuracy"],
        "hm_roc_auc": hm_cv["roc_auc"],
        "disputed_madison_count": disp_madison_cnt,
        "disputed_total": len(disp_docs),
        "disputed_predictions": [
            {"doc_id": d.doc_id, "prob_madison": round(float(p), 4), "pred": "Madison" if p >= 0.5 else "Hamilton"}
            for d, p in zip(disp_docs, disp_probs)
        ],
    }

    # 2. Henry VIII: 17 scenes LOO-CV (Shakespeare=0, Fletcher=1)
    h8_segs = parse_henry_viii_scenes(raw_dir / "controls" / "pg1541_henry_viii.txt")
    h8_texts = [s["text"] for s in h8_segs]
    h8_y = [0 if s["author"] == "Shakespeare" else 1 for s in h8_segs]
    X_h8 = extract_multilayer_embeddings(
        model, tokenizer, h8_texts, [layer], max_len=max_len, max_chunks=max_chunks
    )[layer]
    h8_cv = run_linear_probe_cv(X_h8, h8_y, loo=True, seed=seed)
    scene_rows = []
    for seg, p in zip(h8_segs, h8_cv["oof_probs"]):
        pred = "Fletcher" if p >= 0.5 else "Shakespeare"
        scene_rows.append({
            "scene": seg["scene"],
            "ground_truth": seg["author"],
            "prob_fletcher": p,
            "pred": pred,
            "correct": pred == seg["author"],
        })
    h8_map = {r["scene"]: r for r in scene_rows}
    h8_gpu = {
        "layer": layer,
        "loo_accuracy": h8_cv["cv_accuracy"],
        "loo_correct": int(sum(1 for r in scene_rows if r["correct"])),
        "total_segments": len(scene_rows),
        "roc_auc": h8_cv["roc_auc"],
        "act3_scene2_handover": {
            "III.ii-a_prob_fletcher": h8_map["III.ii-a"]["prob_fletcher"],
            "III.ii-a_correct": h8_map["III.ii-a"]["correct"],
            "III.ii-b_prob_fletcher": h8_map["III.ii-b"]["prob_fletcher"],
            "III.ii-b_correct": h8_map["III.ii-b"]["correct"],
        },
        "scenes": scene_rows,
    }
    return fed_gpu, h8_gpu
