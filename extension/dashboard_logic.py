"""Model, checkpoint, generation, and fixed-evaluation logic for the demo."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import sqlite3
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
EXTENSION_DIR = ROOT / "extension"
CACHE_DIR = EXTENSION_DIR / "cache"
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data" / "tinystories"
TEAM_A_SRC = ROOT / "team_a" / "src"
if str(TEAM_A_SRC) not in sys.path:
    sys.path.insert(0, str(TEAM_A_SRC))

from model import GPT  # noqa: E402

EOS_ID = 0
ROLE_KEYS = ("paper", "large", "small")
ROLE_NAMES = {
    "paper": "Gần N_opt (fit IsoFLOP của nhóm)",
    "large": "Quá to, học vội",
    "small": "Quá nhỏ, học quá lâu",
}
LOW_STEP_THRESHOLD = 500
EVAL_CACHE_PATH = CACHE_DIR / "eval_200.json"
METRICS_CACHE_PATH = CACHE_DIR / "d2_metrics.json"
ISO_PROFILE_PATH = ROOT / "analysis" / "outputs" / "isoflop_total_eval_real.json"


def _read_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _same_budget(left: float, right: float) -> bool:
    return right > 0 and abs(left - right) / right <= 1e-8


def _load_iso_profiles() -> list[dict[str, Any]]:
    if not ISO_PROFILE_PATH.is_file():
        return []
    return _read_json(ISO_PROFILE_PATH)


def iso_profile(budget: float) -> dict[str, Any] | None:
    return next(
        (
            row for row in _load_iso_profiles()
            if row.get("status") == "ok"
            and _same_budget(float(row["C"]), budget)
        ),
        None,
    )


def find_completed_runs(budget: float | None = None) -> list[dict[str, Any]]:
    """Return completed result records, optionally restricted to one budget."""
    records: list[dict[str, Any]] = []
    if not RESULTS_DIR.is_dir():
        return records
    for result_path in sorted(RESULTS_DIR.glob("C*.json")):
        run = _read_json(result_path)
        compute = run.get("compute") or {}
        if run.get("status") != "completed":
            continue
        run_budget = float(compute.get("C_target", 0))
        if budget is not None and not _same_budget(run_budget, budget):
            continue
        model = run.get("model") or {}
        results = run.get("results") or {}
        runtime = run.get("runtime") or {}
        optim = run.get("optim") or {}
        checkpoint = MODELS_DIR / f"{result_path.stem}.pt"
        records.append({
            "checkpoint": checkpoint if checkpoint.is_file() else None,
            "result_path": result_path,
            "run_id": run.get("run_id", result_path.stem),
            "model": model.get("name", ""),
            "N": float(model.get("N_total", 0)),
            "D": float(compute.get("D_tokens", 0)),
            "C": run_budget,
            "C_flops_6ND": float(compute.get("C_flops_6ND", 0)),
            "eval_loss": float(results["final_eval_loss"]),
            "train_loss": results.get(
                "final_train_loss",
                results.get("final_train_loss_smoothed"),
            ),
            "seed": int(runtime.get("seed", 0)),
            "steps": int(compute.get("steps", 0)),
            "learning_rate": float(optim.get("lr_max", 0)),
            "warmup_steps": int(optim.get("warmup_steps", 0)),
            "weight_decay": float(optim.get("weight_decay", 0)),
            "optimizer": optim.get("optimizer", "không ghi"),
            "runtime_seconds": float(runtime.get("seconds", 0)),
            "tokens_per_second": float(runtime.get("tokens_per_sec", 0)),
            "gpu": runtime.get("gpu", "không ghi"),
            "model_config": {
                key: model.get(key)
                for key in ("d_model", "n_layers", "n_heads", "d_ff")
            },
        })
    return sorted(records, key=lambda row: (row["N"], row["seed"], row["run_id"]))


def find_checkpoints(budget: float) -> list[dict[str, Any]]:
    """Return only completed checkpoint/log pairs from exactly this budget."""
    return [
        row for row in find_completed_runs(budget)
        if row["checkpoint"] is not None
    ]


def choose_default_budget(budgets: list[float] | None = None) -> float | None:
    """Prefer a budget with all three roles, then the largest eligible budget."""
    candidates = eligible_budgets() if budgets is None else list(budgets)
    if not candidates:
        return None
    role_counts = {
        budget: sum(
            pick_roles(budget, 0)[role] is not None for role in ROLE_KEYS
        )
        for budget in candidates
    }
    complete = [budget for budget in candidates if role_counts[budget] == 3]
    return max(complete or candidates)


def missing_role_reason(budget: float, role: str, seed: int = 0) -> str:
    """Explain why a role is unavailable without borrowing a checkpoint."""
    if role not in ROLE_KEYS:
        raise ValueError(f"Unknown role: {role}")
    profile = iso_profile(budget)
    if profile is None:
        return "Không có đường cong IsoFLOP đo thật để xác định vùng mục tiêu."
    n_opt = float(profile["N_opt"])
    targets = {"paper": 1.0, "large": 4.0, "small": 0.25}
    bands = {"paper": (0.5, 2.0), "large": (2.0, 8.0), "small": (0.125, 0.5)}
    low, high = bands[role]
    completed = find_completed_runs(budget)
    completed_candidates = [
        row for row in completed
        if low <= row["N"] / n_opt <= high
    ]
    checkpoint_records = find_checkpoints(budget)
    checkpoint_candidates = [
        row for row in checkpoint_records
        if low <= row["N"] / n_opt <= high
    ]
    if checkpoint_candidates and not any(row["seed"] == seed for row in checkpoint_candidates):
        available = sorted({row["seed"] for row in checkpoint_candidates})
        return (
            f"Có checkpoint phù hợp ở seed {', '.join(map(str, available))}, "
            f"nhưng không có checkpoint cho seed {seed}."
        )
    if completed_candidates and not checkpoint_candidates:
        return (
            "Có run log trong vùng mục tiêu nhưng thiếu tệp checkpoint tương ứng; "
            "dashboard không thể tải run đó."
        )
    if role == "small":
        ratios = [row["N"] / n_opt for row in checkpoint_records]
        if ratios:
            smallest_ratio = min(ratios)
            target_ratio = targets[role]
            return (
                "Lưới checkpoint không có mô hình đủ gần N_opt/4: mô hình nhỏ "
                f"nhất có N/N_opt={smallest_ratio:.3f}×, còn mục tiêu là "
                f"0.250× (lớn gấp {smallest_ratio / target_ratio:.2f} lần mục tiêu)."
            )
    if checkpoint_records:
        closest = min(
            (row["N"] / n_opt for row in checkpoint_records),
            key=lambda ratio: abs(math.log(ratio / targets[role])),
        )
        return (
            f"Lưới checkpoint đúng ngân sách chưa có mô hình trong vùng mục tiêu "
            f"{low:.3g}–{high:.3g}× N_opt; tỉ lệ gần nhất là N/N_opt={closest:.3f}× "
            f"(mục tiêu {targets[role]:.2f}×)."
        )
    if completed:
        return (
            "Có run ở ngân sách này nhưng chưa có checkpoint phù hợp để tải; "
            "không lấy checkpoint từ ngân sách khác."
        )
    return "Chưa có checkpoint hoàn tất ở đúng ngân sách này."


def runs_at_parameter_count(n_params: float) -> list[dict[str, Any]]:
    """Return measured completed runs with the same model parameter count."""
    tolerance = max(1e-6, abs(n_params) * 1e-9)
    return [
        row for row in find_completed_runs()
        if abs(row["N"] - n_params) <= tolerance
    ]


def pick_roles(budget: float, seed: int = 0) -> dict[str, Any]:
    """Choose distinct model sizes close to the three target allocations.

    A role is left empty if its target is outside a factor-of-two band. No
    checkpoint from another compute budget is ever considered.
    """
    profile = iso_profile(budget)
    n_opt = float(profile["N_opt"]) if profile else None
    roles: dict[str, Any] = {
        "budget": float(budget),
        "seed": int(seed),
        "N_opt": n_opt,
        "paper": None,
        "large": None,
        "small": None,
    }
    if not n_opt:
        return roles

    records = [
        row for row in find_checkpoints(budget)
        if row["seed"] == seed and _same_budget(float(row["C"]), budget)
    ]
    ratio_targets = {"paper": 1.0, "large": 4.0, "small": 0.25}
    bands = {"paper": (0.5, 2.0), "large": (2.0, 8.0), "small": (0.125, 0.5)}
    for role in ROLE_KEYS:
        low, high = bands[role]
        candidates = [
            row for row in records
            if low <= row["N"] / n_opt <= high
        ]
        if candidates:
            target = ratio_targets[role]
            roles[role] = min(
                candidates,
                key=lambda row: abs(math.log((row["N"] / n_opt) / target)),
            )
    return roles


def available_seeds(budget: float) -> list[int]:
    seeds = sorted({row["seed"] for row in find_checkpoints(budget)})
    return [
        seed for seed in seeds
        if sum(pick_roles(budget, seed)[role] is not None for role in ROLE_KEYS) >= 2
    ]


def eligible_budgets() -> list[float]:
    budgets = {
        float(row["C"])
        for row in _load_iso_profiles()
        if row.get("status") == "ok"
    }
    return sorted(
        budget for budget in budgets
        if sum(pick_roles(budget, 0)[role] is not None for role in ROLE_KEYS) >= 2
    )


def role_seed_records(budget: float, model_name: str) -> list[dict[str, Any]]:
    return [
        row for row in find_checkpoints(budget)
        if row["model"] == model_name
    ]


def role_budget_history(seed: int = 0) -> list[dict[str, Any]]:
    """Return each role's measured run at each fit budget for one exact seed."""
    budgets = sorted({
        float(profile["C"])
        for profile in _load_iso_profiles()
        if profile.get("status") == "ok"
    })
    rows = []
    for budget in budgets:
        selected = pick_roles(budget, seed)
        for role in ROLE_KEYS:
            record = selected[role]
            rows.append({
                "budget": budget,
                "role": role,
                "run_id": record["run_id"] if record else None,
                "model": record["model"] if record else None,
                "N": record["N"] if record else None,
                "D": record["D"] if record else None,
                "loss": record["eval_loss"] if record else None,
                "seed": record["seed"] if record else None,
                "seed_count": 1 if record else None,
            })
    return rows


def load_model(path: str | Path, device: str | torch.device | None = None) -> GPT:
    """Load a repository GPT checkpoint on CPU by default, with inference only."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = payload.get("config") or {}
    required = ("d", "L", "H", "vocab", "ctx")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Checkpoint config is missing fields: {', '.join(missing)}")
    model = GPT(
        int(config["d"]),
        int(config["L"]),
        int(config["H"]),
        vocab=int(config["vocab"]),
        ctx=int(config["ctx"]),
    )
    model.load_state_dict(payload["state_dict"], strict=True)
    model.to(device).eval()
    model.requires_grad_(False)
    return model


def load_tokenizer(path: str | Path | None = None) -> Tokenizer:
    tokenizer_path = Path(path) if path else DATA_DIR / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Tokenizer not found: {tokenizer_path}")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.token_to_id("<|endoftext|>") != EOS_ID:
        raise ValueError("The repository tokenizer must use token ID 0 for <|endoftext|>.")
    return tokenizer


def tokenizer_roundtrip(tokenizer: Tokenizer, samples: list[str] | None = None) -> bool:
    samples = samples or [
        "Once upon a time, a little girl found",
        "The dragon opened the old wooden door.",
        "A fox and a rabbit went to the forest.",
    ]
    return all(tokenizer.decode(tokenizer.encode(text).ids) == text for text in samples)


def _device_of(model: torch.nn.Module) -> torch.device:
    return next(model.parameters()).device


def _decode_token(tokenizer: Tokenizer, token_id: int) -> str:
    if token_id == EOS_ID:
        return "⟨kết thúc truyện⟩"
    decoded = tokenizer.decode([token_id])
    return decoded if decoded else "⟨token đặc biệt⟩"


def _distribution(model: torch.nn.Module, token_ids: list[int], temperature: float = 1.0):
    if not token_ids:
        raise ValueError("Input must contain at least one tokenizer token.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and greater than zero.")
    device = _device_of(model)
    context = token_ids[-int(model.ctx):]
    input_ids = torch.tensor([context], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(input_ids)[0, -1].float() / temperature
        probabilities = torch.softmax(logits, dim=-1)
    return probabilities


def next_token_topk(
    model: torch.nn.Module,
    tok: Tokenizer,
    text: str,
    k: int = 5,
) -> dict[str, Any]:
    if k < 1:
        raise ValueError("k must be positive.")
    token_ids = tok.encode(text).ids
    probabilities = _distribution(model, token_ids)
    probability_sum = float(probabilities.sum().item())
    entropy = float((-(probabilities * probabilities.clamp_min(1e-30).log()).sum()).item())
    values, indices = torch.topk(probabilities, min(k, probabilities.numel()))
    top = [
        {
            "token_id": int(token_id),
            "token": _decode_token(tok, int(token_id)),
            "probability": float(probability),
        }
        for probability, token_id in zip(values.cpu().tolist(), indices.cpu().tolist())
    ]
    return {
        "top": top,
        "entropy_nats": entropy,
        "full_probability_sum": probability_sum,
        "input_tokens": len(token_ids),
    }


def _sampling_probabilities(
    probabilities: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    if top_k > 0 and top_k < probabilities.numel():
        values, indices = torch.topk(probabilities, top_k)
        filtered = torch.zeros_like(probabilities)
        filtered.scatter_(0, indices, values)
        probabilities = filtered
    return probabilities / probabilities.sum()


def generate_trace(
    model: torch.nn.Module,
    tok: Tokenizer,
    text: str,
    seed: int,
    temperature: float,
    top_k: int,
    max_new: int,
    greedy: bool,
) -> list[dict[str, Any]]:
    if max_new < 0:
        raise ValueError("max_new must not be negative.")
    if top_k < 0:
        raise ValueError("top_k must not be negative.")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and greater than zero.")
    token_ids = tok.encode(text).ids
    if not token_ids:
        raise ValueError("Input must contain at least one tokenizer token.")

    prompt_token_count = len(token_ids)
    device = _device_of(model)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed))
    trace: list[dict[str, Any]] = []
    for step in range(max_new):
        context = token_ids[-int(model.ctx):]
        probabilities = _distribution(model, token_ids, temperature)
        values, indices = torch.topk(probabilities, min(5, probabilities.numel()))
        top = [
            {
                "token_id": int(token_id),
                "token": _decode_token(tok, int(token_id)),
                "probability": float(probability),
            }
            for probability, token_id in zip(values.cpu().tolist(), indices.cpu().tolist())
        ]
        if greedy:
            chosen = int(torch.argmax(probabilities).item())
        else:
            sample_probabilities = _sampling_probabilities(probabilities, top_k)
            chosen = int(torch.multinomial(
                sample_probabilities, 1, generator=generator
            ).item())
        chosen_probability = float(probabilities[chosen].item())
        token_ids.append(chosen)
        trace.append({
            "step": step + 1,
            "context": tok.decode(context),
            "top": top,
            "chosen_id": chosen,
            "chosen": _decode_token(tok, chosen),
            "chosen_probability": chosen_probability,
            "text_after": tok.decode(token_ids),
            "generated_text": tok.decode(token_ids[prompt_token_count:]),
        })
        if chosen == EOS_ID:
            break
    return trace


def text_nll(model: torch.nn.Module, tok: Tokenizer, text: str) -> dict[str, float | int]:
    token_ids = tok.encode(text).ids
    if len(token_ids) < 2:
        raise ValueError("Enter at least two tokenizer tokens to measure next-token loss.")
    token_ids = token_ids[: int(model.ctx) + 1]
    device = _device_of(model)
    inputs = torch.tensor([token_ids[:-1]], dtype=torch.long, device=device)
    targets = torch.tensor([token_ids[1:]], dtype=torch.long, device=device)
    with torch.inference_mode():
        logits = model(inputs).float()
        loss_sum = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            reduction="sum",
        )
    return {
        "loss": float((loss_sum / targets.numel()).item()),
        "tokens": int(targets.numel()),
    }


def wilson_interval(wins: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0 or wins < 0 or wins > total:
        raise ValueError("Wilson interval requires 0 <= wins <= total and total > 0.")
    p = wins / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def _story_slices(token_path: Path):
    data = np.memmap(token_path, dtype=np.uint16, mode="r")
    boundaries = np.flatnonzero(data == EOS_ID)
    start = 0
    for boundary in boundaries:
        end = int(boundary)
        if end > start:
            yield np.asarray(data[start:end], dtype=np.uint16)
        start = end + 1


def _digest(tokens: np.ndarray) -> bytes:
    normalized = np.asarray(tokens, dtype="<u2")
    return hashlib.sha256(normalized.tobytes()).digest()


def _cache_source_signature(
    train_path: Path,
    val_path: Path,
    tokenizer_path: Path,
    n_examples: int,
    prompt_tokens: int,
    target_tokens: int,
) -> dict[str, Any]:
    sources = {}
    for path in (train_path, val_path, tokenizer_path):
        stat = path.stat()
        sources[path.name] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return {
        "sources": sources,
        "n_examples": n_examples,
        "prompt_tokens": prompt_tokens,
        "target_tokens": target_tokens,
        "filter": "exclude exact full-story and first-32-token overlaps with train",
    }


def build_eval_cache(
    train_path: str | Path | None = None,
    val_path: str | Path | None = None,
    tokenizer_path: str | Path | None = None,
    cache_path: str | Path | None = None,
    n_examples: int = 200,
    prompt_tokens: int = 16,
    target_tokens: int = 48,
    force: bool = False,
) -> Path:
    """Create a deterministic holdout cache after exact and prefix-32 deduping."""
    train_path = Path(train_path) if train_path else DATA_DIR / "train.bin"
    val_path = Path(val_path) if val_path else DATA_DIR / "val.bin"
    tokenizer_path = Path(tokenizer_path) if tokenizer_path else DATA_DIR / "tokenizer.json"
    cache_path = Path(cache_path) if cache_path else EVAL_CACHE_PATH
    for path in (train_path, val_path, tokenizer_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required evaluation source is missing: {path}")
    signature = _cache_source_signature(
        train_path, val_path, tokenizer_path,
        n_examples, prompt_tokens, target_tokens,
    )
    if cache_path.is_file() and not force:
        existing = _read_json(cache_path)
        if existing.get("source_signature") == signature:
            return cache_path

    tokenizer = load_tokenizer(tokenizer_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261210)
    reservoir: list[dict[str, Any]] = []
    counts = {
        "train_stories": 0,
        "validation_stories": 0,
        "too_short": 0,
        "full_story_duplicates": 0,
        "prefix32_duplicates": 0,
        "filtered_duplicates": 0,
        "eligible_after_filtering": 0,
    }

    with tempfile.TemporaryDirectory(prefix="dedupe-", dir=cache_path.parent) as temp_dir:
        db_path = Path(temp_dir) / "train_hashes.sqlite"
        connection = sqlite3.connect(db_path)
        try:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=MEMORY")
            connection.execute("CREATE TABLE full_hashes (digest BLOB PRIMARY KEY) WITHOUT ROWID")
            connection.execute("CREATE TABLE prefix_hashes (digest BLOB PRIMARY KEY) WITHOUT ROWID")
            full_batch: list[tuple[bytes]] = []
            prefix_batch: list[tuple[bytes]] = []
            for story in _story_slices(train_path):
                counts["train_stories"] += 1
                full_batch.append((_digest(story),))
                prefix_batch.append((_digest(story[:32]),))
                if len(full_batch) >= 10_000:
                    connection.executemany("INSERT OR IGNORE INTO full_hashes VALUES (?)", full_batch)
                    connection.executemany("INSERT OR IGNORE INTO prefix_hashes VALUES (?)", prefix_batch)
                    connection.commit()
                    full_batch.clear()
                    prefix_batch.clear()
            if full_batch:
                connection.executemany("INSERT OR IGNORE INTO full_hashes VALUES (?)", full_batch)
                connection.executemany("INSERT OR IGNORE INTO prefix_hashes VALUES (?)", prefix_batch)
                connection.commit()

            for source_index, story in enumerate(_story_slices(val_path)):
                counts["validation_stories"] += 1
                if len(story) <= prompt_tokens:
                    counts["too_short"] += 1
                    continue
                full_duplicate = connection.execute(
                    "SELECT 1 FROM full_hashes WHERE digest = ?",
                    (_digest(story),),
                ).fetchone() is not None
                prefix_duplicate = connection.execute(
                    "SELECT 1 FROM prefix_hashes WHERE digest = ?",
                    (_digest(story[:32]),),
                ).fetchone() is not None
                if full_duplicate:
                    counts["full_story_duplicates"] += 1
                if prefix_duplicate:
                    counts["prefix32_duplicates"] += 1
                if full_duplicate or prefix_duplicate:
                    counts["filtered_duplicates"] += 1
                    continue

                prompt = story[:prompt_tokens].astype(int).tolist()
                target = story[prompt_tokens:prompt_tokens + target_tokens].astype(int).tolist()
                if not target:
                    counts["too_short"] += 1
                    continue
                counts["eligible_after_filtering"] += 1
                example = {
                    "source_story_index": source_index,
                    "prompt_ids": prompt,
                    "target_ids": target,
                    "prompt_text": tokenizer.decode(prompt),
                    "target_text": tokenizer.decode(target),
                    "story_tokens": int(len(story)),
                }
                eligible = counts["eligible_after_filtering"]
                if len(reservoir) < n_examples:
                    reservoir.append(example)
                else:
                    replacement = rng.randrange(eligible)
                    if replacement < n_examples:
                        reservoir[replacement] = example
        finally:
            connection.close()

    if len(reservoir) < n_examples:
        raise ValueError(
            f"Only {len(reservoir)} unique validation stories found; "
            f"{n_examples} are required."
        )
    payload = {
        "schema_version": 1,
        "source_signature": signature,
        "selection_seed": 20261210,
        "examples": reservoir,
        "counts": counts,
    }
    cache_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return cache_path


def evaluate_eval_cache(
    model: torch.nn.Module,
    examples: list[dict[str, Any]],
    batch_size: int = 16,
) -> list[float]:
    """Per-story mean NLL on the held-out continuation tokens."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    device = _device_of(model)
    losses: list[float] = []
    for offset in range(0, len(examples), batch_size):
        batch = examples[offset:offset + batch_size]
        sequences = [row["prompt_ids"] + row["target_ids"] for row in batch]
        max_input_len = max(len(sequence) - 1 for sequence in sequences)
        inputs = torch.full(
            (len(batch), max_input_len), EOS_ID, dtype=torch.long, device=device
        )
        targets = torch.full_like(inputs, EOS_ID)
        mask = torch.zeros_like(inputs, dtype=torch.bool)
        target_lengths = []
        for index, (row, sequence) in enumerate(zip(batch, sequences)):
            prompt_length = len(row["prompt_ids"])
            input_sequence = sequence[:-1]
            target_sequence = sequence[1:]
            length = len(input_sequence)
            inputs[index, :length] = torch.tensor(input_sequence, device=device)
            targets[index, :length] = torch.tensor(target_sequence, device=device)
            target_start = max(0, prompt_length - 1)
            mask[index, target_start:length] = True
            target_lengths.append(length - target_start)
        with torch.inference_mode():
            logits = model(inputs).float()
            token_losses = F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]),
                targets.reshape(-1),
                reduction="none",
            ).reshape_as(targets)
        sums = (token_losses * mask).sum(dim=1)
        values = (sums / torch.tensor(target_lengths, device=device)).cpu().tolist()
        losses.extend(float(value) for value in values)
    return losses


@lru_cache(maxsize=128)
def _cached_checkpoint_sha256(
    path: str,
    size: int,
    modified_ns: int,
) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as checkpoint:
        for chunk in iter(lambda: checkpoint.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_sha256(checkpoint_path: str | Path) -> str:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    stat = path.stat()
    return _cached_checkpoint_sha256(
        str(path.resolve()),
        stat.st_size,
        stat.st_mtime_ns,
    )


def _model_eval_cache_key(
    record: dict[str, Any],
    cache_payload: dict[str, Any],
) -> str:
    signature = json.dumps(
        cache_payload.get("source_signature", {}),
        sort_keys=True,
        separators=(",", ":"),
    )
    source_hash = hashlib.sha256(signature.encode()).hexdigest()[:16]
    checkpoint_hash = checkpoint_sha256(record["checkpoint"])
    return f"{record['run_id']}:{source_hash}:{checkpoint_hash}"


def cached_eval_metrics(
    records: list[dict[str, Any]],
    cache_payload: dict[str, Any],
    device: str | torch.device | None = None,
) -> dict[str, list[float]]:
    """Evaluate uncached checkpoint/prompt pairs and persist D2 values."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    saved = _read_json(METRICS_CACHE_PATH) if METRICS_CACHE_PATH.is_file() else {}
    metrics = saved.get("models", {})
    changed = False
    for record in records:
        key = _model_eval_cache_key(record, cache_payload)
        if key in metrics:
            continue
        model = load_model(record["checkpoint"], device=device)
        metrics[key] = evaluate_eval_cache(model, cache_payload["examples"])
        changed = True
        del model
        if torch.cuda.is_available() and torch.device(device or "cpu").type == "cuda":
            torch.cuda.empty_cache()
    if changed:
        saved = {
            "schema_version": 1,
            "source_signature": cache_payload.get("source_signature"),
            "models": metrics,
        }
        METRICS_CACHE_PATH.write_text(
            json.dumps(saved, ensure_ascii=False), encoding="utf-8"
        )
    return {
        record["run_id"]: metrics[_model_eval_cache_key(record, cache_payload)]
        for record in records
    }


def summarize_eval_comparison(
    reference_losses: list[float],
    comparison_losses: list[float],
) -> dict[str, Any]:
    if len(reference_losses) != len(comparison_losses) or not reference_losses:
        raise ValueError("Loss vectors must have equal, non-zero length.")
    wins = sum(ref < other for ref, other in zip(reference_losses, comparison_losses))
    lower, upper = wilson_interval(wins, len(reference_losses))
    return {
        "wins": wins,
        "total": len(reference_losses),
        "win_rate": wins / len(reference_losses),
        "wilson_95": [lower, upper],
        "reference_mean_loss": mean(reference_losses),
        "comparison_mean_loss": mean(comparison_losses),
        "mean_paired_delta": mean(
            other - ref for ref, other in zip(reference_losses, comparison_losses)
        ),
        "per_example_delta": [
            other - ref for ref, other in zip(reference_losses, comparison_losses)
        ],
    }


def run_loss_stats(budget: float, model_name: str) -> dict[str, Any]:
    records = role_seed_records(budget, model_name)
    losses = [record["eval_loss"] for record in records]
    return {
        "count": len(losses),
        "mean": mean(losses) if losses else None,
        "std": stdev(losses) if len(losses) >= 2 else None,
        "seeds": sorted(record["seed"] for record in records),
    }


def seed_comparison_assessment(
    reference_stats: dict[str, Any],
    comparison_stats: dict[str, Any],
    d2_comparison: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compare a measured loss gap with available between-seed variability."""
    reference_mean = reference_stats.get("mean")
    comparison_mean = comparison_stats.get("mean")
    if reference_mean is None or comparison_mean is None:
        return {"gap": None, "spread": None, "single_seed_note": None, "uncertain": False}
    gap = abs(float(comparison_mean) - float(reference_mean))
    reference_std = reference_stats.get("std") if reference_stats.get("count", 0) > 1 else None
    comparison_std = comparison_stats.get("std") if comparison_stats.get("count", 0) > 1 else None
    available_spreads = [
        float(value) for value in (reference_std, comparison_std)
        if value is not None and math.isfinite(float(value)) and float(value) >= 0
    ]
    spread = (
        max(available_spreads)
        if len(available_spreads) == 1
        else math.sqrt((reference_std ** 2 + comparison_std ** 2) / 2)
        if reference_std is not None and comparison_std is not None
        else None
    )
    single_seed_note = None
    if spread is not None and (
        reference_stats.get("count", 0) == 1
        or comparison_stats.get("count", 0) == 1
    ):
        single_model = (
            reference_stats if reference_stats.get("count", 0) == 1
            else comparison_stats
        )
        ratio = gap / spread if spread > 0 else math.inf
        relation = "lớn hơn" if ratio >= 1 else "nhỏ hơn"
        ratio_text = f"{ratio:.2f}" if math.isfinite(ratio) else "vô hạn"
        single_seed_note = (
            f"Mô hình {single_model.get('model', 'này')} mới có 1 seed nên chưa "
            "có sai số riêng; so với độ lệch chuẩn giữa các seed của mô hình còn "
            f"lại ({spread:.6g}), khoảng cách này {relation} {ratio_text} lần."
        )
    d2_interval = (d2_comparison or {}).get("wilson_95")
    d2_is_conclusive = (
        isinstance(d2_interval, (list, tuple))
        and len(d2_interval) == 2
        and (float(d2_interval[0]) > 0.5 or float(d2_interval[1]) < 0.5)
    )
    uncertain = spread is not None and gap < spread and not d2_is_conclusive
    warning = (
        f"Chênh lệch loss ({gap:.6g}) nhỏ hơn độ lệch chuẩn giữa các seed "
        f"({spread:.6g}); chưa thể kết luận chắc từ số seed hiện có."
        if uncertain else None
    )
    return {
        "gap": gap,
        "spread": spread,
        "single_seed_note": single_seed_note,
        "uncertain": uncertain,
        "warning": warning,
    }


def load_cached_eval_metrics(
    records: list[dict[str, Any]],
    cache_payload: dict[str, Any],
) -> dict[str, list[float]]:
    """Load already computed D2 vectors without starting a new evaluation."""
    if not METRICS_CACHE_PATH.is_file():
        return {}
    saved = _read_json(METRICS_CACHE_PATH)
    metrics = saved.get("models", {})
    cached: dict[str, list[float]] = {}
    for record in records:
        key = _model_eval_cache_key(record, cache_payload)
        if key in metrics:
            cached[record["run_id"]] = metrics[key]
    return cached


def _load_tokenizer_frequencies(train_path: Path) -> np.ndarray:
    if not train_path.is_file():
        raise FileNotFoundError(f"Training tokens not found: {train_path}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "token_frequencies.npz"
    stat = train_path.stat()
    signature = np.asarray([stat.st_size, stat.st_mtime_ns], dtype=np.int64)
    if cache_path.is_file():
        with np.load(cache_path) as cached:
            if np.array_equal(cached["signature"], signature):
                return cached["counts"]
    data = np.memmap(train_path, dtype=np.uint16, mode="r")
    counts = np.bincount(data, minlength=4096).astype(np.int64)
    np.savez_compressed(cache_path, signature=signature, counts=counts)
    return counts


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-cache", action="store_true")
    args = parser.parse_args()
    if args.build_cache:
        path = build_eval_cache(force=True)
        payload = _read_json(path)
        print(f"Saved {len(payload['examples'])} filtered eval stories to {path}")
        print(json.dumps(payload["counts"], indent=2))


if __name__ == "__main__":
    main()
