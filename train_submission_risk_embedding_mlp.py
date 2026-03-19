#!/usr/bin/env python3
"""
Train submission-time binary risk classifiers with modern embedding models plus
an MLP head.

Default usage targets Qwen3 Embedding and keeps the evaluation protocol aligned
with the existing binary benchmark.
"""

from __future__ import annotations

import argparse
import math
import json
import pickle
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

from train_submission_risk_model import NUMERIC_COLUMNS, build_numeric_matrix, compute_metrics


DEFAULT_INPUT = "risk_submission_dataset/submission_risk_binary.jsonl"
DEFAULT_OUTPUT_DIR = "risk_submission_embedding_mlp"
RANDOM_STATE = 42

DEFAULT_TEXT_FIELDS = [
    "name_text",
    "summary_text",
    "tags_text",
    "changelog_text",
    "file_paths_text",
    "primary_doc_text",
]

QWEN_TASK_INSTRUCTION = (
    "Represent the submitted skill for binary risk classification using only the information available at submission time."
)


@dataclass(frozen=True)
class EncoderSpec:
    model_name: str
    pooling: str
    use_instruction: bool = False
    normalize: bool = True


@dataclass(frozen=True)
class RuntimeDeviceInfo:
    device: str
    multi_gpu_enabled: bool
    gpu_count: int
    device_ids: tuple[int, ...]
    torch_dtype: str


MODEL_PRESETS: dict[str, EncoderSpec] = {
    "qwen3-0.6b": EncoderSpec("Qwen/Qwen3-Embedding-0.6B", pooling="last_token", use_instruction=True, normalize=True),
    "qwen3-4b": EncoderSpec("Qwen/Qwen3-Embedding-4B", pooling="last_token", use_instruction=True, normalize=True),
    "qwen3-8b": EncoderSpec("Qwen/Qwen3-Embedding-8B", pooling="last_token", use_instruction=True, normalize=True),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train binary submission-time risk models with embedding encoders + MLP.")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--text-fields",
        default=",".join(DEFAULT_TEXT_FIELDS),
        help="Comma-separated text fields to combine. Use 'submission_text' to consume the prebuilt aggregate field.",
    )
    parser.add_argument(
        "--embedding-models",
        default="qwen3-0.6b",
        help="Comma-separated preset names or full Hugging Face model ids. Presets: qwen3-0.6b,qwen3-4b,qwen3-8b",
    )
    parser.add_argument("--include-structure", action="store_true", help="Concatenate existing numeric submission features.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--device", default="auto", help="auto/cpu/cuda/mps")
    parser.add_argument("--multi-gpu", action="store_true", help="Use torch DataParallel for embedding inference when CUDA has multiple GPUs.")
    parser.add_argument("--device-ids", default="", help="Comma-separated CUDA device ids for DataParallel, e.g. 0,1,2. Empty means all visible GPUs.")
    parser.add_argument(
        "--torch-dtype",
        default="auto",
        choices=["auto", "float16", "bfloat16", "float32"],
        help="Precision used when loading the embedding model. 'auto' prefers float16 on CUDA, float32 otherwise.",
    )
    parser.add_argument(
        "--instruction",
        default=QWEN_TASK_INSTRUCTION,
        help="Task instruction prepended for instruction-aware embedding models.",
    )
    parser.add_argument("--hidden-layers", default="512,128", help="Comma-separated hidden layer sizes for MLPClassifier.")
    parser.add_argument("--alpha", type=float, default=1e-4)
    parser.add_argument("--learning-rate-init", type=float, default=1e-3)
    parser.add_argument("--max-iter", type=int, default=120)
    parser.add_argument("--early-stopping", action="store_true", default=True)
    parser.add_argument("--no-early-stopping", dest="early_stopping", action="store_false")
    parser.add_argument("--dropout-note", action="store_true", help="No-op flag kept only for CLI clarity; sklearn MLP has no dropout.")
    parser.add_argument("--quiet", action="store_true", help="Disable progress logs.")
    parser.add_argument("--progress-every", type=int, default=20, help="Print one embedding progress line every N batches.")
    parser.add_argument("--no-check", action="store_true", help="Skip token length precheck before embedding extraction.")
    return parser.parse_args()


def iter_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_csv_arg(text: str) -> list[str]:
    return [item.strip() for item in text.split(",") if item.strip()]


def parse_hidden_layers(text: str) -> tuple[int, ...]:
    values = tuple(int(item.strip()) for item in text.split(",") if item.strip())
    if not values:
        raise ValueError("hidden-layers must contain at least one integer")
    return values


def sanitize_name(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_") or "model"


def log(message: str, quiet: bool) -> None:
    if not quiet:
        print(message, flush=True)


def summarize_lengths(lengths: list[int], max_length: int) -> dict[str, Any]:
    if not lengths:
        return {
            "count": 0,
            "max_length_limit": int(max_length),
            "mean_tokens": 0.0,
            "median_tokens": 0.0,
            "p90_tokens": 0.0,
            "p95_tokens": 0.0,
            "max_tokens": 0,
            "over_limit_count": 0,
            "over_limit_rate": 0.0,
        }

    arr = np.asarray(lengths, dtype=np.int32)
    over_limit_count = int((arr > max_length).sum())
    return {
        "count": int(arr.size),
        "max_length_limit": int(max_length),
        "mean_tokens": round(float(arr.mean()), 3),
        "median_tokens": round(float(np.median(arr)), 3),
        "p90_tokens": round(float(np.percentile(arr, 90)), 3),
        "p95_tokens": round(float(np.percentile(arr, 95)), 3),
        "max_tokens": int(arr.max()),
        "over_limit_count": over_limit_count,
        "over_limit_rate": round(float(over_limit_count / arr.size), 6),
    }


def preview_token_length_stats(
    texts: list[str],
    spec: EncoderSpec,
    batch_size: int,
    max_length: int,
    instruction: str,
    quiet: bool,
    progress_every: int,
    split_name: str,
) -> dict[str, Any]:
    _, _, _, AutoTokenizer, _ = require_transformers()
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_name,
        padding_side="left" if spec.pooling == "last_token" else "right",
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token

    processed_texts = apply_instruction(texts, instruction) if spec.use_instruction else texts
    total_batches = max(1, math.ceil(len(processed_texts) / batch_size))
    token_lengths: list[int] = []
    log(f"[{spec.model_name}] previewing token lengths for {split_name} ({len(processed_texts)} samples)", quiet)
    for start in range(0, len(processed_texts), batch_size):
        batch_idx = start // batch_size + 1
        batch_texts = processed_texts[start : start + batch_size]
        length_probe = tokenizer(
            batch_texts,
            padding=False,
            truncation=False,
            max_length=None,
            return_attention_mask=False,
            return_token_type_ids=False,
        )
        token_lengths.extend(len(item) for item in length_probe["input_ids"])
        if batch_idx == 1 or batch_idx == total_batches or batch_idx % max(1, progress_every) == 0:
            log(f"[{spec.model_name}] {split_name} preview {batch_idx}/{total_batches} batches", quiet)

    stats = summarize_lengths(token_lengths, max_length=max_length)
    log(
        f"[{spec.model_name}] {split_name} precheck: "
        f"mean={stats['mean_tokens']:.1f} median={stats['median_tokens']:.1f} "
        f"p95={stats['p95_tokens']:.1f} max={stats['max_tokens']} "
        f"will_truncate={stats['over_limit_count']}/{stats['count']} "
        f"({stats['over_limit_rate']:.2%}) at max_length={max_length}",
        quiet,
    )
    return stats


def resolve_encoder_specs(items: Iterable[str]) -> list[EncoderSpec]:
    specs: list[EncoderSpec] = []
    for item in items:
        if item in MODEL_PRESETS:
            specs.append(MODEL_PRESETS[item])
        else:
            specs.append(EncoderSpec(model_name=item, pooling="last_token", use_instruction="qwen3" in item.lower(), normalize=True))
    return specs


def ensure_columns(frame: pd.DataFrame, fields: list[str]) -> None:
    for field in fields:
        if field not in frame.columns:
            frame[field] = ""
        frame[field] = frame[field].fillna("").astype(str)


def build_combined_text(frame: pd.DataFrame, fields: list[str]) -> pd.Series:
    if fields == ["submission_text"]:
        return frame["submission_text"].fillna("").astype(str)

    def compose(row: pd.Series) -> str:
        parts: list[str] = []
        for field in fields:
            value = str(row[field]).strip()
            if value:
                parts.append(f"[{field}] {value}")
        return "\n".join(parts)

    return frame[fields].apply(compose, axis=1)


def require_transformers() -> tuple[Any, Any, Any, Any, Any]:
    try:
        import torch
        import torch.nn.functional as F
        from transformers import AutoModel, AutoTokenizer
        from torch import Tensor
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing dependency for embedding models. Install at least: "
            "`pip install 'transformers>=4.51.0' torch accelerate`"
        ) from exc
    return torch, F, AutoModel, AutoTokenizer, Tensor


def choose_device(requested: str, torch_module: Any) -> str:
    if requested != "auto":
        return requested
    if torch_module.cuda.is_available():
        return "cuda"
    if hasattr(torch_module.backends, "mps") and torch_module.backends.mps.is_available():
        return "mps"
    return "cpu"


def apply_instruction(texts: list[str], instruction: str) -> list[str]:
    if not instruction.strip():
        return texts
    return [f"Instruct: {instruction}\nQuery: {text}" if text.strip() else text for text in texts]


def parse_device_ids(text: str) -> tuple[int, ...]:
    values = [item.strip() for item in text.split(",") if item.strip()]
    return tuple(int(item) for item in values)


def resolve_runtime_device(
    requested_device: str,
    multi_gpu: bool,
    requested_device_ids: tuple[int, ...],
    requested_dtype: str,
    torch_module: Any,
) -> RuntimeDeviceInfo:
    actual_device = choose_device(requested_device, torch_module)
    if requested_dtype == "auto":
        resolved_dtype = "float16" if actual_device == "cuda" else "float32"
    else:
        resolved_dtype = requested_dtype
    if actual_device != "cuda":
        return RuntimeDeviceInfo(
            device=actual_device,
            multi_gpu_enabled=False,
            gpu_count=0,
            device_ids=(),
            torch_dtype=resolved_dtype,
        )

    visible_gpu_count = int(torch_module.cuda.device_count())
    if visible_gpu_count <= 0:
        return RuntimeDeviceInfo(
            device="cpu",
            multi_gpu_enabled=False,
            gpu_count=0,
            device_ids=(),
            torch_dtype="float32",
        )

    if requested_device_ids:
        device_ids = tuple(device_id for device_id in requested_device_ids if 0 <= device_id < visible_gpu_count)
    else:
        device_ids = tuple(range(visible_gpu_count))

    enable_multi_gpu = multi_gpu and len(device_ids) > 1
    return RuntimeDeviceInfo(
        device="cuda",
        multi_gpu_enabled=enable_multi_gpu,
        gpu_count=visible_gpu_count,
        device_ids=device_ids,
        torch_dtype=resolved_dtype,
    )


def resolve_torch_dtype(runtime_device: RuntimeDeviceInfo, torch_module: Any) -> Any:
    mapping = {
        "float16": torch_module.float16,
        "bfloat16": getattr(torch_module, "bfloat16", torch_module.float32),
        "float32": torch_module.float32,
    }
    return mapping[runtime_device.torch_dtype]


def last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    left_padding = bool((attention_mask[:, -1].sum() == attention_mask.shape[0]).item())
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    row_indices = attention_mask.new_tensor(range(batch_size), dtype=sequence_lengths.dtype)
    return last_hidden_states[row_indices, sequence_lengths]


def mean_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()
    summed = (last_hidden_states * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)
    return summed / counts


def encode_texts(
    texts: list[str],
    spec: EncoderSpec,
    batch_size: int,
    max_length: int,
    runtime_device: RuntimeDeviceInfo,
    instruction: str,
    quiet: bool,
    progress_every: int,
    split_name: str,
    precomputed_length_stats: Optional[dict[str, Any]] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    torch, F, AutoModel, AutoTokenizer, _ = require_transformers()
    total_batches = max(1, math.ceil(len(texts) / batch_size))
    torch_dtype = resolve_torch_dtype(runtime_device, torch)

    runtime_note = runtime_device.device
    if runtime_device.multi_gpu_enabled:
        runtime_note = f"cuda DataParallel device_ids={list(runtime_device.device_ids)}"
    elif runtime_device.device == "cuda":
        target_gpu = runtime_device.device_ids[0] if runtime_device.device_ids else 0
        runtime_note = f"cuda:{target_gpu}"
    log(
        f"[{spec.model_name}] loading encoder on {runtime_note} dtype={runtime_device.torch_dtype} "
        f"for {split_name} ({len(texts)} samples)",
        quiet,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_name,
        padding_side="left" if spec.pooling == "last_token" else "right",
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModel.from_pretrained(spec.model_name, torch_dtype=torch_dtype)
    target_device = runtime_device.device
    if runtime_device.device == "cuda" and runtime_device.device_ids:
        target_device = f"cuda:{runtime_device.device_ids[0]}"
    model.to(target_device)
    if runtime_device.multi_gpu_enabled:
        model = torch.nn.DataParallel(model, device_ids=list(runtime_device.device_ids))
    model.eval()

    processed_texts = apply_instruction(texts, instruction) if spec.use_instruction else texts

    batches: list[np.ndarray] = []
    token_lengths: list[int] = []
    with torch.no_grad():
        for start in range(0, len(processed_texts), batch_size):
            batch_idx = start // batch_size + 1
            batch_texts = processed_texts[start : start + batch_size]
            if precomputed_length_stats is None:
                length_probe = tokenizer(
                    batch_texts,
                    padding=False,
                    truncation=False,
                    max_length=None,
                    return_attention_mask=False,
                    return_token_type_ids=False,
                )
                token_lengths.extend(len(item) for item in length_probe["input_ids"])
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(target_device) for key, value in encoded.items()}
            outputs = model(**encoded)
            if spec.pooling == "last_token":
                pooled = last_token_pool(outputs.last_hidden_state, encoded["attention_mask"])
            else:
                pooled = mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
            if spec.normalize:
                pooled = F.normalize(pooled, p=2, dim=1)
            pooled = pooled.detach().to(dtype=torch.float32).cpu().numpy()
            batches.append(pooled.astype(np.float32, copy=False))
            if batch_idx == 1 or batch_idx == total_batches or batch_idx % max(1, progress_every) == 0:
                log(f"[{spec.model_name}] {split_name} encoding {batch_idx}/{total_batches} batches", quiet)
    length_stats = precomputed_length_stats if precomputed_length_stats is not None else summarize_lengths(token_lengths, max_length=max_length)
    return (np.vstack(batches) if batches else np.zeros((0, 0), dtype=np.float32), length_stats)


def build_feature_matrix(
    frame: pd.DataFrame,
    embeddings: np.ndarray,
    include_structure: bool,
    numeric_scaler: Optional[Any] = None,
) -> tuple[np.ndarray, Optional[Any]]:
    if not include_structure:
        return embeddings, numeric_scaler

    numeric_sparse, numeric_scaler = build_numeric_matrix(frame, scaler=numeric_scaler)
    numeric_dense = numeric_sparse.toarray().astype(np.float32)
    return np.hstack([embeddings, numeric_dense]), numeric_scaler


def fit_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    hidden_layers: tuple[int, ...],
    alpha: float,
    learning_rate_init: float,
    max_iter: int,
    early_stopping: bool,
    verbose: bool,
) -> MLPClassifier:
    model = MLPClassifier(
        hidden_layer_sizes=hidden_layers,
        alpha=alpha,
        learning_rate_init=learning_rate_init,
        max_iter=max_iter,
        early_stopping=early_stopping,
        verbose=verbose,
        random_state=RANDOM_STATE,
    )
    sample_weight = compute_sample_weight(class_weight="balanced", y=y_train)
    try:
        model.fit(X_train, y_train, sample_weight=sample_weight)
    except TypeError:
        model.fit(X_train, y_train)
    return model


def score_model(model: MLPClassifier, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any]:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    metrics = compute_metrics(y_test, y_pred, y_prob)
    metrics["roc_auc"] = float(roc_auc_score(y_test, y_prob)) if len(np.unique(y_test)) > 1 else None
    return metrics


def main() -> int:
    ns = parse_args()
    input_path = Path(ns.input)
    output_dir = Path(ns.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = output_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.DataFrame(iter_jsonl(input_path))
    if frame.empty:
        raise SystemExit("input dataset is empty")

    text_fields = parse_csv_arg(ns.text_fields)
    if not text_fields:
        raise SystemExit("No text fields selected.")
    ensure_columns(frame, text_fields + ["submission_text"])

    combined_text = build_combined_text(frame, text_fields)
    frame = frame.copy()
    frame["__combined_text__"] = combined_text.fillna("").astype(str)

    train_df, test_df = train_test_split(
        frame,
        test_size=ns.test_size,
        random_state=RANDOM_STATE,
        stratify=frame["label"].astype(int),
    )
    y_train = train_df["label"].astype(int).to_numpy()
    y_test = test_df["label"].astype(int).to_numpy()

    encoder_specs = resolve_encoder_specs(parse_csv_arg(ns.embedding_models))
    hidden_layers = parse_hidden_layers(ns.hidden_layers)
    quiet = ns.quiet
    torch, _, _, _, _ = require_transformers()
    runtime_device = resolve_runtime_device(
        requested_device=ns.device,
        multi_gpu=ns.multi_gpu,
        requested_device_ids=parse_device_ids(ns.device_ids),
        requested_dtype=ns.torch_dtype,
        torch_module=torch,
    )

    log(
        f"Loaded dataset: total={len(frame)} train={len(train_df)} test={len(test_df)} "
        f"positive_rate={frame['label'].mean():.4f}",
        quiet,
    )
    log(
        f"Text fields={text_fields} include_structure={ns.include_structure} "
        f"encoders={[spec.model_name for spec in encoder_specs]}",
        quiet,
    )
    log(
        f"Runtime device={runtime_device.device} multi_gpu={runtime_device.multi_gpu_enabled} "
        f"visible_gpus={runtime_device.gpu_count} device_ids={list(runtime_device.device_ids)} "
        f"torch_dtype={runtime_device.torch_dtype}",
        quiet,
    )
    if ns.multi_gpu and runtime_device.device == "cuda" and not runtime_device.multi_gpu_enabled:
        log("Requested multi-GPU, but fewer than 2 usable CUDA devices were available. Falling back to single-GPU.", quiet)

    result_rows: list[dict[str, Any]] = []
    best_record: Optional[dict[str, Any]] = None
    length_stats_by_model: dict[str, dict[str, Any]] = {}

    for spec in encoder_specs:
        started = time.time()
        log(f"=== Encoder: {spec.model_name} ===", quiet)
        train_length_stats: Optional[dict[str, Any]] = None
        test_length_stats: Optional[dict[str, Any]] = None
        if ns.no_check:
            log(f"[{spec.model_name}] skipping token length precheck because --no-check is enabled.", quiet)
        else:
            train_length_stats = preview_token_length_stats(
                train_df["__combined_text__"].tolist(),
                spec=spec,
                batch_size=ns.batch_size,
                max_length=ns.max_length,
                instruction=ns.instruction,
                quiet=quiet,
                progress_every=ns.progress_every,
                split_name="train",
            )
            test_length_stats = preview_token_length_stats(
                test_df["__combined_text__"].tolist(),
                spec=spec,
                batch_size=ns.batch_size,
                max_length=ns.max_length,
                instruction=ns.instruction,
                quiet=quiet,
                progress_every=ns.progress_every,
                split_name="test",
            )
            length_stats_by_model[spec.model_name] = {
                "train": train_length_stats,
                "test": test_length_stats,
            }
            log(
                f"[{spec.model_name}] precheck complete. Starting embedding extraction.",
                quiet,
            )
        train_embeddings, train_length_stats = encode_texts(
            train_df["__combined_text__"].tolist(),
            spec=spec,
            batch_size=ns.batch_size,
            max_length=ns.max_length,
            runtime_device=runtime_device,
            instruction=ns.instruction,
            quiet=quiet,
            progress_every=ns.progress_every,
            split_name="train",
            precomputed_length_stats=train_length_stats,
        )
        test_embeddings, test_length_stats = encode_texts(
            test_df["__combined_text__"].tolist(),
            spec=spec,
            batch_size=ns.batch_size,
            max_length=ns.max_length,
            runtime_device=runtime_device,
            instruction=ns.instruction,
            quiet=quiet,
            progress_every=ns.progress_every,
            split_name="test",
            precomputed_length_stats=test_length_stats,
        )
        length_stats_by_model[spec.model_name] = {
            "train": train_length_stats,
            "test": test_length_stats,
        }

        X_train, numeric_scaler = build_feature_matrix(train_df, train_embeddings, include_structure=ns.include_structure)
        X_test, _ = build_feature_matrix(test_df, test_embeddings, include_structure=ns.include_structure, numeric_scaler=numeric_scaler)

        log(
            f"[{spec.model_name}] features ready: embedding_dim={train_embeddings.shape[1]} total_dim={X_train.shape[1]}",
            quiet,
        )
        feature_scaler = StandardScaler()
        X_train_scaled = feature_scaler.fit_transform(X_train)
        X_test_scaled = feature_scaler.transform(X_test)

        log(
            f"[{spec.model_name}] training MLP hidden_layers={hidden_layers} max_iter={ns.max_iter} early_stopping={ns.early_stopping}",
            quiet,
        )
        model = fit_mlp(
            X_train_scaled,
            y_train,
            hidden_layers=hidden_layers,
            alpha=ns.alpha,
            learning_rate_init=ns.learning_rate_init,
            max_iter=ns.max_iter,
            early_stopping=ns.early_stopping,
            verbose=not quiet,
        )
        metrics = score_model(model, X_test_scaled, y_test)
        elapsed = time.time() - started
        log(
            f"[{spec.model_name}] done in {elapsed:.1f}s "
            f"acc={metrics['accuracy']:.4f} pre={metrics['precision']:.4f} "
            f"recall={metrics['recall']:.4f} f1={metrics['f1']:.4f} roc_auc={metrics['roc_auc']:.4f}",
            quiet,
        )

        safe_name = sanitize_name(spec.model_name)
        predictions = test_df[["slug", "risk_label", "remaining_reason_codes", "label"]].copy()
        predictions["prediction"] = model.predict(X_test_scaled)
        predictions["prob_positive"] = model.predict_proba(X_test_scaled)[:, 1]
        predictions.to_csv(output_dir / f"predictions_{safe_name}.csv", index=False)

        artifact = {
            "model": model,
            "feature_scaler": feature_scaler,
            "numeric_scaler": numeric_scaler,
            "numeric_columns": NUMERIC_COLUMNS if ns.include_structure else [],
            "encoder": {
                "model_name": spec.model_name,
                "pooling": spec.pooling,
                "use_instruction": spec.use_instruction,
                "normalize": spec.normalize,
                "instruction": ns.instruction,
                "text_fields": text_fields,
                "max_length": ns.max_length,
            },
        }
        with (artifacts_dir / f"{safe_name}.pkl").open("wb") as handle:
            pickle.dump(artifact, handle)

        row = {
            "embedding_model": spec.model_name,
            "pooling": spec.pooling,
            "use_instruction": spec.use_instruction,
            "include_structure": ns.include_structure,
            "text_fields": " | ".join(text_fields),
            "embedding_dim": int(train_embeddings.shape[1]),
            "feature_dim": int(X_train.shape[1]),
            "runtime_device": runtime_device.device,
            "multi_gpu": runtime_device.multi_gpu_enabled,
            "device_ids": ",".join(str(item) for item in runtime_device.device_ids),
            "torch_dtype": runtime_device.torch_dtype,
            "train_seconds": round(elapsed, 3),
            "train_mean_tokens": train_length_stats["mean_tokens"],
            "train_p95_tokens": train_length_stats["p95_tokens"],
            "train_max_tokens": train_length_stats["max_tokens"],
            "train_truncated_count": train_length_stats["over_limit_count"],
            "train_truncated_rate": train_length_stats["over_limit_rate"],
            "test_mean_tokens": test_length_stats["mean_tokens"],
            "test_p95_tokens": test_length_stats["p95_tokens"],
            "test_max_tokens": test_length_stats["max_tokens"],
            "test_truncated_count": test_length_stats["over_limit_count"],
            "test_truncated_rate": test_length_stats["over_limit_rate"],
            **metrics,
        }
        result_rows.append(row)

        if best_record is None or row["f1"] > best_record["f1"] or (
            row["f1"] == best_record["f1"] and (row.get("roc_auc") or 0.0) > (best_record.get("roc_auc") or 0.0)
        ):
            best_record = row

    results = pd.DataFrame(result_rows).sort_values(["f1", "roc_auc", "precision"], ascending=False)
    results.to_csv(output_dir / "embedding_mlp_results.csv", index=False)

    summary = {
        "input_path": str(input_path),
        "dataset_size": int(len(frame)),
        "train_size": int(len(train_df)),
        "test_size": int(len(test_df)),
        "positive_rate": float(frame["label"].mean()),
        "negative_rate": float(1.0 - frame["label"].mean()),
        "text_fields": text_fields,
        "include_structure": ns.include_structure,
        "embedding_models": [spec.model_name for spec in encoder_specs],
        "runtime_device": runtime_device.device,
        "multi_gpu": runtime_device.multi_gpu_enabled,
        "visible_gpu_count": runtime_device.gpu_count,
        "device_ids": list(runtime_device.device_ids),
        "torch_dtype": runtime_device.torch_dtype,
        "mlp_hidden_layers": list(hidden_layers),
        "length_stats": length_stats_by_model,
        "best_result": best_record,
    }
    (output_dir / "evaluation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
