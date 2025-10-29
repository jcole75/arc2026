"""Prompt-aware graph neural decoder utilities."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
import random
import time
from typing import Any, Iterable, Sequence

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - optional dependency
    tqdm = None

try:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
except Exception:  # pragma: no cover - transformers optional in tests
    AutoModelForSeq2SeqLM = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]

VOCAB = "0123456789 ."
CHAR_TO_INDEX = {ch: idx for idx, ch in enumerate(VOCAB)}
PAD_TOKEN_INDEX = len(VOCAB)
FALLBACK_PROMPT_DIM = 64


def sanitize_text(text: str) -> str:
    """Remove unsupported characters and collapse whitespace."""
    if not text:
        return ""
    filtered = [ch for ch in text if ch in CHAR_TO_INDEX]
    if not filtered:
        return ""
    collapsed: list[str] = []
    prev_space = False
    for ch in filtered:
        if ch == " ":
            if not prev_space:
                collapsed.append(ch)
            prev_space = True
        else:
            collapsed.append(ch)
            prev_space = False
    return "".join(collapsed)


def encode_text(text: str) -> list[int]:
    return encode_sanitized_text(sanitize_text(text))


def encode_sanitized_text(sanitized: str) -> list[int]:
    return [CHAR_TO_INDEX[ch] for ch in sanitized]


def _mutate_digits_sequence(text: str, rng: random.Random) -> str:
    chars = list(text)
    vocab_digits = [ch for ch in "0123456789" if ch in text] or list("0123456789")
    positions = [idx for idx, ch in enumerate(chars) if ch.isdigit()]
    if not positions:
        return text[::-1] or text
    pos = rng.choice(positions)
    replacement = rng.choice(vocab_digits)
    while replacement == chars[pos]:
        replacement = rng.choice(vocab_digits)
    chars[pos] = replacement
    return "".join(chars)


def _swap_row_lengths(text: str, rng: random.Random) -> str:
    rows = text.split(" ")
    if len(rows) <= 2:
        return text[::-1] or text
    idx_a = rng.randrange(1, len(rows))
    idx_b = rng.randrange(1, len(rows))
    if idx_a == idx_b:
        idx_b = (idx_a + 1) % len(rows)
    rows[idx_a], rows[idx_b] = rows[idx_b], rows[idx_a]
    return " ".join(rows)


def _drop_palette_entry(text: str, rng: random.Random) -> str:
    parts = text.split(" ")
    if len(parts) < 4:
        return text[::-1] or text
    palette = list(parts[3])
    if len(palette) <= 1:
        return _mutate_digits_sequence(text, rng)
    drop_idx = rng.randrange(len(palette))
    palette.pop(drop_idx)
    parts[3] = "".join(palette)
    return " ".join(parts[:-1])


NEGATIVE_MUTATIONS = (_mutate_digits_sequence, _swap_row_lengths, _drop_palette_entry)


def generate_negative_from_sanitized(sanitized: str, rng: random.Random) -> str:
    if not sanitized:
        return sanitized
    for _ in range(5):
        candidate = rng.choice(NEGATIVE_MUTATIONS)(sanitized, rng)
        if candidate and candidate != sanitized:
            return candidate
    reversed_text = sanitized[::-1]
    return reversed_text if reversed_text != sanitized else sanitized


def generate_negative_example(text: str, rng: random.Random) -> str:
    sanitized = sanitize_text(text)
    return generate_negative_from_sanitized(sanitized, rng)


def _hash_to_unit(value: str) -> float:
    digest = hashlib.sha1(value.encode("utf-8")).digest()
    int_val = int.from_bytes(digest[:8], "big")
    return (int_val % 1_000_000) / 1_000_000.0


def build_metadata_vector(task_key: str, augmentation: Any, prompt_text: str) -> list[float]:
    aug_repr = augmentation
    if isinstance(augmentation, (dict, list, tuple)):
        try:
            aug_repr = json.dumps(augmentation, sort_keys=True)
        except Exception:
            aug_repr = str(augmentation)
    metadata = [
        _hash_to_unit(str(task_key or "")),
        _hash_to_unit(str(aug_repr or "")),
        min(len(prompt_text or "") / 2048.0, 1.0),
    ]
    return metadata


def _fallback_prompt_vector(prompt: str) -> list[float]:
    vec = [0.0] * FALLBACK_PROMPT_DIM
    if not prompt:
        return vec
    total = 0.0
    for idx, ch in enumerate(prompt):
        bucket = (ord(ch) + idx) % FALLBACK_PROMPT_DIM
        vec[bucket] += 1.0
        total += 1.0
    if total > 0:
        vec = [v / total for v in vec]
    return vec


def _compute_prompt_vectors_with_model(
    prompts: Sequence[str],
    model_path: str | None,
    *,
    batch_size: int,
    device: torch.device,
) -> tuple[list[list[float]], str]:
    if not prompts:
        return [], "empty"
    if AutoTokenizer is None or AutoModelForSeq2SeqLM is None or not model_path:
        return [_fallback_prompt_vector(p) for p in prompts], "fallback"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        model.to(device)
        model.eval()
    except Exception:
        return [_fallback_prompt_vector(p) for p in prompts], "fallback"

    vectors: list[list[float]] = []
    bs = max(1, batch_size)
    iterator = range(0, len(prompts), bs)
    if tqdm is not None:
        total_batches = math.ceil(len(prompts) / bs)
        iterator = tqdm(iterator, desc="GraphNN Prompt Embedding", leave=False, total=total_batches)
    with torch.no_grad():
        for start in iterator:
            chunk = prompts[start : start + bs]
            tokenized = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=getattr(model.config, "max_position_embeddings", 1024),
            )
            input_ids = tokenized.input_ids.to(device)
            attention_mask = tokenized.attention_mask.to(device)
            encoder = model.get_encoder() if hasattr(model, "get_encoder") else None
            if encoder is None:
                encoder_outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                    return_dict=True,
                )
                hidden = encoder_outputs.last_hidden_state
            else:
                encoder_outputs = encoder(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                    return_dict=True,
                )
                hidden = encoder_outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp_min(1.0)
            pooled = pooled / denom
            vectors.extend(pooled.cpu().tolist())
    if tqdm is not None and hasattr(iterator, "close"):
        iterator.close()
    return vectors, "encoder"


@dataclass
class GraphNNTrainingSettings:
    learning_rate: float = 5e-4
    max_epochs: int = 2
    batch_size: int = 64
    min_examples: int = 256
    max_examples: int = 4096
    negatives_per_positive: int = 2
    embed_dim: int = 64
    hidden_dim: int = 96
    message_passing_steps: int = 2
    weight_decay: float = 1e-4
    checkpoint_name: str = "graph_nn_decoder.pt"
    clip_grad_norm: float = 1.0
    seed: int | None = None
    progress_log_interval: int = 25

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "GraphNNTrainingSettings":
        cfg = dict(cfg or {})
        return cls(
            learning_rate=float(cfg.get("learning_rate", 5e-4)),
            max_epochs=int(cfg.get("max_epochs", 2)),
            batch_size=int(cfg.get("batch_size", 64)),
            min_examples=int(cfg.get("min_examples", 256)),
            max_examples=int(cfg.get("max_examples", 4096)),
            negatives_per_positive=int(cfg.get("negatives_per_positive", 2)),
            embed_dim=int(cfg.get("embed_dim", 64)),
            hidden_dim=int(cfg.get("hidden_dim", 96)),
            message_passing_steps=int(cfg.get("message_passing_steps", 2)),
            weight_decay=float(cfg.get("weight_decay", 1e-4)),
            checkpoint_name=str(cfg.get("checkpoint_name", "graph_nn_decoder.pt") or "graph_nn_decoder.pt"),
            clip_grad_norm=float(cfg.get("clip_grad_norm", 1.0)),
            seed=int(cfg["seed"]) if cfg.get("seed") is not None else None,
            progress_log_interval=int(cfg.get("progress_log_interval", 25)),
        )


class GraphNNDataset(Dataset):
    def __init__(self, samples: Sequence[tuple[list[int], list[float], list[float], int]]):
        self.samples = list(samples)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        seq, prompt_vec, meta_vec, label = self.samples[idx]
        return (
            torch.tensor(seq, dtype=torch.long),
            torch.tensor(prompt_vec, dtype=torch.float32),
            torch.tensor(meta_vec, dtype=torch.float32),
            torch.tensor(float(label), dtype=torch.float32),
        )


def _collate_batch(
    batch: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs, prompt_vecs, meta_vecs, labels = zip(*batch)
    lengths = [seq.size(0) for seq in seqs]
    max_len = max(lengths)
    padded = torch.full((len(seqs), max_len), PAD_TOKEN_INDEX, dtype=torch.long)
    for i, seq in enumerate(seqs):
        padded[i, : lengths[i]] = seq
    mask = (padded != PAD_TOKEN_INDEX).float()
    prompt_tensor = torch.stack(prompt_vecs)
    metadata_tensor = torch.stack(meta_vecs)
    labels_tensor = torch.stack(labels)
    return padded, mask, prompt_tensor, metadata_tensor, labels_tensor


class GraphNNDecoderModel(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        message_steps: int,
        pad_index: int,
        prompt_dim: int,
        metadata_dim: int,
    ):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_index)
        self.input_proj = nn.Linear(embed_dim, hidden_dim)
        self.message_layer = nn.Linear(hidden_dim * 3, hidden_dim)
        self.prompt_proj = nn.Linear(prompt_dim, hidden_dim) if prompt_dim else None
        self.metadata_proj = nn.Linear(metadata_dim, hidden_dim) if metadata_dim else None
        fused_dim = hidden_dim
        if self.prompt_proj is not None:
            fused_dim += hidden_dim
        if self.metadata_proj is not None:
            fused_dim += hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.message_steps = max(1, message_steps)
        self.pad_index = pad_index

    def forward(
        self,
        tokens: torch.Tensor,
        mask: torch.Tensor,
        prompt_vecs: torch.Tensor,
        metadata_vecs: torch.Tensor,
    ) -> torch.Tensor:
        embed = self.embed(tokens)
        h = torch.relu(self.input_proj(embed))
        mask_unsqueezed = mask.unsqueeze(-1)
        for _ in range(self.message_steps):
            left = torch.roll(h, shifts=1, dims=1) * mask_unsqueezed
            right = torch.roll(h, shifts=-1, dims=1) * mask_unsqueezed
            messages = torch.cat([h, left, right], dim=-1)
            h = torch.relu(self.message_layer(messages))
            h = h * mask_unsqueezed
        pooled = (h * mask_unsqueezed).sum(dim=1)
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = pooled / denom

        features = [pooled]
        if self.prompt_proj is not None and prompt_vecs.numel() > 0:
            features.append(torch.relu(self.prompt_proj(prompt_vecs)))
        if self.metadata_proj is not None and metadata_vecs.numel() > 0:
            features.append(torch.relu(self.metadata_proj(metadata_vecs)))
        fused = torch.cat(features, dim=-1)
        logits = self.classifier(fused).squeeze(-1)
        return logits


class GraphNNRuntime:
    def __init__(self, model: GraphNNDecoderModel, device: torch.device, metadata: dict[str, Any]):
        self.model = model
        self.device = device
        self.metadata = metadata or {}
        self.pad_index = int(self.metadata.get("pad_index", PAD_TOKEN_INDEX))
        self.prompt_dim = int(self.metadata.get("prompt_dim", 0))
        self.meta_dim = int(self.metadata.get("metadata_dim", 0))
        self.model.to(device)
        self.model.eval()

    def zero_prompt_vector(self) -> list[float]:
        return [0.0] * self.prompt_dim if self.prompt_dim > 0 else [0.0]

    def zero_metadata_vector(self) -> list[float]:
        return [0.0] * self.meta_dim if self.meta_dim > 0 else [0.0]

    def normalize_prompt_vector(self, vector: Sequence[float] | None) -> list[float]:
        return self._normalize_vector(vector, self.prompt_dim)

    def normalize_metadata_vector(self, vector: Sequence[float] | None) -> list[float]:
        return self._normalize_vector(vector, self.meta_dim)

    def score(self, text: str, prompt_vec: Sequence[float] | None, metadata_vec: Sequence[float] | None) -> float:
        encoded = encode_text(text)
        if not encoded:
            return 1.0
        tokens = torch.tensor(encoded, dtype=torch.long, device=self.device).unsqueeze(0)
        mask = (tokens != self.pad_index).float()
        prompt_tensor = torch.tensor(self.normalize_prompt_vector(prompt_vec), dtype=torch.float32, device=self.device).unsqueeze(0)
        metadata_tensor = torch.tensor(self.normalize_metadata_vector(metadata_vec), dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            logits = self.model(tokens, mask, prompt_tensor, metadata_tensor)
            return float(torch.sigmoid(logits).item())

    @staticmethod
    def _normalize_vector(vector: Sequence[float] | None, expected_dim: int) -> list[float]:
        if expected_dim <= 0:
            return []
        vec = list(vector) if vector is not None else []
        if len(vec) >= expected_dim:
            return vec[:expected_dim]
        return vec + [0.0] * (expected_dim - len(vec))


def _extract_dataset_columns(train_dataset: Any) -> tuple[list[str], list[str], list[str], list[Any]]:
    prompts: list[str] = []
    answers: list[str] = []
    task_keys: list[str] = []
    augmentations: list[Any] = []

    if train_dataset is None:
        return prompts, answers, task_keys, augmentations

    if hasattr(train_dataset, "to_dict"):
        data = train_dataset.to_dict()
        prompts = list(data.get("prompt") or [])
        answers = list(data.get("correct_answer") or [])
        task_keys = list(data.get("task_key") or [""] * len(prompts))
        augmentations = list(data.get("augmentation") or [{}] * len(prompts))
        return prompts, answers, task_keys, augmentations

    try:
        iterator = train_dataset if isinstance(train_dataset, Sequence) else list(train_dataset)
    except Exception:
        return prompts, answers, task_keys, augmentations

    for item in iterator:
        if isinstance(item, dict):
            prompts.append(str(item.get("prompt", "")))
            answers.append(str(item.get("correct_answer", "")))
            task_keys.append(str(item.get("task_key", "")))
            augmentations.append(item.get("augmentation", {}))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            prompts.append(str(item[0]))
            answers.append(str(item[1]))
            task_keys.append("")
            augmentations.append({})
    return prompts, answers, task_keys, augmentations


def build_training_samples(
    paired_data: Sequence[tuple[str, str, list[float], list[float]]],
    settings: GraphNNTrainingSettings,
    *,
    rng: random.Random,
    progress_interval: int = 0,
) -> tuple[list[tuple[list[int], list[float], list[float], int]], int]:
    samples: list[tuple[list[int], list[float], list[float], int]] = []
    positives = 0
    total_items = len(paired_data)
    start_time = time.time()
    for idx, (target_text, _prompt_text, prompt_vec, meta_vec) in enumerate(paired_data, start=1):
        sanitized = sanitize_text(target_text)
        if len(sanitized) < 2:
            continue
        encoded = encode_sanitized_text(sanitized)
        positives += 1
        samples.append((encoded, prompt_vec, meta_vec, 1))
        for _ in range(max(0, settings.negatives_per_positive)):
            negative = generate_negative_from_sanitized(sanitized, rng)
            if not negative:
                continue
            try:
                neg_encoded = encode_sanitized_text(negative)
            except KeyError:
                neg_encoded = encode_text(negative)
            if neg_encoded:
                samples.append((neg_encoded, prompt_vec, meta_vec, 0))
        if progress_interval > 0 and (
            positives == 1
            or positives % progress_interval == 0
            or idx == total_items
            or (total_items > 0 and idx % (progress_interval * 10) == 0)
        ):
            elapsed = time.time() - start_time
            print(
                "ℹ️ Graph NN decoder sample build progress: "
                f"{positives} positives processed "
                f"({idx}/{total_items} source rows), "
                f"{len(samples)} total samples assembled, "
                f"elapsed={elapsed:.1f}s",
                flush=True,
            )
    return samples, positives


def train_graph_nn_decoder(
    train_dataset: Any,
    graph_nn_cfg: dict[str, Any],
    output_dir: str,
    model_path: str | None = None,
) -> dict[str, Any]:
    enabled = bool(graph_nn_cfg.get("enabled", False))
    if not enabled:
        return {"success": False, "reason": "disabled"}
    if output_dir is None:
        return {"success": False, "reason": "no_output_dir"}
    os.makedirs(output_dir, exist_ok=True)

    settings = GraphNNTrainingSettings.from_config(graph_nn_cfg.get("ttt") or {})
    rng = random.Random(settings.seed or 0)

    prompts, answers, task_keys, augmentations = _extract_dataset_columns(train_dataset)
    if not prompts or not answers:
        return {"success": False, "reason": "empty_dataset"}

    paired = list(zip(prompts, answers, task_keys or [""] * len(prompts), augmentations or [{}] * len(prompts)))
    if settings.max_examples > 0 and len(paired) > settings.max_examples:
        paired = rng.sample(paired, settings.max_examples)

    prompts_sampled = [p for p, *_ in paired]
    embed_batch_size = int(graph_nn_cfg.get("prompt_embed_batch_size", max(1, settings.batch_size // 2)))
    embed_device_cfg = str(graph_nn_cfg.get("prompt_embed_device", "") or "").strip().lower()
    if embed_device_cfg == "cpu":
        embed_device = torch.device("cpu")
    elif embed_device_cfg == "cuda" and torch.cuda.is_available():
        embed_device = torch.device("cuda")
    else:
        embed_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    prompt_vectors, feature_source = _compute_prompt_vectors_with_model(
        prompts_sampled,
        model_path,
        batch_size=embed_batch_size,
        device=embed_device,
    )
    if not prompt_vectors:
        return {"success": False, "reason": "prompt_embedding_failure"}
    if feature_source == "fallback":
        print("ℹ️ Graph NN decoder using fallback prompt embeddings (hash pooling).", flush=True)
    else:
        device_label = "cpu" if embed_device.type == "cpu" else "cuda"
        print(
            "ℹ️ Graph NN decoder prompt embeddings sourced from %s encoder on %s with batch_size=%d."
            % (feature_source, device_label, embed_batch_size),
            flush=True,
        )

    print(
        f"ℹ️ Graph NN decoder: building metadata vectors for {len(paired)} paired item(s)…",
        flush=True,
    )
    metadata_vectors: list[list[float]] = []
    meta_progress_interval = 0
    if settings.progress_log_interval > 0 and paired:
        meta_progress_interval = max(
            1,
            min(len(paired), settings.progress_log_interval * 4),
        )
    meta_start = time.time()
    for idx, (prompt, _, task_key, augmentation) in enumerate(paired, start=1):
        metadata_vectors.append(build_metadata_vector(task_key, augmentation, prompt))
        if meta_progress_interval > 0 and (
            idx == 1 or idx % meta_progress_interval == 0 or idx == len(paired)
        ):
            elapsed = time.time() - meta_start
            print(
                "ℹ️ Graph NN decoder metadata progress: "
                f"{idx}/{len(paired)} built, elapsed={elapsed:.1f}s",
                flush=True,
            )
    meta_elapsed = time.time() - meta_start
    print(
        f"ℹ️ Graph NN decoder: metadata vectors ready (elapsed={meta_elapsed:.1f}s).",
        flush=True,
    )

    prompt_dim = len(prompt_vectors[0])
    metadata_dim = len(metadata_vectors[0]) if metadata_vectors else 0

    data_for_samples = [
        (answer, prompt, prompt_vec, meta_vec)
        for (prompt, answer, _, _), prompt_vec, meta_vec in zip(paired, prompt_vectors, metadata_vectors, strict=False)
    ]
    sample_progress_interval = 0
    if settings.progress_log_interval > 0 and data_for_samples:
        sample_progress_interval = max(
            1,
            min(len(data_for_samples), settings.progress_log_interval * 4),
        )
    print(
        f"ℹ️ Graph NN decoder: assembling training samples (negatives_per_positive={settings.negatives_per_positive})…",
        flush=True,
    )
    samples, positives = build_training_samples(
        data_for_samples,
        settings,
        rng=rng,
        progress_interval=sample_progress_interval,
    )
    print(
        "ℹ️ Graph NN decoder: sample assembly complete "
        f"({positives} positives => {len(samples)} total samples).",
        flush=True,
    )
    if positives < settings.min_examples:
        return {
            "success": False,
            "reason": "insufficient_examples",
            "positive_examples": positives,
            "min_required": settings.min_examples,
        }

    dataset = GraphNNDataset(samples)
    dataloader = DataLoader(
        dataset,
        batch_size=max(1, settings.batch_size),
        shuffle=True,
        collate_fn=_collate_batch,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = GraphNNDecoderModel(
        vocab_size=len(VOCAB) + 1,
        embed_dim=settings.embed_dim,
        hidden_dim=settings.hidden_dim,
        message_steps=settings.message_passing_steps,
        pad_index=PAD_TOKEN_INDEX,
        prompt_dim=prompt_dim,
        metadata_dim=metadata_dim,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss()

    history: list[dict[str, float]] = []
    total_steps = 0
    total_epochs = max(1, settings.max_epochs)
    total_batches = max(1, math.ceil(len(dataset) / max(1, settings.batch_size)))
    train_start = time.time()
    global_batches = total_batches * total_epochs
    epoch_iter = range(total_epochs)
    if tqdm is not None:
        epoch_iter = tqdm(epoch_iter, desc="GraphNN Epoch", leave=False)
    for epoch_index in epoch_iter:
        model.train()
        epoch_loss = 0.0
        epoch_correct = 0
        epoch_total = 0
        batch_iter = dataloader
        if tqdm is not None:
            batch_iter = tqdm(dataloader, desc=f"GraphNN Train e{epoch_index + 1}", leave=False)
        epoch_start = time.time()
        for batch_index, (tokens, mask, prompt_vecs, metadata_vecs, labels) in enumerate(batch_iter, start=1):
            tokens = tokens.to(device)
            mask = mask.to(device)
            prompt_vecs = prompt_vecs.to(device)
            metadata_vecs = metadata_vecs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(tokens, mask, prompt_vecs, metadata_vecs)
            loss = criterion(logits, labels)
            loss.backward()
            if settings.clip_grad_norm and settings.clip_grad_norm > 0:
                nn.utils.clip_grad_norm_(model.parameters(), settings.clip_grad_norm)
            optimizer.step()

            with torch.no_grad():
                preds = torch.sigmoid(logits)
                epoch_correct += ((preds >= 0.5) == (labels >= 0.5)).sum().item()
            epoch_total += labels.numel()
            epoch_loss += loss.item() * labels.numel()
            total_steps += 1

            if settings.progress_log_interval > 0 and (
                batch_index == 1
                or batch_index % settings.progress_log_interval == 0
                or batch_index == total_batches
            ):
                avg_loss_so_far = epoch_loss / max(1, epoch_total)
                acc_so_far = epoch_correct / max(1, epoch_total)
                overall_step = epoch_index * total_batches + batch_index
                elapsed = time.time() - epoch_start
                print(
                    "ℹ️ Graph NN decoder progress: "
                    f"epoch {epoch_index + 1}/{total_epochs}, "
                    f"batch {batch_index}/{total_batches} "
                    f"({overall_step}/{global_batches}), "
                    f"loss={avg_loss_so_far:.4f}, acc={acc_so_far:.2%}, "
                    f"elapsed={elapsed:.1f}s",
                    flush=True,
                )

        if tqdm is not None and hasattr(batch_iter, "close"):
            batch_iter.close()

        avg_loss = epoch_loss / max(1, epoch_total)
        accuracy = epoch_correct / max(1, epoch_total)
        history.append({"epoch": epoch_index + 1, "loss": avg_loss, "accuracy": accuracy})
        msg = (
            f"ℹ️ Graph NN decoder epoch {epoch_index + 1}/{total_epochs}: "
            f"loss={avg_loss:.4f}, accuracy={accuracy:.2%}"
        )
        print(msg, flush=True)
        if tqdm is not None and hasattr(epoch_iter, "set_postfix"):
            epoch_iter.set_postfix({"loss": f"{avg_loss:.4f}", "acc": f"{accuracy:.2%}"})

    model.eval()
    checkpoint_path = os.path.join(output_dir, settings.checkpoint_name)
    torch.save(
        {
            "model_state": model.state_dict(),
            "settings": settings.__dict__,
            "metadata": {
                "timestamp": time.time(),
                "positive_examples": positives,
                "total_samples": len(dataset),
                "history": history,
                "pad_index": PAD_TOKEN_INDEX,
                "prompt_dim": prompt_dim,
                "metadata_dim": metadata_dim,
                "feature_source": feature_source,
            },
        },
        checkpoint_path,
    )

    total_elapsed = time.time() - train_start
    print(
        f"ℹ️ Graph NN decoder training finished in {total_elapsed:.1f}s "
        f"over {total_epochs} epoch(s) and {global_batches} batch(es).",
        flush=True,
    )

    return {
        "success": True,
        "checkpoint_path": checkpoint_path,
        "history": history,
        "positive_examples": positives,
        "total_samples": len(dataset),
        "steps": total_steps,
        "feature_source": feature_source,
    }


def load_graph_nn_decoder(
    checkpoint_path: str,
    map_location: str | torch.device | None = None,
) -> GraphNNRuntime | None:
    if not checkpoint_path or not os.path.exists(checkpoint_path):
        return None
    map_location = map_location or ("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    settings_dict = checkpoint.get("settings") or {}
    metadata = checkpoint.get("metadata") or {}
    settings = GraphNNTrainingSettings.from_config(settings_dict)
    prompt_dim = int(metadata.get("prompt_dim", 0))
    metadata_dim = int(metadata.get("metadata_dim", 0))
    model = GraphNNDecoderModel(
        vocab_size=len(VOCAB) + 1,
        embed_dim=settings.embed_dim,
        hidden_dim=settings.hidden_dim,
        message_steps=settings.message_passing_steps,
        pad_index=int(metadata.get("pad_index", PAD_TOKEN_INDEX)),
        prompt_dim=prompt_dim,
        metadata_dim=metadata_dim,
    )
    model.load_state_dict(checkpoint["model_state"])
    device = torch.device(map_location)
    return GraphNNRuntime(model=model, device=device, metadata=metadata)


def compute_prompt_vectors_from_model(
    model,
    tokenizer,
    prompts: Sequence[str],
    *,
    device: torch.device,
    max_length: int = 1024,
) -> list[list[float]]:
    if not prompts:
        return []
    encoder = model.get_encoder() if hasattr(model, "get_encoder") else None
    if encoder is None:
        return [_fallback_prompt_vector(p) for p in prompts]

    vectors: list[list[float]] = []
    bs =  max(1, len(prompts) // 4)
    bs = min(bs, 16)
    if bs == 0:
        bs = 4
    with torch.no_grad():
        for start in range(0, len(prompts), bs):
            chunk = prompts[start : start + bs]
            tokenized = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
            )
            input_ids = tokenized.input_ids.to(device)
            attention_mask = tokenized.attention_mask.to(device)
            outputs = encoder(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                return_dict=True,
            )
            hidden = outputs.last_hidden_state
            mask = attention_mask.unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1)
            denom = mask.sum(dim=1).clamp_min(1.0)
            pooled = pooled / denom
            vectors.extend(pooled.detach().cpu().tolist())
    return vectors
