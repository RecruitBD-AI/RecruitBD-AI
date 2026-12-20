"""Offline comparison of line-only and contextual heads over the same frozen XLM-R embeddings."""

import argparse
import gzip
import json
import time
from itertools import islice
from pathlib import Path

from .documents import FAMILIES, SECTIONS
from .layout import WIDTH, synthetic_features
from .variation import training_view

ROLES = ("heading", "start", "body")
ENTRY_SECTIONS = {"experience", "education", "projects"}


def load_split(path, split, limit):
    with gzip.open(path / f"{split}.jsonl.gz", "rt", encoding="utf8") as stream:
        rows = [json.loads(line) for line in islice(stream, limit)]
    if not rows or any(d["split"] != split or d["family"] not in FAMILIES[split] for d in rows):
        raise ValueError(f"Invalid {split} documents")
    return rows


def labels(doc):
    return [(SECTIONS.index(row["section"]), ROLES.index(row["role"])) for row in doc["lines"]]


def owner_targets(doc):
    """Zero means outside an entry. Other values are one-based start line indices."""
    anchors = {}
    result = []
    for index, row in enumerate(doc["lines"], 1):
        if row["section"] not in ENTRY_SECTIONS or row["role"] == "heading":
            result.append(0)
            continue
        owner = row["owner"]
        if row["role"] == "start":
            anchors[owner] = index
        result.append(anchors[owner])
    return result


def encode(checkpoint, texts, device):
    import torch
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    base = json.loads((checkpoint / "train_config.json").read_text())["base_model"]
    model = AutoModel.from_config(AutoConfig.from_pretrained(base, local_files_only=True))
    state = torch.load(checkpoint / "weights.pt", map_location="cpu", weights_only=True)
    model.load_state_dict({k[8:]: v for k, v in state.items() if k.startswith("encoder.")})
    model.eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    vectors = []
    with torch.no_grad(), torch.autocast("cuda", enabled=device == "cuda"):
        for i in range(0, len(texts), 64):
            inputs = tokenizer(texts[i : i + 64], padding=True, truncation=True, max_length=96, return_tensors="pt").to(
                device
            )
            hidden = model(**inputs).last_hidden_state.float()
            mask = inputs.attention_mask.unsqueeze(-1)
            vectors.append(((hidden * mask).sum(1) / mask.sum(1)).cpu())
    return torch.cat(vectors)


def build_head(width, context, layout=False, links=False):
    import torch
    from torch import nn

    class DocumentHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 128), nn.GELU(), nn.Dropout(0.15))
            self.sequence = (
                nn.GRU(128, 64, batch_first=True, bidirectional=True)
                if context
                else nn.Sequential(nn.Linear(128, 224), nn.GELU(), nn.Linear(224, 128))
            )
            self.out = nn.Linear(128, len(SECTIONS) + len(ROLES))
            self.style = nn.Linear(WIDTH, 128, bias=False) if layout else None
            if links:
                self.query = nn.Linear(128, 64)
                self.key = nn.Linear(128, 64)
                self.outside = nn.Linear(128, 1)
                self.distance = nn.Embedding(33, 1)
                nn.init.zeros_(self.distance.weight)

        def forward(self, x, lengths, style=None):
            h = self.project(x)
            if self.style is not None and style is not None:
                h = h + self.style(style)
            if context:
                packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
                packed, _ = self.sequence(packed)
                h, _ = nn.utils.rnn.pad_packed_sequence(packed, batch_first=True, total_length=x.size(1))
            else:
                h = self.sequence(h)
            logits = self.out(h).split([len(SECTIONS), len(ROLES)], dim=-1)
            if not links:
                return logits
            positions = torch.arange(h.size(1), device=h.device)
            delta = positions[:, None] - positions[None, :]
            scores = self.query(h) @ self.key(h).transpose(1, 2) / 8
            scores = scores + self.distance(delta.clamp(0, 32)).squeeze(-1) - 0.25 * delta
            scores = scores.masked_fill(delta < 0, float("-inf"))
            return (*logits, torch.cat([self.outside(h), scores], dim=-1))

    return DocumentHead()


def metrics(gold, pred):
    from sklearn.metrics import f1_score

    valid = gold[:, :, 0] != -100
    truth, guess = gold[valid].numpy(), pred[valid].numpy()
    result = {
        "section_macro_f1": round(
            f1_score(truth[:, 0], guess[:, 0], labels=list(range(len(SECTIONS))), average="macro", zero_division=0), 4
        ),
        "entry_start_f1": round(f1_score(truth[:, 1] == 1, guess[:, 1] == 1, zero_division=0), 4),
        "heading_f1": round(f1_score(truth[:, 1] == 0, guess[:, 1] == 0, zero_division=0), 4),
        "exact_document": round(((gold[:, :, :2] == pred[:, :, :2]).all(-1) | ~valid).all(1).float().mean().item(), 4),
    }
    if pred.size(-1) == 3:
        owned = gold[:, :, 2] > 0
        indices = gold.new_tensor(range(1, gold.size(1) + 1))
        body = owned & (gold[:, :, 2] != indices)
        result["body_owner_accuracy"] = (
            round((pred[:, :, 2] == gold[:, :, 2])[body].float().mean().item(), 4) if body.any() else None
        )
        result["pointer_start_f1"] = round(
            f1_score((gold[:, :, 2] == indices)[valid], (pred[:, :, 2] == indices)[valid], zero_division=0), 4
        )
    return result


def train(args, *, documents=None, context_only=False, seeds=None):
    import torch
    from torch.nn.utils.rnn import pad_sequence

    start = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    docs = (
        documents
        if documents is not None
        else {s: load_split(args.data, s, args.train if s == "train" else args.evaluate) for s in FAMILIES}
    )
    if documents is None and args.augment:
        docs["train"] = [training_view(d, args.seed) if d["id"].endswith("-1") else d for d in docs["train"]]
    texts = sorted(
        {line["text"] for rows in docs.values() for d in rows for line in d["lines"]}, key=lambda t: (len(t), t)
    )
    table = {t: i for i, t in enumerate(texts)}
    vectors = encode(args.checkpoint, texts, device).to(device)
    report = {
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "torch": torch.__version__,
        "documents": {k: len(v) for k, v in docs.items()},
        "unique_lines": len(texts),
        "embedding_seconds": round(time.perf_counter() - start, 2),
        "settings": {k: str(v) for k, v in vars(args).items()},
    }
    data = {}
    for s, rows in docs.items():
        ids = pad_sequence([torch.tensor([table[line["text"]] for line in d["lines"]]) for d in rows], batch_first=True)
        targets = pad_sequence(
            [
                torch.tensor([(*pair, owner) for pair, owner in zip(labels(d), owner_targets(d), strict=True)])
                for d in rows
            ],
            batch_first=True,
            padding_value=-100,
        )
        styles = pad_sequence([torch.tensor(synthetic_features(d, args.seed)) for d in rows], batch_first=True)
        data[s] = ids.to(device), targets.to(device), torch.tensor([len(d["lines"]) for d in rows]), styles.to(device)
    if seeds is not None:
        if not context_only:
            raise ValueError("Repeated runs require the context head")
        for seed in seeds:
            run_args = argparse.Namespace(**vars(args))
            run_args.seed = seed
            run_args.output = args.output / str(seed)
            run_report = {**report, "settings": {k: str(v) for k, v in vars(run_args).items()}}
            fit_heads(run_args, docs, data, vectors, device, run_report, time.perf_counter(), context_only)
        return
    fit_heads(args, docs, data, vectors, device, report, start, context_only)


def fit_heads(args, docs, data, vectors, device, report, start, context_only):
    import torch

    args.output.mkdir(parents=True, exist_ok=True)
    models = ("context", "layout") if args.layout else ("line", "context")
    if args.links:
        models = ("context", "links")
    if context_only:
        models = ("context",)
    for name in models:
        torch.manual_seed(args.seed)
        head = build_head(vectors.size(1), name != "line", name == "layout", name == "links").to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=0.002)
        loss = torch.nn.CrossEntropyLoss()
        run_start = time.perf_counter()

        @torch.no_grad()
        def evaluate(split, mask=False):
            head.eval()
            ids, y, lengths, styles = data[split]
            predictions = []
            for i in range(0, len(ids), 64):
                logits = head(vectors[ids[i : i + 64]], lengths[i : i + 64], None if mask else styles[i : i + 64])
                predictions.append(torch.stack([z.argmax(-1) for z in logits], dim=-1))
            return y.cpu(), torch.cat(predictions).cpu()

        best = -1
        history = []
        checkpoint = args.output / f"{name}.pt"
        ids, targets, lengths, styles = data["train"]
        for epoch in range(args.epochs):
            head.train()
            for batch in torch.randperm(len(ids), generator=torch.Generator().manual_seed(args.seed + epoch)).split(64):
                opt.zero_grad()
                sections, roles, *links = head(vectors[ids[batch]], lengths[batch], styles[batch])
                y = targets[batch]
                objective = loss(sections.transpose(1, 2), y[:, :, 0]) + loss(roles.transpose(1, 2), y[:, :, 1])
                if links:
                    objective = objective + loss(links[0].transpose(1, 2), y[:, :, 2])
                objective.backward()
                torch.nn.utils.clip_grad_norm_(head.parameters(), 1)
                opt.step()
            val = metrics(*evaluate("dev"))
            history.append(val)
            score = val["section_macro_f1"] + val["entry_start_f1"]
            if score > best:
                best = score
                best_epoch = epoch + 1
                torch.save(head.state_dict(), checkpoint)
        head.load_state_dict(torch.load(checkpoint, weights_only=True))
        y, p = evaluate("test")
        groups = {}
        for field in ("language", "family"):
            for value in sorted({d[field] for d in docs["test"]}):
                idx = [i for i, d in enumerate(docs["test"]) if d[field] == value]
                groups[value] = metrics(y[idx], p[idx])
        report[name] = {
            "parameters": sum(v.numel() for v in head.parameters()),
            "best_epoch": best_epoch,
            "dev": history,
            "test": metrics(y, p),
            "groups": groups,
            "seconds": round(time.perf_counter() - run_start, 2),
        }
        if name == "layout":
            report[name]["masked_test"] = metrics(*evaluate("test", mask=True))
        print(name, report[name]["test"], flush=True)
    report["seconds"] = round(time.perf_counter() - start, 2)
    if device == "cuda":
        report["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    (args.output / "results.json").write_text(json.dumps(report, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument("--augment", action="store_true")
    experiment = cli.add_mutually_exclusive_group()
    experiment.add_argument(
        "--layout", action="store_true", help="Compare contextual heads with and without style features"
    )
    experiment.add_argument("--links", action="store_true", help="Jointly predict entry ownership and line labels")
    cli.add_argument("--train", type=int, default=2400)
    cli.add_argument("--evaluate", type=int, default=400)
    cli.add_argument("--epochs", type=int, default=8)
    train(cli.parse_args())
