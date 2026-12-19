"""Fine-tune a multilingual encoder for line classification and BIO entity tagging."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.local_parser import LINE_LABELS, NER_LABELS

DEFAULT_BASE_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def align_bio_labels(offsets: list[tuple[int, int]], entities: list[dict], ner_to_id: dict[str, int]) -> list[int]:
    """Align character-level entity spans to fast-tokenizer subword offsets."""
    tags = [-100 if s == e else ner_to_id["O"] for s, e in offsets]
    for ent in entities:
        e_start, e_end, label = int(ent["start"]), int(ent["end"]), str(ent["label"])
        b_tag = ner_to_id.get(f"B-{label}")
        i_tag = ner_to_id.get(f"I-{label}")
        if b_tag is None or i_tag is None:
            continue
        first = True
        for idx, (t_start, t_end) in enumerate(offsets):
            if t_start == t_end:
                continue
            if t_end <= e_start or t_start >= e_end:
                continue
            tags[idx] = b_tag if first else i_tag
            first = False
    return tags


def build_dual_head_class():
    import torch
    import torch.nn as nn
    from transformers import AutoModel

    class DualHeadCVParser(nn.Module):
        def __init__(self, base_model: str, num_line_labels: int, num_ner_labels: int, dropout: float = 0.1):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base_model)
            hidden = int(self.encoder.config.hidden_size)
            self.dropout = nn.Dropout(dropout)
            self.line_head = nn.Linear(hidden, num_line_labels)
            self.ner_head = nn.Linear(hidden, num_ner_labels)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            hidden = self.dropout(outputs.last_hidden_state)
            mask = attention_mask.unsqueeze(-1).float()
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            line_logits = self.line_head(pooled)
            token_logits = self.ner_head(hidden)
            return line_logits, token_logits

    return DualHeadCVParser


def _load_lines(jsonl_path: Path) -> list[dict]:
    items = []
    for raw in jsonl_path.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        doc = json.loads(raw)
        items.extend(doc["lines"])
    return items


def train_parser(
    data_dir: Path,
    output_dir: Path,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    epochs: int = 4,
    batch_size: int = 32,
    learning_rate: float = 4e-5,
    max_length: int = 96,
) -> dict:
    from sklearn.metrics import f1_score
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoTokenizer

    line_to_id = {name: i for i, name in enumerate(LINE_LABELS)}
    ner_to_id = {name: i for i, name in enumerate(NER_LABELS)}
    tokenizer = AutoTokenizer.from_pretrained(base_model)

    class LineDataset(Dataset):
        def __init__(self, records: list[dict]):
            texts = [rec["text"] for rec in records]
            encodings = tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=max_length,
                return_offsets_mapping=True,
            )
            self.input_ids = torch.tensor(encodings["input_ids"], dtype=torch.long)
            self.attention_mask = torch.tensor(encodings["attention_mask"], dtype=torch.long)
            self.line_y = torch.tensor([line_to_id[rec["line_role"]] for rec in records], dtype=torch.long)
            self.ner_y = torch.tensor(
                [
                    align_bio_labels(offsets, rec.get("entities", []), ner_to_id)
                    for offsets, rec in zip(encodings["offset_mapping"], records, strict=True)
                ],
                dtype=torch.long,
            )

        def __len__(self) -> int:
            return len(self.line_y)

        def __getitem__(self, idx: int) -> dict:
            return {
                "input_ids": self.input_ids[idx],
                "attention_mask": self.attention_mask[idx],
                "line_y": self.line_y[idx],
                "ner_y": self.ner_y[idx],
            }

    train_lines = _load_lines(data_dir / "train.jsonl")
    val_lines = _load_lines(data_dir / "val.jsonl")
    test_path = data_dir / "test.jsonl"
    test_lines = _load_lines(test_path) if test_path.is_file() else []

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    pin = device.type == "cuda"
    if device.type == "cuda":
        print(f"Training on {torch.cuda.get_device_name(0)} (bf16={use_bf16})")
    else:
        print("Training on CPU")

    train_loader = DataLoader(LineDataset(train_lines), batch_size=batch_size, shuffle=True, pin_memory=pin)
    val_loader = DataLoader(LineDataset(val_lines), batch_size=batch_size, shuffle=False, pin_memory=pin)
    test_loader = (
        DataLoader(LineDataset(test_lines), batch_size=batch_size, shuffle=False, pin_memory=pin)
        if test_lines
        else None
    )

    DualHeadCVParser = build_dual_head_class()
    model = DualHeadCVParser(base_model, len(LINE_LABELS), len(NER_LABELS)).to(device)
    # Fused AdamW avoids an extra model-sized foreach buffer for large multilingual embeddings.
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01, fused=pin)
    line_loss_fn = nn.CrossEntropyLoss()
    ner_loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    non_o_labels = [i for i in range(1, len(NER_LABELS))]

    def _evaluate(loader: DataLoader) -> tuple[float, float, float]:
        model.eval()
        line_true, line_pred, ner_true, ner_pred = [], [], [], []
        with torch.no_grad():
            for batch in loader:
                ids = batch["input_ids"].to(device, non_blocking=pin)
                mask = batch["attention_mask"].to(device, non_blocking=pin)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    l_log, t_log = model(ids, mask)
                line_true.extend(batch["line_y"].tolist())
                line_pred.extend(l_log.argmax(dim=-1).cpu().tolist())
                ny = batch["ner_y"].view(-1).tolist()
                np_pred = t_log.argmax(dim=-1).cpu().view(-1).tolist()
                for yt, yp in zip(ny, np_pred, strict=True):
                    if yt != -100:
                        ner_true.append(yt)
                        ner_pred.append(yp)
        lf1 = round(float(f1_score(line_true, line_pred, average="macro", zero_division=0)), 4)
        nf1 = round(float(f1_score(ner_true, ner_pred, labels=non_o_labels, average="micro", zero_division=0)), 4)
        return lf1, nf1, round((lf1 + nf1) / 2, 4)

    best_score = -1.0
    best_dir = output_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            ids = batch["input_ids"].to(device, non_blocking=pin)
            mask = batch["attention_mask"].to(device, non_blocking=pin)
            ly = batch["line_y"].to(device, non_blocking=pin)
            ny = batch["ner_y"].to(device, non_blocking=pin)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                line_logits, token_logits = model(ids, mask)
                loss_line = line_loss_fn(line_logits, ly)
                loss_ner = ner_loss_fn(token_logits.view(-1, len(NER_LABELS)), ny.view(-1))
                loss = loss_line + 1.5 * loss_ner
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        line_f1, ner_f1, combined = _evaluate(val_loader)
        epoch_stat = {
            "epoch": epoch,
            "train_loss": round(total_loss / max(len(train_loader), 1), 4),
            "val_line_macro_f1": line_f1,
            "val_ner_micro_f1": ner_f1,
            "combined_f1": combined,
        }
        history.append(epoch_stat)
        print(json.dumps(epoch_stat), flush=True)

        if combined > best_score:
            best_score = combined
            torch.save(model.state_dict(), best_dir / "weights.pt")
            tokenizer.save_pretrained(str(best_dir))
            (best_dir / "train_config.json").write_text(
                json.dumps(
                    {
                        "base_model": base_model,
                        "max_length": max_length,
                        "line_labels": list(LINE_LABELS),
                        "ner_labels": list(NER_LABELS),
                        "best_metrics": epoch_stat,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

    test_metrics = None
    if test_loader is not None and (best_dir / "weights.pt").is_file():
        model.load_state_dict(torch.load(best_dir / "weights.pt", map_location="cpu", weights_only=True))
        t_lf1, t_nf1, t_comb = _evaluate(test_loader)
        test_metrics = {"test_line_macro_f1": t_lf1, "test_ner_micro_f1": t_nf1, "test_combined_f1": t_comb}
        cfg = json.loads((best_dir / "train_config.json").read_text(encoding="utf-8"))
        cfg["test_metrics"] = test_metrics
        (best_dir / "train_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    return {
        "best_combined_f1": best_score,
        "test_metrics": test_metrics,
        "history": history,
        "checkpoint_dir": str(best_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune a multilingual dual-head CV parser.")
    parser.add_argument("--data-dir", type=Path, default=Path("work/parser_dataset"))
    parser.add_argument("--output-dir", type=Path, default=Path("work/parser_ckpt"))
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--max-length", type=int, default=96)
    parser.add_argument("--seed", type=int, help="Seed PyTorch initialization, dropout and batch shuffling.")
    args = parser.parse_args()
    if args.seed is not None:
        import torch

        torch.manual_seed(args.seed)
    summary = train_parser(
        args.data_dir,
        args.output_dir,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        max_length=args.max_length,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
