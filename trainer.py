import math
from dataclasses import asdict
from typing import Optional, Callable, Dict, Any

import torch
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

class BarebonesTrainer:
    """
    Minimal Trainer-like class.
    Expects a Hugging Face model where model(**batch) returns an object with `.loss`
    (and optionally `.logits`). Batches are produced by a HF data_collator.
    """

    def __init__(
        self,
        model,
        training_args,
        train_dataset,
        eval_dataset=None,
        tokenizer=None,
        data_collator=None,
        compute_metrics: Optional[Callable[[Dict[str, Any]], Dict[str, float]]] = None,
    ):
        self.model = model
        self.args = training_args
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.data_collator = data_collator
        self.compute_metrics = compute_metrics

        if self.data_collator is None:
            raise ValueError("`data_collator` must be provided (per your request).")

        self.device = getattr(self.args, "device", None) or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        # AMP (optional, if present on args)
        self.use_fp16 = bool(getattr(self.args, "fp16", False))
        self.use_bf16 = bool(getattr(self.args, "bf16", False))
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_fp16)

    def _train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=getattr(self.args, "per_device_train_batch_size", 8),
            shuffle=True,
            collate_fn=self.data_collator,
            num_workers=getattr(self.args, "dataloader_num_workers", 0),
            pin_memory=(self.device == "cuda"),
        )

    def _eval_dataloader(self):
        if self.eval_dataset is None:
            return None
        return DataLoader(
            self.eval_dataset,
            batch_size=getattr(self.args, "per_device_eval_batch_size", 8),
            shuffle=False,
            collate_fn=self.data_collator,
            num_workers=getattr(self.args, "dataloader_num_workers", 0),
            pin_memory=(self.device == "cuda"),
        )

    def _move_to_device(self, batch):
        return {k: v.to(self.device) for k, v in batch.items()}

    def train(self):
        train_loader = self._train_dataloader()

        self.model.to(self.device)
        self.model.train()

        lr = getattr(self.args, "learning_rate", 5e-5)
        wd = getattr(self.args, "weight_decay", 0.0)
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=wd)

        num_epochs = int(getattr(self.args, "num_train_epochs", 1))
        grad_accum = int(getattr(self.args, "gradient_accumulation_steps", 1))
        warmup_steps = int(getattr(self.args, "warmup_steps", 0))
        max_grad_norm = getattr(self.args, "max_grad_norm", None)

        steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
        max_steps = getattr(self.args, "max_steps", -1)
        total_steps = steps_per_epoch * num_epochs if max_steps in (-1, None) else int(max_steps)

        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps,
        )

        logging_steps = int(getattr(self.args, "logging_steps", 50))
        do_eval = self.eval_dataset is not None
        eval_steps = getattr(self.args, "eval_steps", None)  # if set, eval mid-epoch
        global_step = 0

        for epoch in range(num_epochs):
            optimizer.zero_grad(set_to_none=True)

            for step, batch in enumerate(train_loader):
                batch = self._move_to_device(batch)

                autocast_enabled = (self.use_fp16 or self.use_bf16) and (self.device == "cuda")
                autocast_dtype = torch.bfloat16 if self.use_bf16 else torch.float16

                with torch.cuda.amp.autocast(enabled=autocast_enabled, dtype=autocast_dtype):
                    outputs = self.model(**batch)
                    loss = outputs.loss / grad_accum

                if self.use_fp16:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

                if (step + 1) % grad_accum == 0:
                    if max_grad_norm is not None:
                        if self.use_fp16:
                            self.scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_grad_norm)

                    if self.use_fp16:
                        self.scaler.step(optimizer)
                        self.scaler.update()
                    else:
                        optimizer.step()

                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    global_step += 1

                    if logging_steps and global_step % logging_steps == 0:
                        print(f"epoch={epoch} step={global_step} loss={(loss.item()*grad_accum):.4f}")

                    if eval_steps is not None and do_eval and global_step % int(eval_steps) == 0:
                        metrics = self.evaluate()
                        print({**{"step": global_step}, **metrics})
                        self.model.train()

                    if max_steps not in (-1, None) and global_step >= total_steps:
                        break

            if do_eval and eval_steps is None:
                metrics = self.evaluate()
                print({**{"epoch": epoch}, **metrics})
                self.model.train()

            if max_steps not in (-1, None) and global_step >= total_steps:
                break

        return {"global_step": global_step}

    @torch.no_grad()
    def evaluate(self):
        eval_loader = self._eval_dataloader()
        if eval_loader is None:
            return {}

        self.model.to(self.device)
        self.model.eval()

        losses = []
        all_logits = []
        all_labels = []

        for batch in eval_loader:
            batch = self._move_to_device(batch)

            outputs = self.model(**batch)
            if hasattr(outputs, "loss") and outputs.loss is not None:
                losses.append(outputs.loss.detach().float().cpu())

            if hasattr(outputs, "logits") and outputs.logits is not None and "labels" in batch:
                all_logits.append(outputs.logits.detach().cpu())
                all_labels.append(batch["labels"].detach().cpu())

        metrics = {}
        if losses:
            metrics["eval_loss"] = torch.stack(losses).mean().item()

        if self.compute_metrics is not None and all_logits and all_labels:
            logits = torch.cat(all_logits, dim=0).numpy()
            labels = torch.cat(all_labels, dim=0).numpy()
            metrics.update(self.compute_metrics({"predictions": logits, "label_ids": labels}))

        return metrics