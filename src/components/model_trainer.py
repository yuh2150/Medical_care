import json
import math
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score, precision_score, recall_score
from torch import nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from transformers import ViTForImageClassification

from ..entity.artifact_entity import DataTransformationArtifact, ModelTrainerArtifact
from ..entity.config_entity import ModelTrainerConfig
from ..mlflow_utils import log_artifacts, log_metrics, log_params, setup_mlflow
from ..observability.logging_config import get_logger
from ..observability.tracing import trace_function

logger = get_logger(__name__)


class HAM10000Dataset(Dataset):
	def __init__(self, df: pd.DataFrame, label_to_index: Dict[str, int], transform: transforms.Compose):
		self.df = df.reset_index(drop=True)
		self.label_to_index = label_to_index
		self.transform = transform

	def __len__(self) -> int:
		return len(self.df)

	def __getitem__(self, idx: int):
		row = self.df.iloc[idx]
		image_path = row["image_path"]
		label = row["label"]
		with Image.open(image_path) as img:
			img = img.convert("RGB")
			image = self.transform(img)
		return image, self.label_to_index[label], idx


class ModelTrainer:
	def __init__(self, config: ModelTrainerConfig, data_artifact: DataTransformationArtifact):
		self.config = config
		self.data_artifact = data_artifact
		self.root_dir = self.config.resolve_dir()
		self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

		self.checkpoint_path = self.root_dir / "checkpoint_last.pt"
		self.best_model_path = self.root_dir / "model_best.pt"
		self.last_model_path = self.root_dir / "model_last.pt"
		self.metrics_path = self.root_dir / "metrics.json"
		self.history_path = self.root_dir / "training_history.json"

	def _set_seed(self):
		random.seed(self.config.seed)
		torch.manual_seed(self.config.seed)
		torch.cuda.manual_seed_all(self.config.seed)
		if self.config.deterministic:
			torch.backends.cudnn.deterministic = True
			torch.backends.cudnn.benchmark = False
		else:
			torch.backends.cudnn.benchmark = True

	def _load_transforms_config(self) -> Dict:
		path = Path(self.config.transforms_config_path)
		if path.exists():
			with path.open("r", encoding="utf-8") as f:
				return json.load(f)
		return {
			"image_size": list(self.config.image_size),
			"normalization": {
				"mean": [0.485, 0.456, 0.406],
				"std": [0.229, 0.224, 0.225],
			},
			"augmentation_by_split": {},
			"class_labels": [],
		}

	def _build_transforms(self, split: str, cfg: Dict) -> transforms.Compose:
		size = cfg.get("image_size") or list(self.config.image_size)
		mean = cfg.get("normalization", {}).get("mean", [0.485, 0.456, 0.406])
		std = cfg.get("normalization", {}).get("std", [0.229, 0.224, 0.225])
		aug_cfg = cfg.get("augmentation_by_split", {}).get(split, {})

		ops: List = []
		if split == "train":
			if aug_cfg.get("resized_crop", {}).get("enabled"):
				scale = aug_cfg.get("resized_crop", {}).get("scale", [0.95, 1.05])
				ops.append(transforms.RandomResizedCrop(tuple(size), scale=tuple(scale)))
			else:
				ops.append(transforms.Resize(size))
			if aug_cfg.get("horizontal_flip", {}).get("enabled"):
				ops.append(transforms.RandomHorizontalFlip(p=aug_cfg["horizontal_flip"].get("probability", 0.5)))
			if aug_cfg.get("vertical_flip", {}).get("enabled"):
				ops.append(transforms.RandomVerticalFlip(p=aug_cfg["vertical_flip"].get("probability", 0.3)))
			if aug_cfg.get("rotation", {}).get("enabled"):
				degrees = aug_cfg.get("rotation", {}).get("degrees", 30)
				ops.append(transforms.RandomRotation(degrees=degrees))
			if aug_cfg.get("color_jitter", {}).get("enabled"):
				cj = aug_cfg.get("color_jitter", {})
				ops.append(
					transforms.ColorJitter(
						brightness=cj.get("brightness", 0.1),
						contrast=cj.get("contrast", 0.1),
						saturation=cj.get("saturation", 0.05),
					)
				)
		else:
			ops.append(transforms.Resize(size))

		ops.extend([
			transforms.ToTensor(),
			transforms.Normalize(mean=mean, std=std),
		])

		if split == "train" and aug_cfg.get("random_erasing", {}).get("enabled"):
			re_cfg = aug_cfg.get("random_erasing", {})
			ops.append(
				transforms.RandomErasing(
					p=re_cfg.get("probability", 0.2),
					scale=tuple(re_cfg.get("scale", [0.02, 0.15])),
					value="random",
				)
			)

		return transforms.Compose(ops)

	def _validate_config(self):
		if self.config.batch_size <= 0:
			raise ValueError("batch_size must be > 0")
		if self.config.num_epochs <= 0:
			raise ValueError("num_epochs must be > 0")
		if self.config.learning_rate <= 0:
			raise ValueError("learning_rate must be > 0")
		if len(self.config.image_size) != 2:
			raise ValueError("image_size must be a tuple of (H, W)")
		if not self.config.pretrained_model_name:
			raise ValueError("pretrained_model_name must be set")

	@staticmethod
	def _load_split_manifest(split_dir: str) -> pd.DataFrame:
		manifest_path = Path(split_dir) / "manifest.csv"
		if not manifest_path.exists():
			raise FileNotFoundError(f"Manifest not found: {manifest_path}")
		df = pd.read_csv(manifest_path)
		if "image_path" not in df.columns:
			raise ValueError(f"manifest.csv missing image_path column in {manifest_path}")
		label_col = "dx" if "dx" in df.columns else "label"
		if label_col not in df.columns:
			raise ValueError(f"manifest.csv missing label column in {manifest_path}")
		df = df[["image_path", label_col]].rename(columns={label_col: "label"})
		df["label"] = df["label"].astype(str).str.strip().str.lower()
		df["image_path"] = df["image_path"].astype(str)
		return df

	def _prepare_datasets(self, cfg: Dict):
		train_df = self._load_split_manifest(self.data_artifact.train_dir)
		val_df = self._load_split_manifest(self.data_artifact.val_dir)
		test_df = self._load_split_manifest(self.data_artifact.test_dir)

		class_labels = cfg.get("class_labels") or sorted(train_df["label"].unique().tolist())
		label_to_index = {label: idx for idx, label in enumerate(class_labels)}
		index_to_label = {idx: label for label, idx in label_to_index.items()}

		self.config.num_classes = len(class_labels)

		train_ds = HAM10000Dataset(train_df, label_to_index, self._build_transforms("train", cfg))
		val_ds = HAM10000Dataset(val_df, label_to_index, self._build_transforms("val", cfg))
		test_ds = HAM10000Dataset(test_df, label_to_index, self._build_transforms("test", cfg))

		return train_df, val_df, test_df, train_ds, val_ds, test_ds, class_labels, label_to_index, index_to_label

	@staticmethod
	def _compute_class_weights(labels: List[int], num_classes: int) -> torch.Tensor:
		counts = torch.zeros(num_classes, dtype=torch.float)
		for label in labels:
			counts[label] += 1
		counts = torch.clamp(counts, min=1.0)
		weights = counts.sum() / counts
		return weights / weights.sum() * num_classes

	def _build_dataloaders(
		self,
		train_df: pd.DataFrame,
		val_df: pd.DataFrame,
		test_df: pd.DataFrame,
		train_ds: Dataset,
		val_ds: Dataset,
		test_ds: Dataset,
		label_to_index: Dict[str, int],
	) -> Tuple[DataLoader, DataLoader, DataLoader, Optional[torch.Tensor]]:
		train_labels = [label_to_index[lbl] for lbl in train_df["label"].tolist()]
		class_weights = None

		if self.config.use_class_weights:
			class_weights = self._compute_class_weights(train_labels, self.config.num_classes).to(self.device)

		sampler = None
		if self.config.use_weighted_sampler:
			weights = self._compute_class_weights(train_labels, self.config.num_classes)
			sample_weights = [float(weights[label]) for label in train_labels]
			sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

		train_loader = DataLoader(
			train_ds,
			batch_size=self.config.batch_size,
			shuffle=sampler is None,
			sampler=sampler,
			num_workers=self.config.num_workers,
			pin_memory=self.config.pin_memory,
		)
		val_loader = DataLoader(
			val_ds,
			batch_size=self.config.batch_size,
			shuffle=False,
			num_workers=self.config.num_workers,
			pin_memory=self.config.pin_memory,
		)
		test_loader = DataLoader(
			test_ds,
			batch_size=self.config.batch_size,
			shuffle=False,
			num_workers=self.config.num_workers,
			pin_memory=self.config.pin_memory,
		)
		return train_loader, val_loader, test_loader, class_weights

	def _build_model(self) -> nn.Module:
		model = ViTForImageClassification.from_pretrained(
			self.config.pretrained_model_name,
			num_labels=self.config.num_classes,
			ignore_mismatched_sizes=True,
		)
		return model.to(self.device)

	@staticmethod
	def _unpack_batch(batch):
		if isinstance(batch, (list, tuple)) and len(batch) == 3:
			images, targets, indices = batch
			return images, targets, indices
		images, targets = batch
		return images, targets, None

	def _build_scheduler(self, optimizer: torch.optim.Optimizer):
		if self.config.scheduler == "step":
			return torch.optim.lr_scheduler.StepLR(
				optimizer,
				step_size=self.config.step_size,
				gamma=self.config.step_gamma,
			)

		def lr_lambda(epoch: int) -> float:
			if epoch < self.config.warmup_epochs:
				return float(epoch + 1) / float(max(1, self.config.warmup_epochs))
			progress = float(epoch - self.config.warmup_epochs) / float(max(1, self.config.num_epochs - self.config.warmup_epochs))
			return 0.5 * (1.0 + math.cos(math.pi * progress))

		return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

	@staticmethod
	def _update_metrics(outputs: torch.Tensor, targets: torch.Tensor, num_classes: int, tracker: Dict):
		preds = outputs.argmax(dim=1)
		tracker["correct"] += int((preds == targets).sum().item())
		tracker["total"] += int(targets.numel())

		for c in range(num_classes):
			class_mask = targets == c
			tracker["class_total"][c] += int(class_mask.sum().item())
			tracker["class_correct"][c] += int((preds[class_mask] == c).sum().item())

	@staticmethod
	def _finalize_metrics(tracker: Dict) -> Dict[str, float]:
		accuracy = tracker["correct"] / max(1, tracker["total"])
		recalls = []
		for total, correct in zip(tracker["class_total"], tracker["class_correct"]):
			recalls.append(correct / max(1, total))
		macro_recall = sum(recalls) / max(1, len(recalls))
		return {
			"accuracy": accuracy,
			"macro_recall": macro_recall,
		}

	def _train_one_epoch(
		self,
		model: nn.Module,
		loader: DataLoader,
		criterion: nn.Module,
		optimizer: torch.optim.Optimizer,
		scaler: Optional[GradScaler],
		epoch: int,
	) -> Dict[str, float]:
		model.train()
		tracker = {
			"correct": 0,
			"total": 0,
			"class_total": [0 for _ in range(self.config.num_classes)],
			"class_correct": [0 for _ in range(self.config.num_classes)],
		}
		running_loss = 0.0

		for step, batch in enumerate(loader, start=1):
			images, targets, _ = self._unpack_batch(batch)
			images = images.to(self.device, non_blocking=True)
			targets = targets.to(self.device, non_blocking=True)

			optimizer.zero_grad(set_to_none=True)

			if scaler is not None:
				with autocast():
					outputs = model(images)
					logits = outputs.logits if hasattr(outputs, "logits") else outputs
					loss = criterion(logits, targets)
				scaler.scale(loss).backward()
				if self.config.gradient_clip_norm > 0:
					scaler.unscale_(optimizer)
					nn.utils.clip_grad_norm_(model.parameters(), self.config.gradient_clip_norm)
				scaler.step(optimizer)
				scaler.update()
			else:
				outputs = model(images)
				logits = outputs.logits if hasattr(outputs, "logits") else outputs
				loss = criterion(logits, targets)
				loss.backward()
				if self.config.gradient_clip_norm > 0:
					nn.utils.clip_grad_norm_(model.parameters(), self.config.gradient_clip_norm)
				optimizer.step()

			running_loss += float(loss.item())
			self._update_metrics(logits.detach(), targets.detach(), self.config.num_classes, tracker)

			if step % self.config.log_every_n_steps == 0:
				logger.info(
					"train_step",
					epoch=epoch,
					step=step,
					loss=running_loss / step,
				)

		metrics = self._finalize_metrics(tracker)
		metrics["loss"] = running_loss / max(1, len(loader))
		return metrics

	@torch.no_grad()
	def _evaluate(self, model: nn.Module, loader: DataLoader, criterion: nn.Module) -> Dict[str, float]:
		model.eval()
		tracker = {
			"correct": 0,
			"total": 0,
			"class_total": [0 for _ in range(self.config.num_classes)],
			"class_correct": [0 for _ in range(self.config.num_classes)],
		}
		running_loss = 0.0

		for batch in loader:
			images, targets, _ = self._unpack_batch(batch)
			images = images.to(self.device, non_blocking=True)
			targets = targets.to(self.device, non_blocking=True)
			outputs = model(images)
			logits = outputs.logits if hasattr(outputs, "logits") else outputs
			loss = criterion(logits, targets)
			running_loss += float(loss.item())
			self._update_metrics(logits, targets, self.config.num_classes, tracker)

		metrics = self._finalize_metrics(tracker)
		metrics["loss"] = running_loss / max(1, len(loader))
		return metrics

	def _save_checkpoint(
		self,
		model: nn.Module,
		optimizer: torch.optim.Optimizer,
		scheduler,
		scaler: Optional[GradScaler],
		epoch: int,
		best_score: float,
	):
		payload = {
			"epoch": epoch,
			"model_state": model.state_dict(),
			"optimizer_state": optimizer.state_dict(),
			"scheduler_state": scheduler.state_dict() if scheduler else None,
			"scaler_state": scaler.state_dict() if scaler else None,
			"best_score": best_score,
		}
		torch.save(payload, self.checkpoint_path)
		torch.save(model.state_dict(), self.last_model_path)

	def _load_checkpoint(self, model: nn.Module, optimizer: torch.optim.Optimizer, scheduler, scaler: Optional[GradScaler]):
		if not self.checkpoint_path.exists():
			return 0, -1.0
		payload = torch.load(self.checkpoint_path, map_location=self.device)
		model.load_state_dict(payload.get("model_state", {}))
		optimizer.load_state_dict(payload.get("optimizer_state", {}))
		if scheduler and payload.get("scheduler_state"):
			scheduler.load_state_dict(payload.get("scheduler_state"))
		if scaler and payload.get("scaler_state"):
			scaler.load_state_dict(payload.get("scaler_state"))
		return int(payload.get("epoch", 0)) + 1, float(payload.get("best_score", -1.0))

	@torch.no_grad()
	def _collect_predictions(self, model: nn.Module, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
		model.eval()
		all_targets: List[int] = []
		all_preds: List[int] = []
		all_probs: List[float] = []
		all_indices: List[int] = []

		for batch in loader:
			images, targets, indices = self._unpack_batch(batch)
			images = images.to(self.device, non_blocking=True)
			outputs = model(images)
			logits = outputs.logits if hasattr(outputs, "logits") else outputs
			probs = torch.softmax(logits, dim=1)
			preds = probs.argmax(dim=1)

			all_targets.extend(targets.cpu().numpy().tolist())
			all_preds.extend(preds.cpu().numpy().tolist())
			all_probs.extend(probs.max(dim=1).values.cpu().numpy().tolist())
			if indices is not None:
				all_indices.extend(indices.cpu().numpy().tolist())
			else:
				all_indices.extend(range(len(all_indices), len(all_indices) + preds.numel()))

		return (
			np.array(all_targets, dtype=np.int64),
			np.array(all_preds, dtype=np.int64),
			np.array(all_probs, dtype=np.float32),
			np.array(all_indices, dtype=np.int64),
		)

	@trace_function("run_model_training", attributes={"component": "model_trainer"})
	def initiate_model_trainer(self) -> ModelTrainerArtifact:
		self._validate_config()
		self._set_seed()

		transforms_cfg = self._load_transforms_config()
		(
			train_df,
			val_df,
			test_df,
			train_ds,
			val_ds,
			test_ds,
			class_labels,
			label_to_index,
			index_to_label,
		) = self._prepare_datasets(transforms_cfg)

		train_loader, val_loader, test_loader, class_weights = self._build_dataloaders(
			train_df,
			val_df,
			test_df,
			train_ds,
			val_ds,
			test_ds,
			label_to_index,
		)

		model = self._build_model()
		criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=self.config.label_smoothing)
		optimizer = torch.optim.AdamW(
			model.parameters(),
			lr=self.config.learning_rate,
			weight_decay=self.config.weight_decay,
		)
		scheduler = self._build_scheduler(optimizer)
		scaler = GradScaler() if self.config.amp_enabled and self.device.type == "cuda" else None

		start_epoch, best_score = self._load_checkpoint(model, optimizer, scheduler, scaler)
		logger.info(
			"training_start",
			start_epoch=start_epoch,
			num_epochs=self.config.num_epochs,
			device=str(self.device),
			classes=class_labels,
		)

		mlflow = None
		mlflow_run = None
		trainer_run_id = None
		logged_model_artifact_path = None
		try:
			if self.config.enable_mlflow:
				mlflow = setup_mlflow(
					tracking_uri=self.config.mlflow_tracking_uri,
					experiment_name=self.config.mlflow_experiment_name,
					tags=self.config.mlflow_tags,
				)
				if mlflow is not None:
					mlflow_run = mlflow.start_run(run_name=self.config.mlflow_run_name)
					trainer_run_id = mlflow_run.info.run_id
					log_params(
						mlflow,
						{
							"model_name": self.config.model_name,
							"pretrained": self.config.pretrained,
							"image_size": self.config.image_size,
							"num_classes": self.config.num_classes,
							"batch_size": self.config.batch_size,
							"num_epochs": self.config.num_epochs,
							"learning_rate": self.config.learning_rate,
							"weight_decay": self.config.weight_decay,
							"warmup_epochs": self.config.warmup_epochs,
							"scheduler": self.config.scheduler,
							"step_size": self.config.step_size,
							"step_gamma": self.config.step_gamma,
							"label_smoothing": self.config.label_smoothing,
							"seed": self.config.seed,
							"amp_enabled": self.config.amp_enabled,
							"gradient_clip_norm": self.config.gradient_clip_norm,
							"early_stopping_patience": self.config.early_stopping_patience,
							"use_weighted_sampler": self.config.use_weighted_sampler,
							"use_class_weights": self.config.use_class_weights,
						},
					)

			history: Dict[str, List[Dict[str, float]]] = {
				"train": [],
				"val": [],
			}
			epochs_no_improve = 0

			for epoch in range(start_epoch, self.config.num_epochs):
				train_metrics = self._train_one_epoch(model, train_loader, criterion, optimizer, scaler, epoch)
				val_metrics = self._evaluate(model, val_loader, criterion)
				scheduler.step()

				history["train"].append(train_metrics)
				history["val"].append(val_metrics)

				logger.info(
					"epoch_end",
					epoch=epoch,
					train=train_metrics,
					val=val_metrics,
					lr=optimizer.param_groups[0]["lr"],
				)

				if mlflow is not None:
					log_metrics(
						mlflow,
						{
							"train_loss": train_metrics["loss"],
							"train_accuracy": train_metrics["accuracy"],
							"train_macro_recall": train_metrics["macro_recall"],
							"val_loss": val_metrics["loss"],
							"val_accuracy": val_metrics["accuracy"],
							"val_macro_recall": val_metrics["macro_recall"],
							"lr": optimizer.param_groups[0]["lr"],
						},
						step=epoch,
					)

				score = val_metrics.get("macro_recall", 0.0)
				if score > best_score:
					best_score = score
					epochs_no_improve = 0
					torch.save(model.state_dict(), self.best_model_path)
				else:
					epochs_no_improve += 1

				self._save_checkpoint(model, optimizer, scheduler, scaler, epoch, best_score)

				if epochs_no_improve >= self.config.early_stopping_patience:
					logger.info("early_stopping", epoch=epoch, best_score=best_score)
					break

			if self.best_model_path.exists():
				model.load_state_dict(torch.load(self.best_model_path, map_location=self.device))
			test_metrics = self._evaluate(model, test_loader, criterion)
			labels, preds, probs, indices = self._collect_predictions(model, test_loader)
			macro_precision = precision_score(labels, preds, average="macro", zero_division=0)
			macro_recall = recall_score(labels, preds, average="macro", zero_division=0)
			macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
			cm = confusion_matrix(labels, preds, labels=list(range(self.config.num_classes)))
			per_class = classification_report(
				labels,
				preds,
				target_names=class_labels,
				output_dict=True,
				zero_division=0,
			)

			per_class_path = self.root_dir / "per_class_metrics.json"
			confusion_matrix_path = self.root_dir / "confusion_matrix.json"
			predictions_path = self.root_dir / "test_predictions.csv"
			class_mapping_path = self.root_dir / "class_mapping.json"
			inference_metadata_path = self.root_dir / "inference_metadata.json"

			with per_class_path.open("w", encoding="utf-8") as f:
				json.dump(per_class, f, indent=2)
			with confusion_matrix_path.open("w", encoding="utf-8") as f:
				json.dump(cm.tolist(), f, indent=2)

			pred_df = test_df.copy()
			pred_df = pred_df.iloc[indices].reset_index(drop=True)
			pred_df["true_index"] = labels
			pred_df["pred_index"] = preds
			pred_df["true_label"] = [index_to_label[idx] for idx in labels]
			pred_df["pred_label"] = [index_to_label[idx] for idx in preds]
			pred_df["pred_confidence"] = probs
			pred_df.to_csv(predictions_path, index=False)

			with class_mapping_path.open("w", encoding="utf-8") as f:
				json.dump({"label_to_index": label_to_index, "index_to_label": index_to_label}, f, indent=2)
			with inference_metadata_path.open("w", encoding="utf-8") as f:
				json.dump(
					{
						"model_name": self.config.model_name,
						"num_classes": self.config.num_classes,
						"image_size": list(self.config.image_size),
						"normalization": transforms_cfg.get("normalization", {}),
						"class_labels": class_labels,
					},
					f,
					indent=2,
				)

			metrics_payload = {
				"best_score": best_score,
				"test": test_metrics,
				"class_labels": class_labels,
				"macro_precision": macro_precision,
				"macro_recall": macro_recall,
				"macro_f1": macro_f1,
			}

			with self.metrics_path.open("w", encoding="utf-8") as f:
				json.dump(metrics_payload, f, indent=2)

			with self.history_path.open("w", encoding="utf-8") as f:
				json.dump(history, f, indent=2)

			if mlflow is not None:
				log_metrics(
					mlflow,
					{
						"test_loss": test_metrics["loss"],
						"test_accuracy": test_metrics["accuracy"],
						"test_macro_recall": test_metrics["macro_recall"],
						"test_macro_precision": macro_precision,
						"test_macro_f1": macro_f1,
						"best_score": best_score,
					},
				)
				log_artifacts(
					mlflow,
					[
						str(self.metrics_path),
						str(self.history_path),
						str(self.best_model_path),
						str(self.last_model_path),
						str(self.checkpoint_path),
						str(per_class_path),
						str(confusion_matrix_path),
						str(predictions_path),
						str(class_mapping_path),
						str(inference_metadata_path),
					],
				)
				if self.config.mlflow_log_models:
					try:
						from mlflow.models.signature import infer_signature  # type: ignore
					except Exception:
						infer_signature = None
					try:
						sample_images, _, _ = next(iter(val_loader))
						sample_images = sample_images.to(self.device)
						with torch.no_grad():
							sample_outputs = model(sample_images)
							sample_logits = sample_outputs.logits if hasattr(sample_outputs, "logits") else sample_outputs
							signature = (
								infer_signature(
									sample_images.cpu().numpy(),
									sample_logits.cpu().numpy(),
								)
								if infer_signature is not None
								else None
							)
						mlflow.pytorch.log_model(
							model,
							"model",
							signature=signature,
							registered_model_name=self.config.model_name,
						)
						logged_model_artifact_path = "model"
					except Exception as exc:  # noqa: BLE001
						logger.warning("mlflow_log_model_failed", error=str(exc))
		except Exception:
			logger.exception("training_failed")
			raise
		finally:
			if mlflow is not None and mlflow_run is not None:
				mlflow.end_run()

		logger.info(
			"training_complete",
			best_model=str(self.best_model_path),
			last_model=str(self.last_model_path),
			metrics=str(self.metrics_path),
		)

		if trainer_run_id and logged_model_artifact_path:
			run_info_path = self.root_dir / "mlflow_run.json"
			with run_info_path.open("w", encoding="utf-8") as f:
				json.dump(
					{
						"trainer_run_id": trainer_run_id,
						"logged_model_artifact_path": logged_model_artifact_path,
					},
					f,
					indent=2,
				)

		return ModelTrainerArtifact(
			best_model_path=str(self.best_model_path),
			last_model_path=str(self.last_model_path),
			metrics_path=str(self.metrics_path),
			history_path=str(self.history_path),
			trainer_run_id=trainer_run_id,
			logged_model_artifact_path=logged_model_artifact_path,
			message="HAM10000 ViT training completed.",
		)
