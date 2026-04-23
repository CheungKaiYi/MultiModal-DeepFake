import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import ruamel_yaml as yaml
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torchvision import transforms
from transformers import BertTokenizerFast

sys.path.append(str(Path(__file__).resolve().parents[1]))

from dataset.dataset import DGM4_Dataset
from models.HAMMER import HAMMER


def text_input_adjust(text_input, fake_word_pos, device):
    input_ids_remove_sep = [x[:-1] for x in text_input.input_ids]
    max_len = max([len(x) for x in text_input.input_ids]) - 1
    input_ids_remove_sep_pad = [x + [0] * (max_len - len(x)) for x in input_ids_remove_sep]
    text_input.input_ids = torch.LongTensor(input_ids_remove_sep_pad).to(device)

    attention_mask_remove_sep = [x[:-1] for x in text_input.attention_mask]
    attention_mask_remove_sep_pad = [x + [0] * (max_len - len(x)) for x in attention_mask_remove_sep]
    text_input.attention_mask = torch.LongTensor(attention_mask_remove_sep_pad).to(device)

    fake_token_pos_batch = []
    for i in range(len(fake_word_pos)):
        fake_token_pos = []
        fake_word_pos_decimal = np.where(fake_word_pos[i].numpy() == 1)[0].tolist()
        subword_idx = text_input.word_ids(i)
        subword_idx_rm_cls_sep = subword_idx[1:-1]
        subword_idx_rm_cls_sep_array = np.array(subword_idx_rm_cls_sep)
        for token_idx in fake_word_pos_decimal:
            fake_token_pos.extend(np.where(subword_idx_rm_cls_sep_array == token_idx)[0].tolist())
        fake_token_pos_batch.append(fake_token_pos)

    return text_input, fake_token_pos_batch


def load_last_metrics(log_txt_path):
    lines = Path(log_txt_path).read_text(encoding="utf-8").strip().splitlines()
    metric_line = next((line for line in reversed(lines) if line.startswith("{") and "val_AUC_cls" in line), None)
    training_time_line = next((line for line in reversed(lines) if "Training time:" in line), "")
    if metric_line is None:
        raise RuntimeError(f"未在 {log_txt_path} 中找到指标行")
    metrics = json.loads(metric_line)
    training_time = ""
    match = re.search(r"Training time:\s*([0-9:]+)", training_time_line)
    if match:
        training_time = match.group(1)
    return metrics, training_time


def run_inference_benchmark(config_path, checkpoint_path, num_samples, batch_size, device):
    config = yaml.load(open(config_path, "r"), Loader=yaml.Loader)
    normalize = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    transform = transforms.Compose([
        transforms.Resize((config["image_res"], config["image_res"])),
        transforms.ToTensor(),
        normalize,
    ])
    dataset = DGM4_Dataset(config=config, ann_file=config["val_file"], transform=transform, max_words=config["max_words"], is_train=False)
    num_samples = min(num_samples, len(dataset))
    subset = torch.utils.data.Subset(dataset, list(range(num_samples)))
    loader = torch.utils.data.DataLoader(subset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    model = HAMMER(
        args=type("Args", (), {"token_momentum": False})(),
        config=config,
        text_encoder="bert-base-uncased",
        tokenizer=tokenizer,
        init_deit=False,
        use_text_pretrained=False,
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = checkpoint["model"] if isinstance(checkpoint, dict) and "model" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model = model.to(device)
    model.eval()

    y_true = []
    y_score = []
    total_samples = 0
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device=device)

    start = time.perf_counter()
    with torch.no_grad():
        for image, label, text, fake_image_box, fake_word_pos, _, _ in loader:
            image = image.to(device, non_blocking=True)
            fake_image_box = fake_image_box.to(device, non_blocking=True)
            text_input = tokenizer(
                list(text),
                max_length=128,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_token_type_ids=False,
            )
            text_input, fake_token_pos = text_input_adjust(text_input, fake_word_pos, device)
            logits_real_fake, _, _, _ = model(image, label, text_input, fake_image_box, fake_token_pos, alpha=0, is_train=False)
            prob_fake = torch.softmax(logits_real_fake, dim=-1)[:, 1].detach().cpu().numpy().tolist()
            y_score.extend(prob_fake)
            y_true.extend([0 if lab == "orig" else 1 for lab in label])
            total_samples += len(label)
    elapsed = time.perf_counter() - start
    y_pred = [1 if p >= 0.5 else 0 for p in y_score]
    acc = accuracy_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_score)
    avg_infer_ms = (elapsed / max(total_samples, 1)) * 1000
    throughput = total_samples / max(elapsed, 1e-9)
    peak_vram_mb = 0.0
    if device.type == "cuda":
        peak_vram_mb = torch.cuda.max_memory_allocated(device=device) / 1024 / 1024

    return {
        "num_samples": total_samples,
        "batch_size": batch_size,
        "inference_total_sec": round(elapsed, 4),
        "inference_avg_ms": round(avg_infer_ms, 4),
        "throughput_samples_per_sec": round(throughput, 4),
        "inference_acc": round(acc * 100, 4),
        "inference_auc": round(auc * 100, 4),
        "inference_peak_vram_mb": round(peak_vram_mb, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--current_log", required=True)
    parser.add_argument("--baseline_log", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--num_samples", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    current_metrics, current_train_time = load_last_metrics(args.current_log)
    baseline_metrics, baseline_train_time = load_last_metrics(args.baseline_log)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    infer_metrics = run_inference_benchmark(args.config, args.checkpoint, args.num_samples, args.batch_size, device)

    summary = {
        "baseline": {
            "source": args.baseline_log,
            "val_ACC_cls": float(baseline_metrics["val_ACC_cls"]),
            "val_AUC_cls": float(baseline_metrics["val_AUC_cls"]),
            "training_time": baseline_train_time,
        },
        "current": {
            "source": args.current_log,
            "val_ACC_cls": float(current_metrics["val_ACC_cls"]),
            "val_AUC_cls": float(current_metrics["val_AUC_cls"]),
            "training_time": current_train_time,
            "train_loss": float(current_metrics["train_loss"]),
        },
        "inference": infer_metrics,
    }

    acc_delta = summary["current"]["val_ACC_cls"] - summary["baseline"]["val_ACC_cls"]
    auc_delta = summary["current"]["val_AUC_cls"] - summary["baseline"]["val_AUC_cls"]
    summary["comparison"] = {
        "acc_delta": round(acc_delta, 4),
        "auc_delta": round(auc_delta, 4),
    }

    json_path = output_dir / "metrics_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    table_md = output_dir / "metrics_tables.md"
    table_md.write_text(
        "\n".join(
            [
                "# 训练与推理指标汇总",
                "",
                "## ACC/AUC 对比",
                "",
                "| 模型 | Val ACC (%) | Val AUC (%) | 训练时长 |",
                "|---|---:|---:|---|",
                f"| 原始DGM4轻量基线(loglite_v1_fixed) | {summary['baseline']['val_ACC_cls']:.4f} | {summary['baseline']['val_AUC_cls']:.4f} | {summary['baseline']['training_time']} |",
                f"| 本次简化模型(stage2_lite1000) | {summary['current']['val_ACC_cls']:.4f} | {summary['current']['val_AUC_cls']:.4f} | {summary['current']['training_time']} |",
                f"| 差值(本次-基线) | {summary['comparison']['acc_delta']:+.4f} | {summary['comparison']['auc_delta']:+.4f} | - |",
                "",
                "## 推理效率与显存",
                "",
                "| 指标 | 数值 |",
                "|---|---:|",
                f"| 推理样本数 | {infer_metrics['num_samples']} |",
                f"| Batch Size | {infer_metrics['batch_size']} |",
                f"| 平均单样本推理耗时(ms) | {infer_metrics['inference_avg_ms']:.4f} |",
                f"| 推理吞吐(samples/s) | {infer_metrics['throughput_samples_per_sec']:.4f} |",
                f"| 推理ACC(%) | {infer_metrics['inference_acc']:.4f} |",
                f"| 推理AUC(%) | {infer_metrics['inference_auc']:.4f} |",
                f"| 推理峰值显存(MB) | {infer_metrics['inference_peak_vram_mb']:.2f} |",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(f"saved: {json_path}")
    print(f"saved: {table_md}")


if __name__ == "__main__":
    main()
