import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch


def read_last_metric_line(log_txt_path: Path) -> Tuple[Dict[str, Any], str]:
    lines = log_txt_path.read_text(encoding="utf-8").strip().splitlines()
    metric_line = next((line for line in reversed(lines) if line.startswith("{") and "val_AUC_cls" in line), None)
    if metric_line is None:
        raise RuntimeError(f"未在日志中找到指标行: {log_txt_path}")
    metrics = json.loads(metric_line)
    time_line = next((line for line in reversed(lines) if "Training time:" in line), "")
    match = re.search(r"Training time:\s*([0-9:]+)", time_line)
    train_time = match.group(1) if match else ""
    return metrics, train_time


def to_float(metrics: Dict[str, Any], key: str) -> Optional[float]:
    v = metrics.get(key)
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, str):
        if v.lower() == "nan":
            return None
        return float(v)
    return None


def count_params_from_ckpt(ckpt_path: Path) -> Dict[str, int]:
    obj = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = obj["model"] if isinstance(obj, dict) and "model" in obj else obj
    total = 0
    for v in state_dict.values():
        if hasattr(v, "numel"):
            total += int(v.numel())
    return {"total_params": total}


def read_infer_latency_ms(summary_json_path: Optional[Path]) -> Optional[float]:
    if summary_json_path is None:
        return None
    if not summary_json_path.exists():
        return None
    data = json.loads(summary_json_path.read_text(encoding="utf-8"))
    infer = data.get("inference", {})
    v = infer.get("inference_avg_ms")
    if v is None:
        return None
    return float(v)


def pct_change(current: Optional[float], baseline: Optional[float]) -> Optional[float]:
    if current is None or baseline is None:
        return None
    if baseline == 0:
        return None
    return (current - baseline) / baseline * 100.0


def build_metric_pack(metrics: Dict[str, Any], train_time: str) -> Dict[str, Any]:
    keys = [
        "train_loss",
        "train_loss_MAC",
        "train_loss_BIC",
        "train_loss_bbox",
        "train_loss_giou",
        "train_loss_TMG",
        "train_loss_MLC",
        "val_ACC_cls",
        "val_AUC_cls",
        "val_IOU_score",
        "val_ACC_tok",
        "val_EER_cls",
    ]
    out: Dict[str, Any] = {"training_time": train_time}
    for k in keys:
        out[k] = to_float(metrics, k)
    return out


def classify_fit_state(
    baseline: Dict[str, Any],
    current: Dict[str, Any],
    max_auc_drop: float,
    max_acc_drop: float,
) -> Tuple[str, str]:
    auc_delta = (current["val_AUC_cls"] or 0.0) - (baseline["val_AUC_cls"] or 0.0)
    acc_delta = (current["val_ACC_cls"] or 0.0) - (baseline["val_ACC_cls"] or 0.0)
    train_loss_delta = None
    if baseline["train_loss"] is not None and current["train_loss"] is not None:
        train_loss_delta = current["train_loss"] - baseline["train_loss"]

    if auc_delta > 0 and acc_delta >= 0:
        return "剪枝有效（去冗余）", "验证集AUC/ACC未下降，剪枝后泛化未受损"
    if auc_delta < -max_auc_drop and acc_delta < -max_acc_drop:
        if train_loss_delta is not None and train_loss_delta > 0:
            return "容量不足（过剪导致欠拟合）", "训练损失上升且验证AUC/ACC同步下降"
        return "正常容量衰减", "验证AUC/ACC同步下降，需结合参数收益判断是否可接受"
    if auc_delta < 0 <= acc_delta:
        return "排序能力下降（可能过剪关键交互层）", "ACC上升但AUC下降，常见于排序能力受损"
    return "正常容量衰减", "指标变化处于可调优区间"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline_log", required=True)
    parser.add_argument("--current_log", required=True)
    parser.add_argument("--baseline_ckpt", required=True)
    parser.add_argument("--current_ckpt", required=True)
    parser.add_argument("--baseline_metrics_summary", default="")
    parser.add_argument("--current_metrics_summary", default="")
    parser.add_argument("--baseline_flops_g", type=float, default=None)
    parser.add_argument("--current_flops_g", type=float, default=None)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--min_param_reduction_pct", type=float, default=10.0)
    parser.add_argument("--min_latency_improve_pct", type=float, default=5.0)
    parser.add_argument("--max_auc_drop", type=float, default=2.0)
    parser.add_argument("--max_acc_drop", type=float, default=2.0)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    baseline_log = Path(args.baseline_log)
    current_log = Path(args.current_log)
    baseline_ckpt = Path(args.baseline_ckpt)
    current_ckpt = Path(args.current_ckpt)
    baseline_summary = Path(args.baseline_metrics_summary) if args.baseline_metrics_summary else None
    current_summary = Path(args.current_metrics_summary) if args.current_metrics_summary else None

    baseline_metrics_raw, baseline_time = read_last_metric_line(baseline_log)
    current_metrics_raw, current_time = read_last_metric_line(current_log)
    baseline_metrics = build_metric_pack(baseline_metrics_raw, baseline_time)
    current_metrics = build_metric_pack(current_metrics_raw, current_time)

    baseline_params = count_params_from_ckpt(baseline_ckpt)["total_params"]
    current_params = count_params_from_ckpt(current_ckpt)["total_params"]

    param_reduction_pct = pct_change(current_params, baseline_params)
    param_reduction_pct = -param_reduction_pct if param_reduction_pct is not None else None

    baseline_latency = read_infer_latency_ms(baseline_summary)
    current_latency = read_infer_latency_ms(current_summary)
    latency_improve_pct = None
    if baseline_latency is not None and current_latency is not None:
        latency_improve_pct = (baseline_latency - current_latency) / baseline_latency * 100.0

    flops_reduction_pct = None
    if args.baseline_flops_g is not None and args.current_flops_g is not None and args.baseline_flops_g > 0:
        flops_reduction_pct = (args.baseline_flops_g - args.current_flops_g) / args.baseline_flops_g * 100.0

    deltas = {
        "train_loss_delta": None if baseline_metrics["train_loss"] is None or current_metrics["train_loss"] is None else current_metrics["train_loss"] - baseline_metrics["train_loss"],
        "train_loss_MAC_delta": None if baseline_metrics["train_loss_MAC"] is None or current_metrics["train_loss_MAC"] is None else current_metrics["train_loss_MAC"] - baseline_metrics["train_loss_MAC"],
        "val_ACC_cls_delta": None if baseline_metrics["val_ACC_cls"] is None or current_metrics["val_ACC_cls"] is None else current_metrics["val_ACC_cls"] - baseline_metrics["val_ACC_cls"],
        "val_AUC_cls_delta": None if baseline_metrics["val_AUC_cls"] is None or current_metrics["val_AUC_cls"] is None else current_metrics["val_AUC_cls"] - baseline_metrics["val_AUC_cls"],
        "val_IOU_score_delta": None if baseline_metrics["val_IOU_score"] is None or current_metrics["val_IOU_score"] is None else current_metrics["val_IOU_score"] - baseline_metrics["val_IOU_score"],
    }

    fit_state, fit_reason = classify_fit_state(
        baseline=baseline_metrics,
        current=current_metrics,
        max_auc_drop=args.max_auc_drop,
        max_acc_drop=args.max_acc_drop,
    )

    prune_effective = True
    reasons = []
    if param_reduction_pct is None:
        prune_effective = False
        reasons.append("无法计算参数压缩比例")
    elif param_reduction_pct < args.min_param_reduction_pct:
        prune_effective = False
        reasons.append(f"参数压缩仅 {param_reduction_pct:.4f}%")
    if latency_improve_pct is not None and latency_improve_pct < args.min_latency_improve_pct:
        prune_effective = False
        reasons.append(f"延迟改善仅 {latency_improve_pct:.4f}%")
    if flops_reduction_pct is not None and param_reduction_pct is not None:
        if flops_reduction_pct < param_reduction_pct * 0.5:
            prune_effective = False
            reasons.append("FLOPs下降与参数下降不匹配")

    final_fit_state = fit_state
    final_fit_reason = fit_reason
    if param_reduction_pct is not None and param_reduction_pct < args.min_param_reduction_pct:
        final_fit_state = "剪枝未生效（结构未实质压缩）"
        final_fit_reason = "参数量未达到最小压缩门限，需先验证剪枝是否真正落盘并参与训练"

    acceptance = {
        "pruning_effective": prune_effective,
        "fit_state": final_fit_state,
        "fit_reason": final_fit_reason,
        "risk_flags": reasons,
        "capacity_insufficient": fit_state == "容量不足（过剪导致欠拟合）",
        "possible_overfit": fit_state == "正常容量衰减" and (deltas["val_AUC_cls_delta"] or 0) < 0 and (deltas["train_loss_delta"] or 0) < 0,
    }

    report = {
        "baseline": {
            "log": str(baseline_log),
            "checkpoint": str(baseline_ckpt),
            "metrics": baseline_metrics,
            "params": baseline_params,
            "latency_ms": baseline_latency,
            "flops_g": args.baseline_flops_g,
        },
        "current": {
            "log": str(current_log),
            "checkpoint": str(current_ckpt),
            "metrics": current_metrics,
            "params": current_params,
            "latency_ms": current_latency,
            "flops_g": args.current_flops_g,
        },
        "comparison": {
            "param_reduction_pct": param_reduction_pct,
            "latency_improve_pct": latency_improve_pct,
            "flops_reduction_pct": flops_reduction_pct,
            "deltas": deltas,
        },
        "acceptance": acceptance,
    }

    out_json = output_dir / "pruning_acceptance_report.json"
    out_md = output_dir / "pruning_acceptance_report.md"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    def fmt(v: Optional[float], nd: int = 4) -> str:
        if v is None:
            return "N/A"
        return f"{v:.{nd}f}"

    md_lines = [
        "# 结构化剪枝自动验收报告",
        "",
        "## 核心结论",
        "",
        f"- 剪枝是否生效: {'是' if acceptance['pruning_effective'] else '否'}",
        f"- 拟合状态: {acceptance['fit_state']}",
        f"- 判定依据: {acceptance['fit_reason']}",
        "",
        "## 参数/FLOPs/延迟对比",
        "",
        "| 指标 | 基线 | 当前 | 变化 |",
        "|---|---:|---:|---:|",
        f"| 参数量 | {baseline_params} | {current_params} | {fmt(param_reduction_pct)}% 压缩 |",
        f"| FLOPs(G) | {fmt(args.baseline_flops_g)} | {fmt(args.current_flops_g)} | {fmt(flops_reduction_pct)}% 下降 |",
        f"| 推理延迟(ms) | {fmt(baseline_latency)} | {fmt(current_latency)} | {fmt(latency_improve_pct)}% 改善 |",
        "",
        "## 关键指标对比",
        "",
        "| 指标 | 基线 | 当前 | 变化 |",
        "|---|---:|---:|---:|",
        f"| train_loss | {fmt(baseline_metrics['train_loss'])} | {fmt(current_metrics['train_loss'])} | {fmt(deltas['train_loss_delta'])} |",
        f"| train_loss_MAC | {fmt(baseline_metrics['train_loss_MAC'])} | {fmt(current_metrics['train_loss_MAC'])} | {fmt(deltas['train_loss_MAC_delta'])} |",
        f"| val_ACC_cls | {fmt(baseline_metrics['val_ACC_cls'])} | {fmt(current_metrics['val_ACC_cls'])} | {fmt(deltas['val_ACC_cls_delta'])} |",
        f"| val_AUC_cls | {fmt(baseline_metrics['val_AUC_cls'])} | {fmt(current_metrics['val_AUC_cls'])} | {fmt(deltas['val_AUC_cls_delta'])} |",
        f"| val_IOU_score | {fmt(baseline_metrics['val_IOU_score'])} | {fmt(current_metrics['val_IOU_score'])} | {fmt(deltas['val_IOU_score_delta'])} |",
        "",
        "## 风险提示",
        "",
    ]
    if acceptance["risk_flags"]:
        for flag in acceptance["risk_flags"]:
            md_lines.append(f"- {flag}")
    else:
        md_lines.append("- 无")

    out_md.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"saved: {out_json}")
    print(f"saved: {out_md}")


if __name__ == "__main__":
    main()
