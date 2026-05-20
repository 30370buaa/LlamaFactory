"""
从预处理后的数据集生成 SFT 训练数据（Qwen3 messages 格式）

用法:
    python pipeline/generate_sft_data.py \
        --input ./processed/dataset.npz \
        --output_dir ./sft_data/ \
        --config ./pipeline/configs/anomaly_rules.yaml

输出:
    sft_data/
      ├── small_model_train.json    # Qwen3-0.6B 异常检测
      ├── small_model_val.json
      ├── large_model_train.json    # Qwen3-7B 诊断方案
      ├── large_model_val.json
      └── stats.json                # 数据集统计
"""

import argparse
import json
import random
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_sensor_text(data: np.ndarray, feature_names: list,
                       max_points: int = 20) -> str:
    """将传感器窗口数据转为文本描述（采样关键点）"""
    n_steps = data.shape[0]
    # 等间隔采样，避免文本过长
    indices = np.linspace(0, n_steps - 1, min(max_points, n_steps), dtype=int)
    sampled = data[indices]

    lines = []
    for i, fname in enumerate(feature_names):
        values = sampled[:, i]
        # 紧凑格式：列名 + 首/尾/极值
        v_min, v_max = values.min(), values.max()
        v_first, v_last = values[0], values[-1]
        if abs(v_max - v_min) < 0.01:
            lines.append(f"{fname}: {v_first:.1f} (稳定)")
        else:
            lines.append(f"{fname}: {v_first:.1f} → {v_last:.1f} (范围 {v_min:.1f}~{v_max:.1f})")
    return "\n".join(lines)


def format_sensor_compact(data: np.ndarray, feature_names: list) -> str:
    """更紧凑的摘要格式，用于大模型输入"""
    lines = []
    for i, fname in enumerate(feature_names):
        col = data[:, i]
        v_min, v_max, v_mean = col.min(), col.max(), col.mean()
        v_last = col[-1]
        if abs(v_max - v_min) < 0.01:
            lines.append(f"{fname}: {v_last:.1f}")
        else:
            lines.append(f"{fname}: 当前{v_last:.1f} (均值{v_mean:.1f}, 范围{v_min:.1f}~{v_max:.1f})")
    return "\n".join(lines)


# ========== 异常诊断模板 ==========

ANOMALY_INFO = {
    "attitude_overlimit": {
        "cn_name": "姿态超限",
        "evidence_fn": lambda data, fnames: _attitude_evidence(data, fnames),
        "diagnosis": "检测到姿态超限：{evidence}。已超过安全阈值，持续超过0.5秒。",
        "action": "根据应急控制策略（姿态超限为最高优先级），应立即执行开伞回收。",
        "tools": [{"tool": "execute_parachute_deploy", "args": {"confirm_required": True}}],
    },
    "engine_stop": {
        "cn_name": "发动机停车",
        "evidence_fn": lambda data, fnames: _engine_evidence(data, fnames),
        "diagnosis": "检测到发动机空中停车：{evidence}。飞行状态下发动机转速降至异常低值。",
        "action_high": "场高≥150m：横向切程控，纵向切不定高，待导航开伞标志后执行开伞，触地后抛伞。",
        "action_low": "场高<150m：横向切直飞，纵向切不定高，后续转人工控制。",
        "tools_high": [
            {"tool": "set_lateral_mode", "args": {"mode": "program_control"}},
            {"tool": "set_longitudinal_mode", "args": {"mode": "altitude_free"}},
            {"tool": "await_and_deploy_parachute", "args": {"trigger": "nav_flag_0xFF"}},
        ],
        "tools_low": [
            {"tool": "set_lateral_mode", "args": {"mode": "straight_fly"}},
            {"tool": "set_longitudinal_mode", "args": {"mode": "altitude_free"}},
            {"tool": "handover_manual_control", "args": {}},
        ],
    },
    "gps_failure": {
        "cn_name": "北斗失效",
        "evidence_fn": lambda data, fnames: _gps_evidence(data, fnames),
        "diagnosis": "检测到北斗卫星定位失效：{evidence}。定位信号已丢失超过安全时限。",
        "action_engine_ok": "发动机正常运转：横纵向切程控，马力切转速闭环，参数为当前发动机转速。",
        "action_engine_stop": "发动机已停车：横纵向切程控，进入伞降回收航线。",
        "tools_engine_ok": [
            {"tool": "set_lateral_mode", "args": {"mode": "program_control"}},
            {"tool": "set_longitudinal_mode", "args": {"mode": "program_control"}},
            {"tool": "set_engine_mode", "args": {"mode": "rpm_closed_loop", "rpm": "current"}},
        ],
        "tools_engine_stop": [
            {"tool": "set_lateral_mode", "args": {"mode": "program_control"}},
            {"tool": "set_longitudinal_mode", "args": {"mode": "program_control"}},
            {"tool": "enter_parachute_recovery", "args": {}},
        ],
    },
}


def _get_col(data, fnames, col_name):
    if col_name in fnames:
        return data[:, fnames.index(col_name)]
    return None


def _attitude_evidence(data, fnames):
    pitch = _get_col(data, fnames, "俯仰角")
    roll = _get_col(data, fnames, "滚转角")
    parts = []
    if pitch is not None:
        p_min, p_max = pitch.min(), pitch.max()
        if p_max >= 45:
            parts.append(f"俯仰角达到{p_max:.1f}°(阈值45°)")
        if p_min <= -35:
            parts.append(f"俯仰角低至{p_min:.1f}°(阈值-35°)")
    if roll is not None:
        r_abs_max = np.abs(roll).max()
        if r_abs_max >= 55:
            parts.append(f"|滚转角|达到{r_abs_max:.1f}°(阈值55°)")
    return "；".join(parts) if parts else "姿态参数超出安全范围"


def _engine_evidence(data, fnames):
    rpm = _get_col(data, fnames, "转速")
    alt = _get_col(data, fnames, "场高")
    spd = _get_col(data, fnames, "指示空速")
    parts = []
    if rpm is not None:
        parts.append(f"转速降至{rpm.min():.0f}rpm(阈值1000rpm)")
    if alt is not None:
        parts.append(f"场高{alt[-1]:.0f}m")
    if spd is not None:
        parts.append(f"指示空速{spd[-1]:.1f}km/h")
    return "，".join(parts) if parts else "发动机转速异常"


def _gps_evidence(data, fnames):
    sat = _get_col(data, fnames, "卫星定位状态")
    nsat = _get_col(data, fnames, "北斗定位星数")
    parts = []
    if sat is not None:
        parts.append(f"卫星定位状态{sat[-1]:.0f}(非正常定位)")
    if nsat is not None:
        parts.append(f"定位星数{nsat[-1]:.0f}")
    return "，".join(parts) if parts else "北斗定位信号丢失"


# ========== SFT 数据生成 ==========

SMALL_MODEL_SYSTEM = "你是无人机飞控异常检测系统。根据传感器数据片段，判断是否存在异常并输出结构化结果。"

LARGE_MODEL_SYSTEM = "你是无人机飞控专家。根据异常检测结果和传感器上下文，分析异常原因，给出处置方案和需要执行的工具指令。"


def generate_small_model_sample(data: np.ndarray, label: str,
                                feature_names: list, config: dict) -> dict:
    """生成小模型 (Qwen3-0.6B) 的 SFT 样本"""
    sensor_text = format_sensor_text(data, feature_names)
    user_msg = f"传感器数据片段 (窗口{data.shape[0]}步):\n{sensor_text}"

    if label == "normal":
        think = "各传感器数据均在正常范围内，姿态角稳定，发动机转速正常，北斗定位有效。"
        result = json.dumps({"anomaly": False, "type": "normal", "confidence": round(random.uniform(0.90, 0.99), 2)},
                            ensure_ascii=False)
    else:
        info = ANOMALY_INFO.get(label, {})
        evidence_fn = info.get("evidence_fn")
        evidence = evidence_fn(data, feature_names) if evidence_fn else f"检测到{label}异常"
        cn_name = info.get("cn_name", label)
        think = f"{evidence}。满足{cn_name}应急触发条件。"
        result = json.dumps({
            "anomaly": True,
            "type": label,
            "severity": config["rules"].get(label, {}).get("severity", "warning"),
            "confidence": round(random.uniform(0.85, 0.99), 2),
            "evidence": evidence,
        }, ensure_ascii=False)

    assistant_msg = f"<think>\n{think}\n</think>\n{result}"

    return {
        "messages": [
            {"role": "system", "content": SMALL_MODEL_SYSTEM},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def generate_large_model_sample(data: np.ndarray, label: str,
                                feature_names: list, config: dict) -> Optional[dict]:
    """生成大模型 (Qwen3-7B) 的 SFT 样本（仅异常样本）"""
    if label == "normal":
        return None

    info = ANOMALY_INFO.get(label)
    if not info:
        return None

    sensor_compact = format_sensor_compact(data, feature_names)
    evidence_fn = info["evidence_fn"]
    evidence = evidence_fn(data, feature_names)
    cn_name = info["cn_name"]

    # 构造用户消息
    user_msg = (
        f"小模型异常检测结果: {cn_name} ({label})\n"
        f"置信度: {random.uniform(0.85, 0.99):.2f}\n"
        f"证据: {evidence}\n\n"
        f"传感器上下文:\n{sensor_compact}"
    )

    # 构造诊断 + 方案
    diagnosis = info["diagnosis"].format(evidence=evidence)

    if label == "attitude_overlimit":
        action = info["action"]
        tools = info["tools"]
        think = f"{evidence}。姿态超限是最高优先级应急，按策略应立即开伞回收。"
    elif label == "engine_stop":
        alt = _get_col(data, feature_names, "场高")
        alt_val = alt[-1] if alt is not None else 200
        if alt_val >= 150:
            action = info["action_high"]
            tools = info["tools_high"]
            think = f"{evidence}。场高{alt_val:.0f}m≥150m，按策略横向切程控，纵向不定高，等待导航开伞标志。"
        else:
            action = info["action_low"]
            tools = info["tools_low"]
            think = f"{evidence}。场高{alt_val:.0f}m<150m，按策略横向切直飞，纵向不定高，转人工控制。"
    elif label == "gps_failure":
        rpm = _get_col(data, feature_names, "转速")
        rpm_val = rpm[-1] if rpm is not None else 0
        if rpm_val >= 1000:
            action = info["action_engine_ok"]
            tools = info["tools_engine_ok"]
            think = f"{evidence}。发动机正常(转速{rpm_val:.0f}rpm)，按策略切程控+转速闭环。"
        else:
            action = info["action_engine_stop"]
            tools = info["tools_engine_stop"]
            think = f"{evidence}。发动机已停车(转速{rpm_val:.0f}rpm)，按策略进伞降回收航线。"
    else:
        return None

    tools_json = json.dumps(tools, ensure_ascii=False, indent=2)
    assistant_msg = (
        f"<think>\n{think}\n</think>\n"
        f"## 异常诊断\n{diagnosis}\n\n"
        f"## 处置方案\n{action}\n\n"
        f"## 执行指令\n```json\n{tools_json}\n```"
    )

    return {
        "messages": [
            {"role": "system", "content": LARGE_MODEL_SYSTEM},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ]
    }


def add_noise_augmentation(data: np.ndarray, noise_std: float = 0.02) -> np.ndarray:
    """对传感器数据加噪声做数据增强"""
    noise = np.random.randn(*data.shape).astype(np.float32) * noise_std
    col_ranges = data.max(axis=0) - data.min(axis=0)
    col_ranges[col_ranges == 0] = 1.0
    return data + noise * col_ranges


def main():
    parser = argparse.ArgumentParser(description="生成 SFT 训练数据")
    parser.add_argument("--input", required=True, help="预处理后的 dataset.npz 路径")
    parser.add_argument("--output_dir", required=True, help="SFT 数据输出目录")
    parser.add_argument("--config", default=None, help="规则配置文件路径")
    parser.add_argument("--augment", type=int, default=2, help="每个异常样本的增强倍数")
    parser.add_argument("--max_normal", type=int, default=None, help="正常样本最大数量（平衡数据）")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="验证集比例")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    config_path = args.config or str(Path(__file__).parent / "configs" / "anomaly_rules.yaml")
    config = load_config(config_path)

    # 加载预处理数据
    dataset = np.load(args.input, allow_pickle=True)
    all_data = dataset["data"]
    all_labels = dataset["labels"]
    feature_names = list(dataset["feature_names"])

    print(f"加载数据: {len(all_data)} 样本, 特征 {all_data[0].shape}")
    print(f"标签分布: {dict(zip(*np.unique(all_labels, return_counts=True)))}")

    # 平衡数据：限制正常样本数
    anomaly_count = sum(1 for l in all_labels if l != "normal")
    max_normal = args.max_normal or anomaly_count * 2  # 正常:异常 = 2:1
    normal_indices = [i for i, l in enumerate(all_labels) if l == "normal"]
    anomaly_indices = [i for i, l in enumerate(all_labels) if l != "normal"]

    if len(normal_indices) > max_normal:
        normal_indices = random.sample(normal_indices, max_normal)
    selected_indices = sorted(normal_indices + anomaly_indices)

    # 生成 SFT 数据
    small_samples = []
    large_samples = []

    for idx in selected_indices:
        data = all_data[idx]
        label = str(all_labels[idx])

        # 小模型样本
        small_samples.append(generate_small_model_sample(data, label, feature_names, config))

        # 大模型样本（仅异常）
        large_sample = generate_large_model_sample(data, label, feature_names, config)
        if large_sample:
            large_samples.append(large_sample)

        # 数据增强（仅异常样本）
        if label != "normal":
            for _ in range(args.augment):
                aug_data = add_noise_augmentation(data)
                small_samples.append(generate_small_model_sample(aug_data, label, feature_names, config))
                large_sample = generate_large_model_sample(aug_data, label, feature_names, config)
                if large_sample:
                    large_samples.append(large_sample)

    # 打乱 & 拆分训练/验证
    random.shuffle(small_samples)
    random.shuffle(large_samples)

    def split_train_val(samples, val_ratio):
        n_val = max(1, int(len(samples) * val_ratio))
        return samples[n_val:], samples[:n_val]

    small_train, small_val = split_train_val(small_samples, args.val_ratio)
    large_train, large_val = split_train_val(large_samples, args.val_ratio)

    # 保存
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, data in [
        ("small_model_train.json", small_train),
        ("small_model_val.json", small_val),
        ("large_model_train.json", large_train),
        ("large_model_val.json", large_val),
    ]:
        with open(output_dir / name, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    stats = {
        "small_model": {"train": len(small_train), "val": len(small_val)},
        "large_model": {"train": len(large_train), "val": len(large_val)},
        "features": feature_names,
        "augment_factor": args.augment,
    }
    with open(output_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"\n=== SFT 数据生成完成 ===")
    print(f"小模型: {len(small_train)} train / {len(small_val)} val")
    print(f"大模型: {len(large_train)} train / {len(large_val)} val")
    print(f"保存至: {output_dir}")


if __name__ == "__main__":
    main()
