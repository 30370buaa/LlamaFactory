"""
飞控数据预处理 + 自动标注 pipeline

用法:
    python pipeline/preprocess.py --input_dir ./raw_data/ --output_dir ./processed/
    python pipeline/preprocess.py --input_dir ./raw_data/ --output_dir ./processed/ --window_size 300 --shift 30
"""

import argparse
import os
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional


def load_config(config_path: str = None) -> dict:
    if config_path is None:
        config_path = Path(__file__).parent / "configs" / "anomaly_rules.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def read_csv_gbk(filepath: str) -> pd.DataFrame:
    """读取 GBK 编码的飞控 CSV 数据"""
    df = pd.read_csv(filepath, encoding="gbk", on_bad_lines="skip")
    # 清理列名中的空白
    df.columns = [c.strip() for c in df.columns]
    # 去掉全空列
    df = df.dropna(axis=1, how="all")
    return df


def select_features(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """根据配置选取关键传感器列"""
    cols = config["feature_columns"]["core"] + config["feature_columns"]["auxiliary"]
    # 保留时序列
    time_cols = [c for c in ["时序", "北京时间"] if c in df.columns]
    available = [c for c in cols if c in df.columns]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        print(f"  警告: 以下配置列在数据中不存在，已跳过: {missing}")
    selected = df[time_cols + available].copy()
    # 数值列强制转换
    for c in available:
        selected[c] = pd.to_numeric(selected[c], errors="coerce")
    return selected


def check_preconditions(df: pd.DataFrame, config: dict) -> pd.Series:
    """检查前置条件（全部满足才进入应急判断）"""
    mask = pd.Series(True, index=df.index)
    for cond in config["preconditions"]:
        field = cond["field"]
        if field not in df.columns:
            continue
        op = cond["op"]
        if "ref_field" in cond:
            ref = cond["ref_field"]
            if ref not in df.columns:
                continue
            if op == ">":
                mask &= df[field] > df[ref]
        else:
            value = cond["value"]
            if op == ">":
                mask &= df[field] > value
            elif op == ">=":
                mask &= df[field] >= value
            elif op == "<":
                mask &= df[field] < value
    return mask


def evaluate_rule(df: pd.DataFrame, rule: dict) -> pd.Series:
    """对整个 DataFrame 逐帧评估单条规则，返回每帧是否触发"""
    conditions = rule["conditions"]
    logic = rule["logic"]
    duration = rule.get("duration_steps", 1)

    cond_results = []
    for cond in conditions:
        field = cond["field"]
        if field not in df.columns:
            cond_results.append(pd.Series(False, index=df.index))
            continue
        op = cond["op"]
        value = cond["value"]

        if op == "<=":
            result = df[field] <= value
        elif op == ">=":
            result = df[field] >= value
        elif op == ">":
            result = df[field] > value
        elif op == "<":
            result = df[field] < value
        elif op == "==":
            result = df[field] == value
        elif op == "!=":
            result = df[field] != value
        elif op == "abs_gte":
            result = df[field].abs() >= value
        elif op == "not_in":
            result = ~df[field].isin(value)
        else:
            result = pd.Series(False, index=df.index)
        cond_results.append(result)

    if logic == "any":
        combined = pd.concat(cond_results, axis=1).any(axis=1)
    else:  # "all"
        combined = pd.concat(cond_results, axis=1).all(axis=1)

    # 持续时间判断：滚动窗口内全部为 True
    if duration > 1:
        triggered = combined.rolling(window=duration, min_periods=duration).sum() >= duration
    else:
        triggered = combined

    return triggered.fillna(False)


def label_frames(df: pd.DataFrame, config: dict) -> pd.Series:
    """逐帧标注异常类型，按优先级取最高"""
    labels = pd.Series("normal", index=df.index)
    precond = check_preconditions(df, config)
    priority = config["priority"]

    # 按优先级从低到高标注（高优先级覆盖低优先级）
    for rule_name in reversed(priority):
        if rule_name not in config["rules"]:
            continue
        rule = config["rules"][rule_name]
        triggered = evaluate_rule(df, rule)
        # GPS 失效等长时间规则不需要前置条件（北斗失效时转速可能已经不满足）
        if rule_name == "gps_failure":
            labels[triggered] = rule_name
        else:
            labels[triggered & precond] = rule_name

    return labels


def create_windows(df: pd.DataFrame, labels: pd.Series, config: dict,
                   window_size: Optional[int] = None, shift: Optional[int] = None) -> list:
    """滑动窗口切片，返回样本列表"""
    ws = window_size or config["window"]["size"]
    st = shift or config["window"]["shift"]
    min_ratio = config["window"]["min_anomaly_ratio"]

    feature_cols = [c for c in df.columns if c not in ["时序", "北京时间"]]
    samples = []
    n = len(df)

    for start in range(0, n - ws + 1, st):
        end = start + ws
        window_labels = labels.iloc[start:end]
        window_data = df[feature_cols].iloc[start:end].values
        time_start = df["时序"].iloc[start] if "时序" in df.columns else start
        time_end = df["时序"].iloc[end - 1] if "时序" in df.columns else end - 1

        # 确定窗口标签
        anomaly_counts = window_labels.value_counts()
        anomaly_types = [t for t in anomaly_counts.index if t != "normal"]

        if anomaly_types:
            total_anomaly = sum(anomaly_counts[t] for t in anomaly_types)
            if total_anomaly / ws >= min_ratio:
                # 取优先级最高的异常类型
                priority = config["priority"]
                label = "normal"
                for p in priority:
                    if p in anomaly_types:
                        label = p
                        break
            else:
                label = "normal"
        else:
            label = "normal"

        samples.append({
            "time_start": float(time_start),
            "time_end": float(time_end),
            "data": window_data.astype(np.float32),
            "label": label,
            "feature_names": feature_cols,
        })

    return samples


def process_single_file(filepath: str, config: dict,
                        window_size: Optional[int] = None,
                        shift: Optional[int] = None) -> list:
    """处理单个 CSV 文件"""
    print(f"\n处理: {Path(filepath).name}")
    df = read_csv_gbk(filepath)
    print(f"  原始: {len(df)} 行, {len(df.columns)} 列")

    df = select_features(df, config)
    print(f"  选取: {len(df.columns)} 列")

    # 去掉包含 NaN 过多的行
    numeric_cols = [c for c in df.columns if c not in ["时序", "北京时间"]]
    df[numeric_cols] = df[numeric_cols].ffill().fillna(0)

    labels = label_frames(df, config)
    label_dist = labels.value_counts()
    print(f"  帧标注分布:\n{label_dist.to_string()}")

    samples = create_windows(df, labels, config, window_size, shift)
    sample_labels = pd.Series([s["label"] for s in samples])
    print(f"  窗口样本数: {len(samples)}")
    print(f"  窗口标签分布:\n{sample_labels.value_counts().to_string()}")

    return samples


def save_dataset(all_samples: list, output_dir: str):
    """保存处理后的数据集"""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # 保存为 numpy 格式（小模型训练用）
    data_list = []
    labels = []
    metadata = []
    for s in all_samples:
        data_list.append(s["data"])
        labels.append(s["label"])
        metadata.append({
            "time_start": s["time_start"],
            "time_end": s["time_end"],
        })

    np.savez_compressed(
        output_path / "dataset.npz",
        data=np.array(data_list),
        labels=np.array(labels),
        feature_names=np.array(all_samples[0]["feature_names"]),
    )

    # 保存元信息
    meta_df = pd.DataFrame(metadata)
    meta_df["label"] = labels
    meta_df.to_csv(output_path / "metadata.csv", index=False)

    # 统计
    label_counts = pd.Series(labels).value_counts()
    print(f"\n=== 数据集总计 ===")
    print(f"样本数: {len(all_samples)}")
    print(f"窗口形状: {all_samples[0]['data'].shape}")
    print(f"特征列: {all_samples[0]['feature_names']}")
    print(f"标签分布:\n{label_counts.to_string()}")
    print(f"\n保存至: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="飞控数据预处理 + 自动标注")
    parser.add_argument("--input_dir", required=True, help="原始 CSV 数据目录")
    parser.add_argument("--output_dir", required=True, help="输出目录")
    parser.add_argument("--config", default=None, help="规则配置文件路径")
    parser.add_argument("--window_size", type=int, default=None, help="窗口大小（步数）")
    parser.add_argument("--shift", type=int, default=None, help="滑动步长（步数）")
    args = parser.parse_args()

    config = load_config(args.config)

    # 递归查找所有 CSV 文件
    csv_files = sorted(Path(args.input_dir).rglob("*.csv"))
    print(f"找到 {len(csv_files)} 个 CSV 文件")

    all_samples = []
    for csv_file in csv_files:
        samples = process_single_file(str(csv_file), config, args.window_size, args.shift)
        # 记录来源文件
        for s in samples:
            s["source_file"] = csv_file.name
        all_samples.extend(samples)

    save_dataset(all_samples, args.output_dir)


if __name__ == "__main__":
    main()
