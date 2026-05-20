"""
一键执行全流程: 数据预处理 → SFT 数据生成 → (可选) 启动训练

用法:
    # 仅生成数据
    python pipeline/run_all.py --input_dir ./raw_data/ --output_dir ./output/

    # 生成数据 + 启动训练
    python pipeline/run_all.py --input_dir ./raw_data/ --output_dir ./output/ --train

    # 自定义参数
    python pipeline/run_all.py --input_dir ./raw_data/ --output_dir ./output/ \
        --window_size 300 --shift 30 --augment 3
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd: list, desc: str):
    print(f"\n{'='*60}")
    print(f"  {desc}")
    print(f"{'='*60}")
    print(f"  命令: {' '.join(cmd)}\n")
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"\n错误: {desc} 失败 (exit code {result.returncode})")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="飞控 AI 训练全流程")
    parser.add_argument("--input_dir", required=True, help="原始 CSV 数据目录")
    parser.add_argument("--output_dir", default="./output", help="输出根目录")
    parser.add_argument("--config", default=None, help="规则配置文件")
    parser.add_argument("--window_size", type=int, default=None)
    parser.add_argument("--shift", type=int, default=None)
    parser.add_argument("--augment", type=int, default=2, help="异常样本增强倍数")
    parser.add_argument("--max_normal", type=int, default=None, help="正常样本上限")
    parser.add_argument("--train", action="store_true", help="生成数据后启动 LLaMA-Factory 训练")
    parser.add_argument("--llamafactory_dir", default=None, help="LLaMA-Factory 安装目录")
    args = parser.parse_args()

    pipeline_dir = Path(__file__).parent
    output_dir = Path(args.output_dir)
    processed_dir = output_dir / "processed"
    sft_dir = output_dir / "sft_data"
    config_path = args.config or str(pipeline_dir / "configs" / "anomaly_rules.yaml")

    # Step 1: 数据预处理 + 自动标注
    cmd = [
        sys.executable, str(pipeline_dir / "preprocess.py"),
        "--input_dir", args.input_dir,
        "--output_dir", str(processed_dir),
        "--config", config_path,
    ]
    if args.window_size:
        cmd += ["--window_size", str(args.window_size)]
    if args.shift:
        cmd += ["--shift", str(args.shift)]
    run_cmd(cmd, "Step 1/3: 数据预处理 + 自动标注")

    # Step 2: 生成 SFT 数据
    cmd = [
        sys.executable, str(pipeline_dir / "generate_sft_data.py"),
        "--input", str(processed_dir / "dataset.npz"),
        "--output_dir", str(sft_dir),
        "--config", config_path,
        "--augment", str(args.augment),
    ]
    if args.max_normal:
        cmd += ["--max_normal", str(args.max_normal)]
    run_cmd(cmd, "Step 2/3: 生成 SFT 训练数据")

    # Step 3: (可选) 启动 LLaMA-Factory 训练
    if args.train:
        lf_dir = args.llamafactory_dir
        if not lf_dir:
            print("\n请指定 --llamafactory_dir 参数")
            sys.exit(1)

        for model_type, config_name in [
            ("小模型 (Qwen3-0.6B)", "train_small_model.yaml"),
            ("大模型 (Qwen3-7B)", "train_large_model.yaml"),
        ]:
            train_config = str(pipeline_dir / "configs" / config_name)
            cmd = [
                sys.executable, "-m", "llamafactory.cli", "train",
                train_config,
            ]
            run_cmd(cmd, f"Step 3: 训练 {model_type}")
    else:
        print(f"\n{'='*60}")
        print("  数据生成完成！")
        print(f"{'='*60}")
        print(f"\n  预处理数据: {processed_dir}/")
        print(f"  SFT 数据:   {sft_dir}/")
        print(f"\n  如需启动训练，运行:")
        print(f"    llamafactory-cli train {pipeline_dir}/configs/train_small_model.yaml")
        print(f"    llamafactory-cli train {pipeline_dir}/configs/train_large_model.yaml")


if __name__ == "__main__":
    main()
