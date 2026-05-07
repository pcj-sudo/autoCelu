from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MathEnvConfig:
    train_path: str = "data/math/dapo_math_train_100.jsonl"
    test_path: str = "data/math/aime_test_60.jsonl"
    split: str = "train"
    # 仅当使用 parquet 且列名不是 query/ground_truth 时设置，例如 parquet 列为 question/answer 则填 "question", "answer"
    query_key: Optional[str] = None  # None 表示用 "query"
    ground_truth_key: Optional[str] = None  # None 表示用 "ground_truth"
    # True: reset 时按 seed % len(dataset) 顺序取题，保证同一 batch 内不撞题；False: 随机抽（有放回）
    sequential: bool = False
