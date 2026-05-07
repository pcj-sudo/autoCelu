import json
import re
import random
from typing import List

from ragen.env.base import BaseLanguageBasedEnv
from ragen.utils import all_seed
from .config import MathEnvConfig


class MathEnv(BaseLanguageBasedEnv):
    def __init__(self, config: MathEnvConfig):
        super().__init__()
        self.config = config
        self.train_data = self._load_data(self.config.train_path)
        self.test_data = self._load_data(self.config.test_path)
        self.current_question = None
        self.correct_answer = None
        self.step_num = None
        self.render_cache = None

    def _load_data(self, path: str) -> list:
        path = path.strip()
        if not path:
            return []
        if path.lower().endswith(".parquet"):
            return self._load_parquet(path)
        return self._load_jsonl(path)

    @staticmethod
    def _load_jsonl(path: str) -> list:
        data = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data

    def _load_parquet(self, path: str) -> List[dict]:
        import pandas as pd
        df = pd.read_parquet(path)
        columns = list(df.columns)

        # DAPO 格式: prompt=[{role, content}], reward_model={ground_truth, ...}
        if "prompt" in columns and "reward_model" in columns:
            return self._parse_dapo_parquet(df)

        # 通用格式: 直接有 query/ground_truth 列（或通过 config 映射）
        query_key = getattr(self.config, "query_key", None) or "query"
        ground_truth_key = getattr(self.config, "ground_truth_key", None) or "ground_truth"
        rename = {}
        if query_key in columns and query_key != "query":
            rename[query_key] = "query"
        if ground_truth_key in columns and ground_truth_key != "ground_truth":
            rename[ground_truth_key] = "ground_truth"
        if rename:
            df = df.rename(columns=rename)
        if "query" not in df.columns or "ground_truth" not in df.columns:
            raise ValueError(
                f"Parquet {path} 需要包含 'query'+'ground_truth' 列，或 'prompt'+'reward_model' 列（DAPO 格式）。"
                f"当前列: {columns}"
            )
        return df[["query", "ground_truth"]].to_dict("records")

    @staticmethod
    def _extract_query(prompt) -> str:
        """从 DAPO prompt 数组中提取纯题目文本"""
        if not hasattr(prompt, "__len__") or len(prompt) == 0:
            return ""
        content = prompt[0].get("content", "") if isinstance(prompt[0], dict) else str(prompt[0])
        lines = content.split("\n")
        body = []
        for line in lines:
            s = line.strip()
            if s.startswith("Solve the following math problem"):
                continue
            if s.startswith("Remember to put your answer"):
                continue
            body.append(line)
        return "\n".join(body).strip() or content

    @staticmethod
    def _parse_dapo_parquet(df) -> List[dict]:
        """解析 DAPO 格式 parquet，向量化提取 + 去重"""
        queries = df["prompt"].apply(MathEnv._extract_query)
        gts = df["reward_model"].apply(
            lambda rm: rm.get("ground_truth", "") if isinstance(rm, dict) else str(rm)
        )
        tmp = df[[]].copy()
        tmp["query"] = queries
        tmp["ground_truth"] = gts
        tmp = tmp[tmp["query"] != ""]
        tmp = tmp.drop_duplicates(subset=["query", "ground_truth"])
        data = tmp[["query", "ground_truth"]].to_dict("records")
        print(f"[MathEnv] Loaded {len(data)} unique problems from DAPO parquet ({len(df)} rows before dedup)")
        return data

    def _get_dataset(self, mode=None):
        if mode == "test":
            return self.test_data
        split = self.config.split
        if split == "test":
            return self.test_data
        return self.train_data

    def reset(self, seed=None, mode=None):
        dataset = self._get_dataset(mode)
        # sequential=True: idx 由 seed 决定的顺序取题（% len 保证同一 batch 内不撞题）；否则随机抽样（有放回）
        if getattr(self.config, "sequential", False) and seed is not None:
            idx = seed % len(dataset)
        else:
            with all_seed(seed):
                idx = random.randint(0, len(dataset) - 1)
        item = dataset[idx]
        self.current_question = item["query"]
        self.correct_answer = str(item["ground_truth"]).strip()
        self.step_num = 0
        self.render_cache = self.current_question
        return self.render_cache

    def step(self, action):
        is_correct, is_valid = self._check_answer(action)
        reward = 1.0 / (2 ** self.step_num) if is_correct else 0.0
        if is_correct:
            observation = "Correct!"
            done = True
        else:
            observation = "Incorrect. Please think again."
            done = False
        self.step_num += 1
        info = {"action_is_valid": is_valid, "success": is_correct}
        self.render_cache = observation
        return self.render_cache, reward, done, info

    def _normalize(self, text: str) -> str:
        """Normalize answer string for comparison."""
        text = text.strip()
        text = re.sub(r'\s+', '', text.lower())
        text = text.replace(",", "")
        text = text.lstrip("$").rstrip("$")
        text = text.rstrip(".")
        return text

    def _check_answer(self, user_answer: str):
        normalized_answer = self._normalize(user_answer)
        normalized_label = self._normalize(self.correct_answer)
        if not normalized_answer:
            return False, False
        is_correct = normalized_answer == normalized_label
        if not is_correct:
            try:
                is_correct = abs(float(normalized_answer) - float(normalized_label)) < 1e-6
            except (ValueError, TypeError):
                pass
        return is_correct, True

    def render(self):
        return self.render_cache


if __name__ == "__main__":
    config = MathEnvConfig(
        train_path="data/math/dapo_math_train_100.jsonl",
        test_path="data/math/aime_test_60.jsonl",
        split="train",
    )
    env = MathEnv(config)
    question = env.reset(seed=42)
    print("Question:", question)
    print("Answer:", env.correct_answer)

    obs, reward, done, info = env.step(env.correct_answer)
    print(f"Obs: {obs}, Reward: {reward}, Done: {done}, Info: {info}")
