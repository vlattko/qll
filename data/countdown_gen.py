import os
import ast
import random
import argparse
from itertools import permutations
from typing import Optional
import pandas as pd

PROMPT_TEMPLATE = 'Numbers: {nums} | Target: {target}\nWrite an arithmetic expression using +, -, *, / (each number at most once) that equals {target}. End with <answer>EXPR</answer>.\n'


def safe_eval_expr(expr: str) -> int:
    """Safely evaluate a simple arithmetic expression."""
    tree = ast.parse(expr, mode='eval')
    
    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, int):
                raise ValueError("Only integer constants allowed")
            return node.value
        elif isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            elif isinstance(node.op, ast.Sub):
                return left - right
            elif isinstance(node.op, ast.Mult):
                return left * right
            elif isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError("Division by zero")
                if left % right != 0:
                    raise ValueError("Non-integer division")
                return left // right
            elif isinstance(node.op, ast.FloorDiv):
                if right == 0:
                    raise ZeroDivisionError("Division by zero")
                return left // right
            else:
                raise ValueError(f"Unsupported operator: {type(node.op)}")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        else:
            raise ValueError(f"Unsupported node type: {type(node)}")
    
    return _eval(tree)


def extract_used_ints(expr: str) -> list[int]:
    """Extract all integer constants from an expression."""
    tree = ast.parse(expr, mode='eval')
    ints = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            ints.append(node.value)
    return ints


def solve_countdown(nums: list[int], target: int) -> tuple[Optional[str], list[str]]:
    """Exact DFS over +, -, *, / (exact int division) with visited-state pruning."""
    trace = []
    visited = set()

    def dfs(available: list[tuple[int, str]]) -> Optional[str]:
        state_key = tuple(sorted(v for v, _ in available))
        if state_key in visited:
            return None
        visited.add(state_key)
        if len(trace) < 25:
            trace.append(f"State: {[v for v, _ in available]}")

        for val, expr in available:
            if val == target:
                return expr
        if len(available) <= 1:
            return None

        n = len(available)
        for i in range(n):
            for j in range(i + 1, n):
                a_val, a_expr = available[i]
                b_val, b_expr = available[j]
                rest = [available[k] for k in range(n) if k != i and k != j]
                candidates = [
                    (a_val + b_val, f"({a_expr}+{b_expr})"),
                    (a_val * b_val, f"({a_expr}*{b_expr})"),
                    (a_val - b_val, f"({a_expr}-{b_expr})"),
                    (b_val - a_val, f"({b_expr}-{a_expr})"),
                ]
                if b_val != 0 and a_val % b_val == 0:
                    candidates.append((a_val // b_val, f"({a_expr}/{b_expr})"))
                if a_val != 0 and b_val % a_val == 0:
                    candidates.append((b_val // a_val, f"({b_expr}/{a_expr})"))

                for new_val, new_expr in candidates:
                    res = dfs(rest + [(new_val, new_expr)])
                    if res is not None:
                        return res
        return None

    initial = [(int(n), str(int(n))) for n in nums]
    expr = dfs(initial)
    return expr, trace[:25]


def score_completion(completion: str, nums: list[int], target: int) -> tuple[float, bool]:
    """Score a completion: 1.0 if valid & equals target, +0.1 if <answer>...</answer> format valid."""
    import re
    from collections import Counter

    head = completion.split("\n\n")[0]
    match = re.search(r'<answer>(.*?)</answer>', head, re.DOTALL)
    if match is None:
        return 0.0, False

    expr_str = match.group(1).strip()
    fmt_bonus = 0.1 if expr_str else 0.0

    try:
        result = safe_eval_expr(expr_str)
    except Exception:
        return fmt_bonus, False

    if result != target:
        return fmt_bonus, False

    used_ints = extract_used_ints(expr_str)
    nums_counter = Counter(nums)
    used_counter = Counter(used_ints)
    for val, count in used_counter.items():
        if nums_counter.get(val, 0) < count:
            return fmt_bonus, False

    return 1.0 + fmt_bonus, True


def make_grpo_reward_fn(length_penalty: float = 0.0, length_threshold: int = 64, tokenizer=None):
    """Create a TRL GRPOTrainer-compatible reward function (handles batched nums/target lists)."""

    def reward_func(completions: list[str], nums=None, target=None, **kwargs) -> list[float]:
        n_comp = len(completions)
        nums_batch = nums if (isinstance(nums, list) and len(nums) == n_comp and isinstance(nums[0], (list, tuple))) else [nums] * n_comp
        target_batch = target if (isinstance(target, list) and len(target) == n_comp) else [target] * n_comp
        rewards = []
        for comp, n_i, t_i in zip(completions, nums_batch, target_batch):
            score, _ = score_completion(comp, list(n_i), int(t_i))
            if length_penalty != 0.0:
                tok_len = len(tokenizer.encode(comp)) if tokenizer is not None else len(comp.split())
                excess = max(0, tok_len - length_threshold)
                score -= abs(length_penalty) * excess
            rewards.append(float(score))
        return rewards

    return reward_func


def generate_dataset(n_train=20000, n_eval=1000, n_nums=4, seed=42, out_dir='data'):
    """Generate countdown dataset."""
    random.seed(seed)
    
    os.makedirs(out_dir, exist_ok=True)
    
    def generate_sample():
        while True:
            nums = [random.randint(1, 99) for _ in range(n_nums)]
            target = random.randint(10, 999)
            
            expr, trace = solve_countdown(nums, target)
            if expr is not None:
                # Verify the expression is valid
                try:
                    result = safe_eval_expr(expr)
                    if result == target:
                        return nums, target, expr, trace
                except Exception:
                    continue
    
    def build_record(nums, target, expr, trace):
        prompt = PROMPT_TEMPLATE.format(nums=nums, target=target)
        
        # Style A: full DFS trace + answer
        style_a = '\n'.join(trace) + f'\n<answer>{expr}</answer>'
        
        # Style B: direct solution
        style_b = f'Direct solution:\n<answer>{expr}</answer>'
        
        return {
            'prompt': prompt,
            'nums': nums,
            'target': target,
            'expr': expr,
            'style_a': style_a,
            'style_b': style_b
        }
    
    # Generate training data
    train_records = []
    for _ in range(n_train):
        nums, target, expr, trace = generate_sample()
        train_records.append(build_record(nums, target, expr, trace))
    
    # Generate eval data
    eval_records = []
    for _ in range(n_eval):
        nums, target, expr, trace = generate_sample()
        eval_records.append(build_record(nums, target, expr, trace))
    
    # Save to parquet
    train_df = pd.DataFrame(train_records)
    eval_df = pd.DataFrame(eval_records)
    
    train_path = os.path.join(out_dir, 'countdown_train.parquet')
    eval_path = os.path.join(out_dir, 'countdown_eval.parquet')
    
    train_df.to_parquet(train_path, index=False)
    eval_df.to_parquet(eval_path, index=False)
    
    print(f"Saved {len(train_records)} training samples to {train_path}")
    print(f"Saved {len(eval_records)} evaluation samples to {eval_path}")


def main():
    parser = argparse.ArgumentParser(description='Generate Countdown dataset')
    parser.add_argument('--n-train', type=int, default=20000, help='Number of training samples')
    parser.add_argument('--n-eval', type=int, default=1000, help='Number of evaluation samples')
    parser.add_argument('--n-nums', type=int, default=4, help='Number of numbers per puzzle')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--out-dir', type=str, default='data', help='Output directory')
    
    args = parser.parse_args()
    
    generate_dataset(
        n_train=args.n_train,
        n_eval=args.n_eval,
        n_nums=args.n_nums,
        seed=args.seed,
        out_dir=args.out_dir
    )


if __name__ == '__main__':
    main()
