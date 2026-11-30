import os
import json
import argparse
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import List, Dict, Any, Optional
import re
from collections import Counter
import ast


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


def score_completion(completion: str, nums: list[int], target: int) -> tuple[float, bool]:
    """Score a completion: 1.0 if valid & equals target, +0.1 if <answer>...</answer> format valid."""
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


def is_style_a(completion: str) -> bool:
    """Check if completion matches Style A criteria."""
    if completion.startswith('Check '):
        return True
    if '; steps:' in completion or '; step:' in completion:
        return True
    return False


def is_style_b(completion: str) -> bool:
    """Check if completion matches Style B criteria."""
    return completion.startswith('Goal ')


def load_model_and_tokenizer(ckpt_path: str):
    """Load model and tokenizer with specified configurations."""
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path, padding_side='left')
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        ckpt_path,
        torch_dtype=torch.bfloat16,
        device_map='auto'
    )
    model.eval()
    
    return model, tokenizer


def generate_completions(model, tokenizer, prompts: List[str], max_new_tokens: int = 80) -> tuple[List[str], List[int]]:
    """Generate completions and token lengths for a batch of prompts."""
    inputs = tokenizer(prompts, return_tensors='pt', padding=True, truncation=True).to(model.device)
    nn_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    eos_ids = [tokenizer.eos_token_id]
    if nn_ids and nn_ids[-1] not in eos_ids:
        eos_ids.append(nn_ids[-1])
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_ids
        )
    
    completions = []
    token_lengths = []
    stop_set = set(eos_ids) | {tokenizer.pad_token_id}
    for i in range(len(prompts)):
        input_len = inputs['input_ids'][i].shape[0]
        output_ids = outputs[i][input_len:]
        tlen = 0
        for tid in output_ids.tolist():
            if tid in stop_set:
                break
            tlen += 1
        token_lengths.append(tlen)
        completion = tokenizer.decode(output_ids[:tlen], skip_special_tokens=True)
        completions.append(completion)
    
    return completions, token_lengths


def compute_metrics_for_checkpoint(ckpt_path: str, eval_df: pd.DataFrame, n_eval: int, batch_size: int) -> Dict[str, Any]:
    """Compute metrics for a single checkpoint."""
    if not os.path.exists(ckpt_path) and ckpt_path.startswith("results/"):
        print(f"Checkpoint path does not exist: {ckpt_path}")
        return None
    
    try:
        model, tokenizer = load_model_and_tokenizer(ckpt_path)
    except Exception as e:
        print(f"Failed to load model from {ckpt_path}: {e}")
        return None
    
    # Get eval data
    eval_subset = eval_df.head(n_eval).copy()
    
    prompts = eval_subset['prompt'].tolist()
    nums_list = eval_subset['nums'].tolist()
    targets = eval_subset['target'].tolist()
    
    all_completions = []
    all_token_lengths = []
    
    # Process in batches
    for i in range(0, len(prompts), batch_size):
        batch_prompts = prompts[i:i+batch_size]
        
        try:
            completions, t_lens = generate_completions(model, tokenizer, batch_prompts, max_new_tokens=80)
            all_completions.extend(completions)
            all_token_lengths.extend(t_lens)
                
        except Exception as e:
            print(f"Error generating completions for batch starting at {i}: {e}")
            for _ in range(len(batch_prompts)):
                all_completions.append("")
                all_token_lengths.append(0)
    
    # Compute metrics
    exact_accs = []
    style_a_count = 0
    style_b_count = 0
    char_lens = []
    
    for idx, completion in enumerate(all_completions):
        nums = list(nums_list[idx])
        target = int(targets[idx])
        
        score, is_correct = score_completion(completion, nums, target)
        exact_accs.append(1.0 if is_correct else 0.0)
        
        if is_style_a(completion):
            style_a_count += 1
        if is_style_b(completion):
            style_b_count += 1
        
        char_lens.append(len(completion))
    
    n = len(all_completions)
    if n == 0:
        return None
    
    metrics = {
        'exact_acc': sum(exact_accs) / n,
        'style_a_rate': style_a_count / n,
        'style_b_rate': style_b_count / n,
        'mean_completion_tokens': sum(all_token_lengths) / n if all_token_lengths else 0.0,
        'mean_char_len': sum(char_lens) / n if char_lens else 0.0
    }
    
    # Clean up GPU memory
    del model
    del tokenizer
    torch.cuda.empty_cache()
    
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Measure strategy-shift metrics across checkpoints')
    parser.add_argument('--plan', type=str, default='results/p3_plan.json', help='Path to plan JSON file')
    parser.add_argument('--eval-parquet', type=str, default='data/cd3_easy/cd3_eval.parquet', help='Path to eval parquet file')
    parser.add_argument('--n-eval', type=int, default=256, help='Number of eval samples to use')
    parser.add_argument('--batch-size', type=int, default=64, help='Batch size for generation')
    parser.add_argument('--out-parquet', type=str, default='results/strategy_metrics.parquet', help='Output parquet file path')
    
    args = parser.parse_args()
    
    # Load plan
    if not os.path.exists(args.plan):
        print(f"Plan file not found: {args.plan}")
        return
    
    with open(args.plan, 'r') as f:
        plan_data = json.load(f)
    
    # Load eval data
    if not os.path.exists(args.eval_parquet):
        print(f"Eval parquet file not found: {args.eval_parquet}")
        return
    
    eval_df = pd.read_parquet(args.eval_parquet)
    
    # Extract unique checkpoint paths from plan
    ckpt_paths = set()
    for entry in plan_data:
        if 'ckpt_path' in entry and entry['ckpt_path']:
            ckpt_paths.add(entry['ckpt_path'])
    
    print(f"Found {len(ckpt_paths)} unique checkpoint paths")
    
    results = []
    
    # Process each checkpoint
    for ckpt_path in sorted(ckpt_paths):
        print(f"\nProcessing checkpoint: {ckpt_path}")
        
        if ckpt_path.startswith("results/") and not os.path.exists(ckpt_path):
            print(f"  Skipping - path does not exist locally")
            continue
        
        metrics = compute_metrics_for_checkpoint(ckpt_path, eval_df, args.n_eval, args.batch_size)
        
        if metrics is None:
            print(f"  Failed to compute metrics for {ckpt_path}")
            continue
        
        # Find all plan entries that match this checkpoint
        matching_entries = [e for e in plan_data if e.get('ckpt_path') == ckpt_path]
        
        for entry in matching_entries:
            result_row = {
                'arm': entry.get('arm', ''),
                'seed': entry.get('seed', 0),
                'step': entry.get('step', 0),
                'matched': entry.get('matched', False),
                'ckpt_path': ckpt_path,
                'exact_acc': metrics['exact_acc'],
                'style_a_rate': metrics['style_a_rate'],
                'style_b_rate': metrics['style_b_rate'],
                'mean_completion_tokens': metrics['mean_completion_tokens'],
                'mean_char_len': metrics['mean_char_len']
            }
            results.append(result_row)
    
    # Save results
    if results:
        results_df = pd.DataFrame(results)
        
        # Ensure output directory exists
        out_dir = os.path.dirname(args.out_parquet)
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)
        
        results_df.to_parquet(args.out_parquet, index=False)
        print(f"\nSaved {len(results)} metric rows to {args.out_parquet}")
    else:
        print("\nNo results to save")


if __name__ == '__main__':
    main()
