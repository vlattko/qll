"""Compute exact token-level policy KL(ft || ref) on sampled completions."""
from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def compute_policy_kl(
    model_ft,
    model_ref,
    tokenizer,
    prompts: list[str],
    max_new_tokens: int = 128,
    batch_size: int = 16,
    device: str = "cuda",
) -> float:
    """Sample completions from model_ft and compute mean per-token KL(ft || ref)."""
    if not prompts:
        return 0.0
    model_ft.eval()
    model_ref.eval()
    old_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    nn_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    gen_eos = [eos_id, nn_ids[-1]] if (eos_id is not None and nn_ids and nn_ids[-1] != eos_id) else eos_id

    total_kl = 0.0
    total_tokens = 0

    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        prompt_len = enc["input_ids"].shape[1]

        gen_ids = model_ft.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            eos_token_id=gen_eos,
            pad_token_id=pad_id,
        )
        if gen_ids.shape[1] <= prompt_len:
            continue

        attn_mask = (gen_ids != pad_id).long()
        # Keep first EOS token per sequence in completion
        comp_ids = gen_ids[:, prompt_len:]
        if eos_id is not None:
            is_eos = comp_ids == eos_id
            has_eos = is_eos.any(dim=1)
            first_eos = torch.where(has_eos, is_eos.float().argmax(dim=1), comp_ids.shape[1] - 1)
            pos = torch.arange(comp_ids.shape[1], device=device).unsqueeze(0)
            comp_mask = pos <= first_eos.unsqueeze(1)
        else:
            comp_mask = attn_mask[:, prompt_len:].bool()

        logits_ft = model_ft(input_ids=gen_ids, attention_mask=attn_mask).logits[:, prompt_len - 1 : -1, :]
        logits_ref = model_ref(input_ids=gen_ids, attention_mask=attn_mask).logits[:, prompt_len - 1 : -1, :]

        log_p_ft = F.log_softmax(logits_ft.float(), dim=-1)
        log_p_ref = F.log_softmax(logits_ref.float(), dim=-1)
        p_ft = log_p_ft.exp()
        kl_per_tok = (p_ft * (log_p_ft - log_p_ref)).sum(dim=-1)

        mask_f = comp_mask.float()
        total_kl += float((kl_per_tok * mask_f).sum().item())
        total_tokens += int(mask_f.sum().item())

    tokenizer.padding_side = old_side
    return total_kl / max(total_tokens, 1)
