"""Policy KL divergence computation between fine-tuned and reference models."""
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
    stop_ids = set()
    if eos_id is not None:
        stop_ids.add(eos_id)
    if nn_ids:
        stop_ids.add(nn_ids[-1])
    stop_ids = sorted(stop_ids)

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
            eos_token_id=list(stop_ids) if stop_ids else eos_id,
            pad_token_id=pad_id,
        )
        if gen_ids.shape[1] <= prompt_len:
            continue

        attn_mask = (gen_ids != pad_id).long()
        # Keep first stop token per sequence in completion
        comp_ids = gen_ids[:, prompt_len:]
        if stop_ids:
            is_stop = torch.zeros_like(comp_ids, dtype=torch.bool)
            for sid in stop_ids:
                is_stop = is_stop | (comp_ids == sid)
            has_stop = is_stop.any(dim=1)
            first_stop = torch.where(has_stop, is_stop.float().argmax(dim=1), comp_ids.shape[1] - 1)
            pos = torch.arange(comp_ids.shape[1], device=device).unsqueeze(0)
            comp_mask = pos <= first_stop.unsqueeze(1)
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
