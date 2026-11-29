from transformers import AutoTokenizer

for mid in ["EleutherAI/pythia-1b-deduped", "Qwen/Qwen2.5-0.5B"]:
    tok = AutoTokenizer.from_pretrained(mid)
    print(mid, "eos=", tok.eos_token_id, "nn=", tok.encode("\n\n"), "ans=", tok.encode("</answer>"), "n=", tok.encode("\n"))
    print("  decode nn:", [repr(tok.decode([i])) for i in tok.encode("\n\n")])
