from transformers import AutoModelForCausalLM

for mid in ["Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"]:
    m = AutoModelForCausalLM.from_pretrained(mid)
    c = m.config
    print("=== MODEL:", mid, c.model_type, "L=", c.num_hidden_layers, "H=", c.num_attention_heads, "KV=", c.num_key_value_heads, "D=", c.hidden_size, "tie=", c.tie_word_embeddings)
    for k, v in m.state_dict().items():
        if "layers.0." in k or "layers." not in k:
            print(f"  {k}: {tuple(v.shape)}")
    break
