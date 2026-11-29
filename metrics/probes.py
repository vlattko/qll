import torch
import numpy as np
import spacy
from typing import Dict, Tuple


def build_probe_labels(
    pile_input_ids: torch.Tensor,
    tokenizer,
    max_tokens: int = 50000,
    top_k_vocab: int = 1000
) -> Dict[str, dict]:
    """
    Build probe labels from input token IDs.
    
    Args:
        pile_input_ids: Tensor of shape (batch_size, seq_len) with token IDs
        tokenizer: HuggingFace tokenizer with decode and offset_mapping support
        max_tokens: Maximum number of tokens to process
        top_k_vocab: Number of most frequent tokens to keep as separate classes
    
    Returns:
        Dictionary with keys 'curr_token', 'prev_token', 'pos_bucket', 'pos_tag'
        Each value is a dict with 'labels', 'train_idx', 'val_idx'
    """
    # Flatten valid token positions (excluding position 0)
    batch_size, seq_len = pile_input_ids.shape
    
    # Create mask for valid positions: exclude position 0 in each sequence
    # Also flatten all tokens
    flat_ids = pile_input_ids.reshape(-1)
    
    # Positions to consider: all except the first token of each sequence
    # For a flattened tensor, position i is invalid if i % seq_len == 0 (first token of each row)
    total_tokens = flat_ids.shape[0]
    valid_mask = torch.ones(total_tokens, dtype=torch.bool)
    for b in range(batch_size):
        start_idx = b * seq_len
        valid_mask[start_idx] = False  # Exclude first token of each sequence
    
    valid_indices = torch.where(valid_mask)[0]
    
    # Limit to max_tokens
    if len(valid_indices) > max_tokens:
        valid_indices = valid_indices[:max_tokens]
    
    num_valid = len(valid_indices)
    
    # Get the actual token IDs at valid positions
    curr_token_ids = flat_ids[valid_indices].cpu().numpy()
    
    # Previous token IDs (the token before each valid position)
    prev_token_ids = flat_ids[valid_indices - 1].cpu().numpy()
    
    # Position buckets: position within sequence // 16, clamped to 0..15
    positions_in_seq = (valid_indices % seq_len).cpu().numpy()
    pos_buckets = np.minimum(positions_in_seq // 16, 15)
    
    # For POS tags, we need to decode chunks and use spaCy
    # We'll process in batches to avoid memory issues
    nlp = spacy.load("en_core_web_sm")
    
    # Decode tokens to text with offset mappings
    # We need to reconstruct sequences from the original input_ids
    # For each valid position, we need the full sequence context for proper tokenization
    
    # Strategy: decode each sequence, run spaCy on it, then map back to token positions
    pos_tag_labels = np.zeros(num_valid, dtype=np.int64)
    
    # UPOS tag mapping
    upos_tags = [
        "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", 
        "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X"
    ]
    upos_to_id = {tag: i for i, tag in enumerate(upos_tags)}
    
    # Process sequences in batches
    batch_size_for_decode = 32
    
    # Map valid_indices back to (batch_idx, seq_pos)
    batch_indices = (valid_indices // seq_len).cpu().numpy()
    seq_positions = (valid_indices % seq_len).cpu().numpy()
    
    # Group by batch index for efficient decoding
    unique_batches = np.unique(batch_indices)
    
    pos_tag_labels_full = np.zeros(total_tokens, dtype=np.int64)  # Default to 0
    
    for b in range(0, len(unique_batches), batch_size_for_decode):
        batch_group = unique_batches[b:b + batch_size_for_decode]
        
        for batch_idx in batch_group:
            seq_ids = pile_input_ids[batch_idx].cpu().numpy()
            
            # Decode the full sequence to text
            try:
                pieces = [tokenizer.decode([int(t)], skip_special_tokens=False) for t in seq_ids]
                decoded_text = "".join(pieces)
                doc = nlp(decoded_text)
                spacy_tokens = list(doc)
                if not spacy_tokens:
                    continue

                char_pos = 0
                sp_idx = 0
                for seq_pos, piece in enumerate(pieces):
                    global_idx = batch_idx * seq_len + seq_pos
                    mid_char = char_pos + max(0, len(piece) // 2)
                    char_pos += len(piece)
                    while sp_idx + 1 < len(spacy_tokens) and spacy_tokens[sp_idx].idx + len(spacy_tokens[sp_idx].text) <= mid_char:
                        sp_idx += 1
                    sp_tok = spacy_tokens[sp_idx]
                    assigned_tag = sp_tok.pos_ if sp_tok.idx <= mid_char < sp_tok.idx + max(1, len(sp_tok.text)) else "X"
                    pos_tag_labels_full[global_idx] = upos_to_id.get(assigned_tag, upos_to_id["X"])
            except Exception:
                continue
    
    # Extract POS tags for valid positions
    pos_tag_labels = pos_tag_labels_full[valid_indices.cpu().numpy()]
    
    # Build curr_token labels: top_k_vocab most frequent + 'other' class
    unique_curr, counts_curr = np.unique(curr_token_ids, return_counts=True)
    sorted_curr = unique_curr[np.argsort(-counts_curr)]
    top_k_curr = sorted_curr[:top_k_vocab]
    curr_map = {int(tid): idx for idx, tid in enumerate(top_k_curr)}
    curr_token_labels = np.array([curr_map.get(int(tid), top_k_vocab) for tid in curr_token_ids], dtype=np.int64)
    num_curr_classes = top_k_vocab + 1

    # Build prev_token labels: top_k_vocab most frequent + 'other' class
    unique_prev, counts_prev = np.unique(prev_token_ids, return_counts=True)
    sorted_prev = unique_prev[np.argsort(-counts_prev)]
    top_k_prev = sorted_prev[:top_k_vocab]
    prev_map = {int(tid): idx for idx, tid in enumerate(top_k_prev)}
    prev_token_labels = np.array([prev_map.get(int(tid), top_k_vocab) for tid in prev_token_ids], dtype=np.int64)
    num_prev_classes = top_k_vocab + 1
    
    # Number of classes for pos_bucket and pos_tag
    num_pos_bucket_classes = 16
    num_pos_tag_classes = len(upos_tags)
    
    # Split into train/val (80/20)
    np.random.seed(42)
    all_indices = np.arange(num_valid)
    np.random.shuffle(all_indices)
    split_point = int(0.8 * num_valid)
    train_idx = all_indices[:split_point]
    val_idx = all_indices[split_point:]
    
    results = {
        'curr_token': {
            'labels': torch.tensor(curr_token_labels, dtype=torch.long),
            'valid_indices': valid_indices,
            'train_idx': torch.tensor(train_idx, dtype=torch.long),
            'val_idx': torch.tensor(val_idx, dtype=torch.long),
            'num_classes': num_curr_classes
        },
        'prev_token': {
            'labels': torch.tensor(prev_token_labels, dtype=torch.long),
            'valid_indices': valid_indices,
            'train_idx': torch.tensor(train_idx, dtype=torch.long),
            'val_idx': torch.tensor(val_idx, dtype=torch.long),
            'num_classes': num_prev_classes
        },
        'pos_bucket': {
            'labels': torch.tensor(pos_buckets, dtype=torch.long),
            'valid_indices': valid_indices,
            'train_idx': torch.tensor(train_idx, dtype=torch.long),
            'val_idx': torch.tensor(val_idx, dtype=torch.long),
            'num_classes': num_pos_bucket_classes
        },
        'pos_tag': {
            'labels': torch.tensor(pos_tag_labels, dtype=torch.long),
            'valid_indices': valid_indices,
            'train_idx': torch.tensor(train_idx, dtype=torch.long),
            'val_idx': torch.tensor(val_idx, dtype=torch.long),
            'num_classes': num_pos_tag_classes
        }
    }
    
    return results


def fit_linear_probe(
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    num_classes: int,
    epochs: int = 25,
    lr: float = 1e-2,
    device: str = 'cuda'
) -> Tuple[torch.nn.Linear, float]:
    """
    Train a linear probe classifier.
    
    Args:
        X_train: Training features of shape (n_samples, feature_dim)
        y_train: Training labels of shape (n_samples,)
        X_val: Validation features of shape (n_val_samples, feature_dim)
        y_val: Validation labels of shape (n_val_samples,)
        num_classes: Number of output classes
        epochs: Number of training epochs
        lr: Learning rate
        device: Device to use ('cuda' or 'cpu')
    
    Returns:
        Tuple of (trained probe module, validation accuracy)
    """
    # Move data to device
    X_train = X_train.to(device)
    y_train = y_train.to(device)
    X_val = X_val.to(device)
    y_val = y_val.to(device)
    
    feature_dim = X_train.shape[1]
    
    # Initialize linear probe
    probe = torch.nn.Linear(feature_dim, num_classes).to(device)
    
    # Loss and optimizer
    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(probe.parameters(), lr=lr)
    
    # Training loop
    probe.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        logits = probe(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()
    
    # Evaluation
    probe.eval()
    with torch.no_grad():
        val_logits = probe(X_val)
        val_preds = torch.argmax(val_logits, dim=1)
        val_acc = (val_preds == y_val).float().mean().item()
    
    return probe, val_acc


def eval_frozen_probe(
    probe: torch.nn.Linear,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    device: str = 'cuda'
) -> float:
    """
    Evaluate a frozen linear probe.
    
    Args:
        probe: Trained linear probe module
        X_val: Validation features of shape (n_samples, feature_dim)
        y_val: Validation labels of shape (n_samples,)
        device: Device to use
    
    Returns:
        Validation accuracy as a float
    """
    # Move data to device
    X_val = X_val.to(device)
    y_val = y_val.to(device)
    
    # Ensure probe is on the correct device and in eval mode
    probe = probe.to(device)
    probe.eval()
    
    with torch.no_grad():
        val_logits = probe(X_val)
        val_preds = torch.argmax(val_logits, dim=1)
        val_acc = (val_preds == y_val).float().mean().item()
    
    return val_acc
