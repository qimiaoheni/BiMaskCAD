"""
data_utils.py: Data processing utilities for hierarchical CAD structured text

This module provides functions for processing CAD structured text data with hierarchical
masking strategies, supporting the LLM2Vec approach with mixed attention patterns.

Key Functions:
- make_sample: Creates training samples with hierarchical field-level masking
- load_pkl_data: Loads and processes pickle-formatted CAD data

The module implements the hierarchical masking strategy where entire CAD construction
hierarchies (fields) are masked rather than individual tokens, enabling the model
to learn structural relationships between different CAD components.
"""

import random
import torch
import pickle


def make_sample(tokenizer, line, max_mask=2):
    """
    Create a training sample with hierarchical field-level masking for CAD structured text.
    
    This function processes a single line of CAD structured text and applies field-level
    masking according to the hierarchical structure of CAD models. It identifies complete
    hierarchical fields (e.g., curves, loops, faces) and masks entire fields rather than
    random tokens, preserving the structural integrity of CAD sequences.
    
    Args:
        tokenizer: Tokenizer instance for encoding/decoding text
        line (str): A single line of CAD structured text containing hierarchical markers
        max_mask (int, optional): Maximum number of fields to mask per sample. Defaults to 2.
        
    Returns:
        dict or None: Dictionary containing:
            - input_ids: Token IDs with masked fields
            - attention_mask: 3D attention mask for mixed attention patterns
            - labels: Target labels for training (-100 for non-masked tokens)
        Returns None if no valid hierarchical fields are found.
        
    Example:
        >>> sample = make_sample(tokenizer, "<L4_START>curve_data<L4_END> other_content")
        >>> print(sample.keys())
        dict_keys(['input_ids', 'attention_mask', 'labels'])
    """
    # Tokenize the input line into token IDs
    tokens = tokenizer.encode(line)
    L = len(tokens)  # Sequence length
    
    # Identify hierarchical field boundaries (start and end indices)
    st_ed = []  # List to store (start_index, end_index) tuples for each field
    in_field = False  # Flag to track if we're inside a hierarchical field
    
    # Scan through tokens to find hierarchical field boundaries
    for i, t in enumerate(tokens):
        # Check for field start marker (e.g., <L4_START>)
        if t == tokenizer.convert_tokens_to_ids("<L4_START>"):
            st = i  # Record start position
            in_field = True  # Mark that we're inside a field
        # Check for field end marker (e.g., <L4_END>) when inside a field
        elif t == tokenizer.convert_tokens_to_ids("<L4_END>") and in_field:
            ed = i  # Record end position
            in_field = False  # Mark that we've exited the field
            # Store the field boundaries (inclusive of end token)
            st_ed.append((st, ed + 1))
    
    # Return None if no hierarchical fields are found in the sequence
    if not st_ed:
        return None
    
    # Calculate number of fields to mask (proportional to total fields, capped at max_mask)
    k = min(max_mask, max(1, int(len(st_ed) * 0.15)))  # Mask ~15% of fields, at least 1
    
    # Randomly select which fields to mask
    mask_fields = random.sample(st_ed, k=k)
    
    # Create a list of all token indices that belong to masked fields
    mask_spans = [i for s, e in mask_fields for i in range(s, e)]
    
    # Create input sequence with masked tokens
    input_ids = tokens.copy()  # Start with original tokens
    for i in mask_spans:
        # Replace tokens in masked fields with special mask token
        input_ids[i] = tokenizer.convert_tokens_to_ids("[MASK_L4]")
    
    # Create labels for training (only predict masked tokens)
    labels = [-100] * L  # Initialize with -100 (ignore for loss calculation)
    for i in mask_spans:
        labels[i] = tokens[i]  # Set label to original token for masked positions
    
    # Create 3D attention mask for mixed attention patterns
    # Start with causal attention mask (lower triangular)
    attn = torch.tril(torch.ones(L, L)).bool()
    
    # Modify attention pattern for masked fields to allow bidirectional attention
    for s, e in mask_fields:
        # Allow tokens in masked field to attend to all other tokens
        attn[s:e, :] = True  # Rows: masked field can attend to all columns
        attn[:, s:e] = True  # Columns: all tokens can attend to masked field
    
    # Add batch dimension for compatibility with transformer models
    attn = attn.unsqueeze(0)  # Shape: [1, L, L] -> will be broadcast to [batch_size, 1, L, L]
    
    return {
        "input_ids": input_ids,
        "attention_mask": attn, 
        "labels": labels
    }


def load_pkl_data(tokenizer, pkl_path, max_samples=None):
    """
    Load and process CAD data from pickle files with hierarchical masking.
    
    This function loads CAD structured text data from pickle files and processes
    each line to create training samples with hierarchical field-level masking.
    It supports limiting the number of samples for debugging or quick testing.
    
    Args:
        tokenizer: Tokenizer instance for encoding/decoding text
        pkl_path (str): Path to the pickle file containing CAD data
        max_samples (int, optional): Maximum number of samples to load. 
                                   If None, load all samples. Defaults to None.
                                   
    Returns:
        list: List of dictionaries, each representing a training sample with:
            - input_ids: Masked token sequences
            - attention_mask: 3D attention masks
            - labels: Training targets
            
    Example:
        >>> data = load_pkl_data(tokenizer, "data/train.pkl", max_samples=1000)
        >>> len(data)
        1000
    """
    # Load data from pickle file
    with open(pkl_path, "rb") as f:
        lines = pickle.load(f)
    
    # Limit number of samples if specified (for debugging or quick testing)
    if max_samples:
        lines = lines[:max_samples]
    
    # Process each line to create training samples
    records = []
    for line in lines:
        sample = make_sample(tokenizer, line)
        if sample:  # Only add valid samples (those containing hierarchical fields)
            records.append(sample)
    
    return records