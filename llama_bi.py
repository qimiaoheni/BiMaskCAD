"""
llama_bi.py: Extended LLaMA model with 3D bidirectional attention mask support

This module extends the standard LLaMAForCausalLM class to support custom 3D attention masks
that enable both bidirectional attention (for masked token prediction) and causal attention
(for autoregressive generation) within the same model.

Key Features:
- Supports 3D attention masks for hierarchical masking in CAD structured text
- Maintains compatibility with standard 2D attention masks
- Enables mixed attention patterns (bidirectional + causal) for training
- Preserves original LLaMA functionality when 3D masks are not provided
"""

from transformers import LlamaForCausalLM
import torch
import torch.nn.functional as F


class LlamaBi(LlamaForCausalLM):
    """
    Extended LLaMA model with 3D bidirectional attention mask support.
    
    This class enhances the standard LLaMA causal language model to handle custom
    3D attention masks, enabling flexible attention patterns including:
    - Standard causal attention (for generation)
    - Bidirectional attention within masked regions (for MNTP tasks)
    - Mixed attention patterns as described in the LLM2Vec approach
    
    The model automatically detects 3D attention masks (shape: [batch_size, 1, seq_len, seq_len])
    and uses them to override the default causal attention pattern.
    """
    
    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        """
        Forward pass with support for 3D attention masks.
        
        This method extends the standard forward pass to handle 3D attention masks
        that enable bidirectional attention within specified regions while maintaining
        causal attention elsewhere.
        
        Args:
            input_ids (torch.LongTensor, optional): Input token IDs of shape [batch_size, seq_len]
            attention_mask (torch.Tensor, optional): Attention mask of shape:
                - 2D: [batch_size, seq_len] for standard causal attention
                - 3D: [batch_size, 1, seq_len, seq_len] for custom attention patterns
            labels (torch.LongTensor, optional): Target labels for training of shape [batch_size, seq_len]
            **kwargs: Additional arguments passed to the base model
            
        Returns:
            dict or model output: Contains loss and logits when labels are provided,
                otherwise returns the standard model output
            
        Note:
            When a 3D attention mask is detected, the method computes loss using shifted
            logits and labels to align with causal language modeling objectives while
            benefiting from bidirectional context during training.
        """
        # Check if a 3D attention mask is provided (custom bidirectional pattern)
        if attention_mask is not None and attention_mask.dim() == 3:
            # Use the custom attention mask for the model forward pass
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
            
            # Get logits from the model's last hidden state
            logits = self.lm_head(outputs.last_hidden_state)
            
            # Calculate loss if labels are provided (training mode)
            if labels is not None:
                # Shift logits and labels for causal language modeling
                # We predict the next token given all previous tokens
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                
                # Compute cross-entropy loss, ignoring tokens with value -100
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1), 
                    ignore_index=-100
                )
                
                # Return both loss and logits for training
                return {"loss": loss, "logits": logits}
            
            # Return only logits when not in training mode
            return {"logits": logits}
        
        # Fall back to standard LLaMA forward pass for 2D attention masks
        return super().forward(
            input_ids=input_ids, 
            attention_mask=attention_mask,
            labels=labels, 
            **kwargs
        )