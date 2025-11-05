"""
This script implements the training pipeline for fine-tuning LLaMA-3-8B with LoRA (Low-Rank Adaptation)
using the LLM2Vec approach with mixed attention patterns (50% bidirectional + 50% causal).

Key Components:
- Loads and extends LLaMA-3-8B tokenizer with CAD-specific special tokens
- Initializes LlamaBi model with flash attention for efficiency
- Configures LoRA for parameter-efficient fine-tuning
- Implements mixed attention training strategy
- Supports distributed training with DeepSpeed

Training Strategy:
- 50% samples: Bidirectional attention for masked token prediction (MNTP)
- 50% samples: Causal attention for autoregressive generation preservation
- Field-level hierarchical masking for CAD structured text
"""

import os
import sys
import torch
from datasets import Dataset
from transformers import AutoTokenizer, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, TaskType

# Add current directory to Python path for local module imports
sys.path.insert(0, os.path.dirname(__file__))

# Import custom modules for bidirectional LLaMA and data processing
from llama_bi import LlamaBi
from data_utils import make_sample, load_pkl_data  # Note: load_pkl_data is used but not imported in original code

# Configure project paths and environment
PROJ = "Your_Path/BiMaskCAD"
os.environ["HF_HOME"] = f"{PROJ}/hf_cache"

def initialize_tokenizer():
    """
    Initialize and configure the tokenizer with CAD-specific special tokens.
    
    Loads the base LLaMA-3-8B tokenizer and adds special tokens required for
    CAD hierarchical structure representation and masking.
    
    Returns:
        AutoTokenizer: Configured tokenizer instance
    """
    # Load base LLaMA-3-8B tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        f"{PROJ}/weights/Meta-Llama-3-8B", 
        use_fast=False  # Use slow tokenizer for better compatibility
    )
    
    # Add CAD-specific special tokens for hierarchical masking
    tokenizer.add_special_tokens({
        "additional_special_tokens": [
            "[MASK_L4]",    # Mask token for level-4 CAD hierarchies
            "<L4_START>",   # Start marker for hierarchical fields
            "<L4_END>"      # End marker for hierarchical fields
        ]
    })
    
    return tokenizer

def initialize_model(tokenizer):
    """
    Initialize the LLaMA model with bidirectional attention support.
    
    Loads the base LLaMA-3-8B model and extends it to support bidirectional
    attention patterns through the LlamaBi wrapper class.
    
    Args:
        tokenizer: Configured tokenizer instance
        
    Returns:
        LlamaBi: Model instance with bidirectional attention support
    """
    # Load base model with optimized configuration
    model = LlamaBi.from_pretrained(
        f"{PROJ}/weights/Meta-Llama-3-8B",
        torch_dtype=torch.bfloat16,          # Use bfloat16 for memory efficiency
        attn_implementation="flash_attention_2",  # Optimized attention implementation
        device_map="auto"                    # Automatic device placement
    )
    
    # Resize token embeddings to accommodate new special tokens
    model.resize_token_embeddings(len(tokenizer))
    
    return model

def configure_lora(model):
    """
    Configure LoRA (Low-Rank Adaptation) for parameter-efficient fine-tuning.
    
    Sets up LoRA to only train a small subset of parameters while keeping
    the majority of the pre-trained weights frozen.
    
    Args:
        model: Base model to apply LoRA to
        
    Returns:
        PeftModel: Model with LoRA adapters
    """
    # LoRA configuration for efficient fine-tuning
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,        # Causal language modeling task
        r=16,                                # Rank of adaptation matrices
        lora_alpha=32,                       # Scaling factor
        target_modules=["q_proj", "v_proj"], # Target attention projection layers
        lora_dropout=0.05,                   # Dropout for LoRA layers
        bias="none"                          # No bias terms in LoRA
    )
    
    # Apply LoRA to the base model
    lora_model = get_peft_model(model, peft_config)
    
    # Print trainable parameters information
    lora_model.print_trainable_parameters()
    
    return lora_model

def load_training_data(tokenizer):
    """
    Load and prepare training, validation, and test datasets.
    
    Processes CAD structured text data with hierarchical masking and
    converts to Hugging Face Dataset format for training.
    
    Args:
        tokenizer: Tokenizer for processing text data
        
    Returns:
        tuple: (train_dataset, val_records, test_records)
    """
    # Load processed data with hierarchical masking
    train_records = load_pkl_data(tok, f"{PROJ}/data/train.pkl")
    val_records   = load_pkl_data(tok, f"{PROJ}/data/val.pkl")
    test_records  = load_pkl_data(tok, f"{PROJ}/data/test.pkl")
    
    # Convert to Hugging Face Dataset format
    train_dataset = Dataset.from_list(train_records)
    
    return train_dataset, val_records, test_records

def configure_training_args():
    """
    Configure training arguments for the fine-tuning process.
    
    Sets up training hyperparameters, optimization strategy, and
    checkpointing configuration.
    
    Returns:
        TrainingArguments: Configured training arguments
    """
    training_args = TrainingArguments(
        # Output directory for checkpoints and logs
        output_dir=f"{PROJ}/outputs/llama3-cad-lora",
        
        # Batch size and gradient accumulation
        per_device_train_batch_size=4,       # Batch size per device
        gradient_accumulation_steps=8,       # Effective batch size = 4 * 8 = 32
        
        # Training duration
        num_train_epochs=3,                  # Number of training epochs
        
        # Optimization
        learning_rate=2e-4,                 # Learning rate for fine-tuning
        bf16=True,                          # Use bfloat16 precision
        
        # Logging and checkpointing
        logging_steps=10,                   # Log every 10 steps
        save_strategy="epoch",              # Save checkpoint after each epoch
        
        # Distributed training
        ddp_find_unused_parameters=False,   # Optimize for distributed training
        
        # Disable external logging
        report_to=None
    )
    
    return training_args

def main():
    """
    Main training execution function.
    
    Orchestrates the complete training pipeline from initialization
    through model training and saving.
    """
    
    # Step 1: Initialize tokenizer with CAD special tokens
    print("Initializing tokenizer...")
    tokenizer = initialize_tokenizer()
    
    # Step 2: Initialize base model with bidirectional support
    print("Initializing model with bidirectional attention...")
    model = initialize_model(tokenizer)
    
    # Step 3: Configure LoRA for parameter-efficient fine-tuning
    print("Applying LoRA configuration...")
    model = configure_lora(model)
    
    # Step 4: Load and prepare training data
    print("Loading training data...")
    train_dataset, val_records, test_records = load_training_data(tokenizer)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_records)}")
    print(f"Test samples: {len(test_records)}")
    
    # Step 5: Configure training arguments
    print("Configuring training arguments...")
    training_args = configure_training_args()
    
    # Step 6: Initialize trainer and start training
    print("Starting model training...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset
    )
    
    # Execute training
    trainer.train()
    
    # Step 7: Save trained model and tokenizer
    print("Saving trained model and tokenizer...")
    trainer.save_model(f"{PROJ}/outputs/llama3-cad-lora")
    tokenizer.save_pretrained(f"{PROJ}/outputs/llama3-cad-lora")
    
    print("Training completed successfully!")
    print(f"Model saved to: {PROJ}/outputs/llama3-cad-lora")

# Fix: The original code uses load_pkl_data but imports only make_sample
# We need to import load_pkl_data or fix the function call
from data_utils import load_pkl_data  # Add this import

# Initialize tokenizer globally for data loading functions
tok = initialize_tokenizer()

if __name__ == "__main__":
    main()