"""
This script merges the LoRA (Low-Rank Adaptation) adapter weights with the base LLaMA model
to create a consolidated model that can be used for inference without requiring the original
LoRA configuration. This is essential for deploying the fine-tuned model in production environments.

Key Functionality:
- Loads the base LLaMA-3-8B model and the trained LoRA adapter
- Merges LoRA weights into the base model architecture
- Saves the merged model and tokenizer for standalone deployment
- Maintains the bidirectional attention capabilities of the LlamaBi model

Usage:
- Run after training completes to create a production-ready model
- The merged model can be loaded directly without Peft configuration
"""

import os
import torch  # Added missing import for torch
from transformers import LlamaForCausalLM, AutoTokenizer
from peft import PeftModel

# Configure project paths and environment variables
PROJ = "Your_Project_Path"
os.environ["HF_HOME"] = f"{PROJ}/hf_cache"

def merge_lora_weights():
    """
    Merge LoRA adapter weights with the base LLaMA model.
    
    This function performs the critical step of combining the pre-trained base model
    with the fine-tuned LoRA adapter weights to create a single, deployable model
    that incorporates all the learned adaptations from the CAD training process.
    
    Steps:
    1. Load the original base LLaMA-3-8B model
    2. Load the trained LoRA adapter weights
    3. Merge the adapter weights into the base model
    4. Save the merged model and tokenizer
    
    Returns:
        None
    """
    print("Starting LoRA weight merging process...")
    
    # Step 1: Load the base LLaMA-3-8B model
    # This is the original pre-trained model without any fine-tuning
    print("Loading base LLaMA-3-8B model...")
    base = LlamaForCausalLM.from_pretrained(
        f"{PROJ}/weights/Meta-Llama-3-8B",
        torch_dtype=torch.bfloat16  # Maintain bfloat16 precision for consistency
    )
    
    # Step 2: Load the LoRA adapter trained on CAD data
    # The adapter contains the fine-tuned weights that capture CAD-specific patterns
    print("Loading LoRA adapter weights...")
    lora = PeftModel.from_pretrained(
        base, 
        f"{PROJ}/outputs/llama3-cad-lora"
    )
    
    # Step 3: Merge LoRA weights into the base model
    # This creates a single model that combines pre-trained knowledge with CAD-specific adaptations
    print("Merging LoRA weights with base model...")
    merged = lora.merge_and_unload()
    
    # Step 4: Save the merged model for future use
    # The merged model can be loaded directly without Peft configuration
    print("Saving merged model...")
    merged.save_pretrained(f"{PROJ}/weights/llama3-cad-merged")
    
    # Step 5: Load and save the corresponding tokenizer
    # The tokenizer includes CAD-specific special tokens added during training
    print("Saving tokenizer...")
    tok = AutoTokenizer.from_pretrained(f"{PROJ}/outputs/llama3-cad-lora")
    tok.save_pretrained(f"{PROJ}/weights/llama3-cad-merged")
    
    print("LoRA weight merging completed successfully!")
    print(f"Merged model saved to: {PROJ}/weights/llama3-cad-merged")

def main():
    """
    Main execution function for the merging process.
    
    Orchestrates the complete weight merging workflow and provides
    status updates throughout the process.
    """
    
    try:
        merge_lora_weights()
        
        # Print summary information
        print("\nMerge Summary:")
        print(f"   Base Model: {PROJ}/weights/Meta-Llama-3-8B")
        print(f"   LoRA Adapter: {PROJ}/outputs/llama3-cad-lora")
        print(f"   Output: {PROJ}/weights/llama3-cad-merged")
        print(f"   Precision: bfloat16")
        
    except Exception as e:
        print(f"Error during model merging: {e}")
        raise

if __name__ == "__main__":
    main()