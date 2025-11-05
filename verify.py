"""
This script provides a quick verification and testing interface for the merged model
to ensure proper functionality after training and weight merging. It demonstrates the model's
capability to generate CAD structured text with hierarchical control.

Key Features:
- Loads the merged model and tokenizer for inference
- Demonstrates hierarchical masking and generation
- Provides a simple interface for model validation
- Supports both deterministic and stochastic generation

Usage:
python verify.py
"""

import torch
from transformers import LlamaForCausalLM, AutoTokenizer


def initialize_model_and_tokenizer(model_path):
    """
    Initialize the merged model and tokenizer for inference.
    
    This function loads the fine-tuned model that has been merged with LoRA weights,
    along with the corresponding tokenizer that includes CAD-specific special tokens.
    
    Args:
        model_path (str): Path to the merged model directory
        
    Returns:
        tuple: (tokenizer, model) initialized instances
    """
    print("🔧 Initializing model and tokenizer...")
    
    # Load tokenizer with CAD-specific special tokens
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    # Load the merged model with optimized settings
    model = LlamaForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,  # Use bfloat16 for memory efficiency
        device_map="auto"            # Automatic device placement (CPU/GPU)
    )
    
    print("✅ Model and tokenizer loaded successfully!")
    return tokenizer, model


def prepare_input_prompt(tokenizer, prompt_text):
    """
    Prepare the input prompt for model inference.
    
    Tokenizes the input prompt and moves it to the same device as the model.
    The prompt demonstrates hierarchical CAD structure with masking.
    
    Args:
        tokenizer: Tokenizer instance for encoding
        prompt_text (str): Input prompt with hierarchical markers
        
    Returns:
        dict: Tokenized inputs ready for model inference
    """
    print("Preparing input prompt...")
    print(f"   Prompt: {prompt_text}")
    
    # Tokenize the prompt and prepare for model input
    inputs = tokenizer(
        prompt_text, 
        return_tensors="pt"  # Return PyTorch tensors
    ).to(model.device)       # Move to same device as model
    
    return inputs


def generate_cad_sequence(model, tokenizer, inputs, generation_params):
    """
    Generate CAD structured text using the fine-tuned model.
    
    This function performs the actual generation using the model's
    generate method with specified parameters for controlled output.
    
    Args:
        model: Loaded model instance
        tokenizer: Tokenizer for decoding
        inputs (dict): Tokenized input prompt
        generation_params (dict): Parameters for text generation
        
    Returns:
        str: Generated CAD sequence with special tokens
    """
    print("🎯 Generating CAD sequence...")
    
    # Set model to evaluation mode for inference
    model.eval()
    
    # Perform generation without gradient computation
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=generation_params["max_new_tokens"],
            do_sample=generation_params["do_sample"],
            top_p=generation_params["top_p"],
            pad_token_id=tokenizer.eos_token_id,  # Use EOS for padding
            temperature=0.7,                      # Control randomness
            repetition_penalty=1.1                # Reduce repetition
        )
    
    # Decode the generated tokens back to text
    generated_text = tokenizer.decode(
        outputs[0], 
        skip_special_tokens=False  # Keep special tokens for CAD structure
    )
    
    return generated_text


def main():
    """
    Main execution function for model verification.
    
    Orchestrates the complete verification workflow from model loading
    through generation and result display.
    """
    
    # Configuration
    MODEL_PATH = "Your_Path/BiMaskCAD/weights/llama3-cad-merged"
    
    # Example prompt demonstrating hierarchical CAD structure
    # This prompt shows a body → surface → loop hierarchy with a masked level 4 component
    PROMPT_TEXT = "<L1>body<L2>surface<L3>loop<L4_START>[MASK_L4]<L4_END>"
    
    # Generation parameters
    GENERATION_PARAMS = {
        "max_new_tokens": 50,    # Maximum tokens to generate
        "do_sample": True,       # Enable stochastic sampling
        "top_p": 0.95           # Nucleus sampling parameter
    }
    
    try:
        # Step 1: Initialize model and tokenizer
        tokenizer, model = initialize_model_and_tokenizer(MODEL_PATH)
        
        # Step 2: Prepare input prompt
        inputs = prepare_input_prompt(tokenizer, PROMPT_TEXT)
        
        # Step 3: Generate CAD sequence
        generated_text = generate_cad_sequence(model, tokenizer, inputs, GENERATION_PARAMS)
        
        # Step 4: Display results
        print("\n" + "=" * 50)
        print("VERIFICATION RESULTS")
        print("=" * 50)
        print(f"Input Prompt: {PROMPT_TEXT}")
        print(f"Generated Output: {generated_text}")
        print(f"Generated Length: {len(generated_text)} characters")
        print(f"Token Count: {len(inputs['input_ids'][0])} input tokens")
        
        # Additional analysis
        print("\n🔍 Output Analysis:")
        if "[MASK_L4]" not in generated_text:
            print("Mask token successfully replaced")
        else:
            print("Mask token still present in output")
            
        # Check for hierarchical structure preservation
        if all(marker in generated_text for marker in ["<L1>", "<L2>", "<L3>", "<L4_START>", "<L4_END>"]):
            print("Hierarchical structure maintained")
        else:
            print("Hierarchical markers may be incomplete")
            
        print("\n✅ Verification completed successfully!")
        
    except Exception as e:
        print(f"Error during verification: {e}")
        raise


# Enhanced version with multiple test cases
def run_comprehensive_verification():
    """
    Run comprehensive verification with multiple test cases.
    
    Tests the model with different types of CAD prompts to ensure
    robust performance across various hierarchical structures.
    """
    test_cases = [
        # Basic hierarchical structure
        "<L1>body<L2>surface<L3>loop<L4_START>[MASK_L4]<L4_END>",
        
        # Multiple masked fields
        "<L1>body<L2>surface<L3>loop<L4_START>[MASK_L4]<L4_END><L3>face<L4_START>[MASK_L4]<L4_END>",
        
        # Complex nested structure
        "<L1>assembly<L2>component<L3>feature<L4_START>[MASK_L4]<L4_END>",
    ]
    
    print("Running Comprehensive Verification")
    print("=" * 50)
    
    tokenizer, model = initialize_model_and_tokenizer(
        "Your_Path/BiMaskCAD/weights/llama3-cad-merged"
    )
    
    for i, prompt in enumerate(test_cases, 1):
        print(f"\nTest Case {i}: {prompt}")
        
        inputs = prepare_input_prompt(tokenizer, prompt)
        generated = generate_cad_sequence(
            model, tokenizer, inputs, 
            {"max_new_tokens": 50, "do_sample": True, "top_p": 0.95}
        )
        
        print(f"   Generated: {generated[:100]}...")  # Show first 100 chars


if __name__ == "__main__":
    # Run the main verification
    main()
    
    # Uncomment to run comprehensive tests
    # run_comprehensive_verification()