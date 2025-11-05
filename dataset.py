"""
This module defines the CADDataset class for handling CAD sequence data loading and preprocessing.
It supports both generation and infill tasks for training large language models on CAD data.
"""

import os
import random
import pickle
import torch
from torch.utils.data import Dataset
from transformers import LlamaTokenizer

# Constants for tokenization
IGNORE_INDEX = -100
MAX_LENGTH = 2048
DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"


class CADDataset(Dataset):
    """
    A PyTorch Dataset class for handling CAD sequence data.
    
    This dataset loads CAD sequences from pickle files and prepares them for training
    language models on CAD generation and infill tasks.
    """
    
    def __init__(self, pickle_fn, llama_tokenizer=None):
        """
        Initialize the CADDataset.
        
        Args:
            pickle_fn (str): Path to the pickle file containing CAD sequences
            llama_tokenizer (LlamaTokenizer, optional): Tokenizer for processing text sequences
        """
        if not os.path.exists(pickle_fn):
            raise ValueError(f"{pickle_fn} does not exist")
        
        # Load CAD sequences from pickle file
        self.inputs = pickle.load(open(pickle_fn, "rb"))
        self.llama_tokenizer = llama_tokenizer

    def __len__(self):
        """
        Return the number of samples in the dataset.
        
        Returns:
            int: Number of CAD sequences in the dataset
        """
        return len(self.inputs)

    def __getitem__(self, index):
        """
        Get a single sample from the dataset.
        
        Args:
            index (int): Index of the sample to retrieve
            
        Returns:
            dict: Tokenized CAD sequence with input_ids and labels
        """
        if not 0 <= index < len(self.inputs):
            raise ValueError(f"Index {index} out of range")
        
        val = self.inputs[index]
        val = self.tokenize(val)
        return val

    def tokenize(self, input_str):
        """
        Tokenize a CAD sequence string and prepare it for training.
        
        Randomly selects between generation task (66% probability) and infill task.
        
        Args:
            input_str (str): Raw CAD sequence string
            
        Returns:
            dict: Dictionary containing tokenized input_ids and labels
        """
        # Randomly choose between generation and infill tasks
        if random.random() < 0.66:
            tokens = self.generation_task(input_str)
        else:
            tokens = self.infill_task(input_str)
        
        # Prepare input_ids and labels
        input_ids = labels = tokens.input_ids[0]
        input_id_lens = label_lens = (
            tokens.input_ids.ne(self.llama_tokenizer.pad_token_id).sum().item()
        )
        
        return dict(
            input_ids=input_ids,
            input_id_lens=input_id_lens,
            labels=labels,
            label_lens=label_lens,
        )

    def generation_task(self, input_str):
        """
        Tokenize input for generation task (predicting entire sequence).
        
        Args:
            input_str (str): CAD sequence string for generation
            
        Returns:
            BatchEncoding: Tokenized sequence with attention masks
        """
        tokens = self.llama_tokenizer(
            input_str,
            max_length=MAX_LENGTH,
            return_tensors="pt",
            truncation=True,
        )
        return tokens

    def infill_task(self, input_str):
        """
        Tokenize input for infill task (predicting masked parts).
        
        Args:
            input_str (str): CAD sequence string with masked sections
            
        Returns:
            BatchEncoding: Tokenized sequence with attention masks
        """
        tokens = self.llama_tokenizer(
            input_str,
            max_length=MAX_LENGTH,
            return_tensors="pt",
            truncation=True,
        )
        return tokens


if __name__ == "__main__":
    """
    Test script for verifying dataset functionality.
    """
    # Initialize dataset with sample data
    dataset = CADDataset(
        "val.pkl",
        llama_tokenizer=LlamaTokenizer.from_pretrained(
            "meta-llama/Llama-2-7b-hf",
            model_max_length=MAX_LENGTH,
            padding_side="right",
            use_fast=False,
            pad_token=DEFAULT_PAD_TOKEN,
        ),
    )
    
    # Print dataset information
    print(f"Dataset size: {len(dataset)}")
    print(f"Sample item: {dataset[20]}")