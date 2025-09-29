import torch 
from transformers import GPT2Config, GPT2LMHeadModel

def create_model(vocab_size):
    config = GPT2Config(
        vocab_size=vocab_size,
        n_embd=128,
        n_layer=3,
        n_head=2,
        n_inner=512,
        bos_token_id=None,
        eos_token_id=None,
    )
    model = GPT2LMHeadModel(config)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model created with: {total_params} parameters")

    return model