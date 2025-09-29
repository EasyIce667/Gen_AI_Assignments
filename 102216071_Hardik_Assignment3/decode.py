from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

model = "gpt2"
tokenizer = AutoTokenizer.from_pretrained(model)
model = AutoModelForCausalLM.from_pretrained(model)


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)

# parameters
max_length = 100
temperature = 1.0 

# prompts
prompts = [
    "Beneath the ancient ruins",
    "A whisper in the storm",
    "The last day of the empire",
    "Dreams woven from stardust",
    "The secret language of trees"
]

# Decoding functions
def greedy_decode(prompt, max_length=max_length, temperature=temperature):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        temperature=temperature,
        do_sample=False
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def top_k_decode(prompt, max_length=max_length, temperature=temperature, k=50):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        temperature=temperature,
        top_k=k,
        do_sample=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

def top_p_decode(prompt, max_length=max_length, temperature=temperature, p=0.9):
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs,
        max_length=max_length,
        temperature=temperature,
        top_p=p,
        do_sample=True
    )
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# Generating and save outputs
import os
output_dir = "outputs"
os.makedirs(output_dir, exist_ok=True)

for i, prompt in enumerate(prompts):
    with open(os.path.join(output_dir, f"prompt_{i+1}_greedy.txt"), "w") as f:
        f.write(greedy_decode(prompt))
    with open(os.path.join(output_dir, f"prompt_{i+1}_topk_50.txt"), "w") as f:
        f.write(top_k_decode(prompt, k=50))
    with open(os.path.join(output_dir, f"prompt_{i+1}_topp_09.txt"), "w") as f:
        f.write(top_p_decode(prompt, p=0.9))
    with open(os.path.join(output_dir, f"prompt_{i+1}_topk_20.txt"), "w") as f:
        f.write(top_k_decode(prompt, k=20))
    with open(os.path.join(output_dir, f"prompt_{i+1}_topp_07.txt"), "w") as f:
        f.write(top_p_decode(prompt, p=0.7))

print("Text generation completed.")