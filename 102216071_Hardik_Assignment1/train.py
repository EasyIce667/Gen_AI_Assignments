from datasets import load_dataset
import re

# step1: data prepration
dataset = load_dataset("wikitext", "wikitext-2-raw-v1")

# data cleaning 
def clean_text(text):
    text = re.sub(r'[^a-zA-Z0-9\s.,!?]', '', text) #special chars
    text = re.sub(r'\s+', ' ', text) #extra space
    text = text.lower()
    return text.strip()

# preprocessing and combine texts
def preprocess(example):
    example['text'] = clean_text(example['text'])
    return example

dataset = dataset.map(preprocess, num_proc=4)
dataset = dataset.filter(lambda x: len(x['text']) > 0)

# train split 90/10
full_train = dataset['train']
split = full_train.train_test_split(test_size=0.1)
train_dataset = split['train']
val_dataset = split['test']

# saving for report
train_size = sum(len(text) for text in train_dataset['text']) / (1024*1024)
val_size = sum(len(text) for text in val_dataset['text']) / (1024*1024)
print(f"Train size: {train_size:.3f} MB, Val Size:{val_size:.3f} MB")


from transformers import AutoTokenizer
# step2: tokenization
tokenizer = AutoTokenizer.from_pretrained('gpt2')
tokenizer.pad_token = tokenizer.eos_token

def tokenize_fun(example):
    return tokenizer(example['text'], truncation = True,max_length= 128)

tokenized_train = train_dataset.map(tokenize_fun,batched = True,remove_columns=['text'])
tokenized_val = val_dataset.map(tokenize_fun,batched = True, remove_columns=['text'])

vocab_size = len(tokenizer)
print(f"Vocab size: {vocab_size}")

# step3: Model architecture 
from model import create_model
import torch
model = create_model(vocab_size)

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
model.to(device)


# step4: training objective(CLM)
from transformers import DataCollatorForLanguageModeling,Trainer,TrainingArguments
data_collator = DataCollatorForLanguageModeling(tokenizer = tokenizer, mlm=False)

training_args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=5,
    per_device_train_batch_size=18,
    per_device_eval_batch_size=16,
    eval_strategy="epoch",
    save_strategy= "epoch",
    logging_steps=100,
    learning_rate=5e-4,
    weight_decay=0.01,
    report_to="none",
)

trainer = Trainer(
    model = model,
    args = training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_val,
    data_collator=data_collator,
)

trainer.train()

# step5: monitoring and evaluation
import math
import matplotlib.pyplot as plt

history = trainer.state.log_history
train_loss = [log['loss'] for log in history if 'loss' in log]
val_loss = [log['eval_loss'] for log in history if 'eval_loss' in log]

plt.figure()
plt.plot(train_loss,label="Train Loss")
plt.plot(val_loss,label="val Loss")
plt.xlabel("steps")
plt.ylabel("Loss")
plt.legend()
plt.title("Training and Valadition Loss Curves")
plt.savefig("loss_plot.png")
print("loss plot saved")

if val_loss:
    final_val_loss = val_loss[-1]
    perplexity = math.exp(final_val_loss)
    print(f"Validation Perplexity:{perplexity:.2f}")


    
