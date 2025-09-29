from transformers import pipeline, AutoTokenizer
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
from datasets import load_dataset

dataset = load_dataset('imdb')
test_dataset = dataset['test'].shuffle(seed=42).select(range(500))

# loading finetuned model and tokenizer
tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
classifier = pipeline('sentiment-analysis', model='./fine_tuned_model', tokenizer=tokenizer, max_length=128, truncation=True)

# Prepare text inputs as a list of strings
test_texts = list(test_dataset['text']) 
predictions = [1 if pred['label'] == 'POSITIVE' else 0 for pred in classifier(test_texts)]
true_labels = test_dataset['label']

# Metrics
report = classification_report(true_labels, predictions, output_dict=True)
print("Classification Report:")
print(report)
# confusion matrix
cm = confusion_matrix(true_labels, predictions)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig('confusion_matrix.png')
plt.close()

epochs = [1.0, 2.0, 3.0]
val_losses = [0.4295, 0.5290, 0.6626]  #from epoch[1,2,3]
train_losses = [0.4326]  #final training loss

# Plot loss Curves
plt.figure(figsize=(8, 6))
plt.plot(epochs[:len(train_losses)], train_losses, label='Train Loss', marker='o')
plt.plot(epochs, val_losses, label='Val Loss', marker='o')  
plt.legend()
plt.title('Training and Validation Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.savefig('loss_plot.png')
plt.close()