
# PERSON 2 - STEP 4: Extract BERT Features from Resumes

import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

print("Loading required libraries...")

try:
    from transformers import BertTokenizer, BertModel
    import torch
    print("Libraries loaded successfully")
except ImportError:
    print("ERROR: Required libraries not installed")
    print("Install with: pip install transformers torch")
    exit()

# Configuration
input_folder = "cleaned_resumes"
output_folder = "bert_outputs"

# Validate inputs
if not os.path.exists(input_folder):
    print(f"ERROR: '{input_folder}' folder not found")
    exit()

os.makedirs(output_folder, exist_ok=True)

# Load BERT model
print("Loading BERT model...")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
model = BertModel.from_pretrained('bert-base-uncased')
model.eval()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
print(f"Using device: {device}")

def get_bert_embedding(text, max_length=512):
    try:
        inputs = tokenizer(
            text,
            return_tensors='pt',
            max_length=max_length,
            truncation=True,
            padding='max_length'
        )
        
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        return embedding.flatten()
    
    except Exception as e:
        return np.zeros(768)

# Process resumes
resume_files = sorted([f for f in os.listdir(input_folder) if f.endswith('.txt')])
total = len(resume_files)

print(f"Processing {total} resumes...")

results = []

for i, filename in enumerate(resume_files, 1):
    path = os.path.join(input_folder, filename)
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        
        if len(text) < 50:
            continue
        
        resume_id = filename.replace('_clean.txt', '').replace('resume_', '')
        embedding = get_bert_embedding(text)
        word_count = len(text.split())
        char_count = len(text)
        
        result = {
            'resume_id': resume_id,
            'filename': filename,
            'word_count': word_count,
            'char_count': char_count,
            'embedding': embedding
        }
        results.append(result)
        
        if i % 50 == 0:
            print(f"Processed: {i}/{total}")
    
    except Exception as e:
        print(f"Error with {filename}")

print(f"Completed: {len(results)} resumes processed")

# Save results
df_results = pd.DataFrame(results)

basic_info = df_results[['resume_id', 'filename', 'word_count', 'char_count']].copy()
basic_info.to_csv(f'{output_folder}/resume_info.csv', index=False)

embeddings_matrix = np.vstack(df_results['embedding'].values)
embeddings_df = pd.DataFrame(
    embeddings_matrix,
    columns=[f'bert_dim_{i}' for i in range(768)]
)
embeddings_df.insert(0, 'resume_id', df_results['resume_id'].values)
embeddings_df.to_csv(f'{output_folder}/bert_embeddings.csv', index=False)

np.save(f'{output_folder}/bert_embeddings.npy', embeddings_matrix)

print("Saved: resume_info.csv")
print("Saved: bert_embeddings.csv")
print("Saved: bert_embeddings.npy")
