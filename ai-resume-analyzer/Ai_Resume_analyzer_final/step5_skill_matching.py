# PERSON 2 - STEP 5: Skill Matching & Feature Extraction

import os
import pandas as pd
import numpy as np
import re

# Configuration
input_folder = "cleaned_resumes"
skills_file = "skills_list.txt"
bert_folder = "bert_outputs"
output_folder = "ml_features"

# Validate inputs
if not os.path.exists(input_folder):
    print(f"ERROR: '{input_folder}' not found")
    exit()

if not os.path.exists(skills_file):
    print(f"ERROR: '{skills_file}' not found")
    exit()

if not os.path.exists(bert_folder):
    print(f"ERROR: '{bert_folder}' not found")
    exit()

os.makedirs(output_folder, exist_ok=True)

# Load skills list
with open(skills_file, 'r', encoding='utf-8') as f:
    skills_list = [line.strip().lower() for line in f if line.strip()]

print(f"Loaded {len(skills_list)} skills")

# Load BERT data
bert_info = pd.read_csv(f'{bert_folder}/resume_info.csv')
bert_embeddings = np.load(f'{bert_folder}/bert_embeddings.npy')
print(f"Loaded BERT data for {len(bert_info)} resumes")

# Skill categories
skill_categories = {
    'programming': ['python', 'java', 'javascript', 'c++', 'c#', 'php', 'ruby', 'go', 'rust'],
    'web': ['react', 'angular', 'vue', 'nodejs', 'django', 'flask', 'html', 'css'],
    'data_ml': ['machine learning', 'deep learning', 'tensorflow', 'pytorch', 'pandas', 'numpy'],
    'database': ['mysql', 'postgresql', 'mongodb', 'sql', 'oracle', 'redis'],
    'cloud': ['aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins'],
    'mobile': ['android', 'ios', 'react native', 'flutter']
}

def extract_skills(text, skills_list):
    text_lower = text.lower()
    matched_skills = []
    
    for skill in skills_list:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            matched_skills.append(skill)
    
    return matched_skills

def count_category_skills(matched_skills, skill_categories):
    category_counts = {}
    
    for category, category_skills in skill_categories.items():
        count = sum(1 for skill in matched_skills if skill in category_skills)
        category_counts[category] = count
    
    return category_counts

def extract_experience_years(text):
    text_lower = text.lower()
    
    patterns = [
        r'(\d+)\+?\s*years?\s+(?:of\s+)?experience',
        r'experience.*?(\d+)\+?\s*years?',
        r'(\d+)\+?\s*yrs?\s+(?:of\s+)?experience'
    ]
    
    for pattern in patterns:
        match = re.search(pattern, text_lower)
        if match:
            years = int(match.group(1))
            return min(years, 20)
    
    return 0

def calculate_text_quality(text):
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    avg_word_length = char_count / max(word_count, 1)
    unique_words = len(set(words))
    unique_ratio = unique_words / max(word_count, 1)
    
    return {
        'word_count': word_count,
        'unique_ratio': unique_ratio,
        'avg_word_length': avg_word_length
    }

# Process resumes
resume_files = sorted([f for f in os.listdir(input_folder) if f.endswith('.txt')])
total = len(resume_files)

print(f"Processing {total} resumes...")
print(f"First 3 files: {resume_files[:3]}")

all_features = []
skipped_short = 0
skipped_no_bert = 0

for i, filename in enumerate(resume_files, 1):
    path = os.path.join(input_folder, filename)
    
    try:
        with open(path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        
        if len(text) < 50:
            skipped_short += 1
            continue
        
        resume_id = filename.replace('_clean.txt', '').replace('resume_', '')
        
        # Convert to int to match BERT data type
        try:
            resume_id_int = int(resume_id)
        except ValueError:
            print(f"Cannot convert resume_id to int: {resume_id}")
            continue
        
        # Debug: Check BERT matching
        bert_idx = bert_info[bert_info['resume_id'] == resume_id_int].index
        if len(bert_idx) == 0:
            skipped_no_bert += 1
            if skipped_no_bert <= 3:
                print(f"No BERT match for resume_id: {resume_id_int} (filename: {filename})")
            continue
        bert_idx = bert_idx[0]
        
        matched_skills = extract_skills(text, skills_list)
        skill_count = len(matched_skills)
        category_counts = count_category_skills(matched_skills, skill_categories)
        experience_years = extract_experience_years(text)
        quality = calculate_text_quality(text)
        
        bert_embedding = bert_embeddings[bert_idx]
        embedding_norm = np.linalg.norm(bert_embedding)
        embedding_mean = bert_embedding.mean()
        embedding_std = bert_embedding.std()
        
        features = {
            'resume_id': resume_id_int,
            'filename': filename,
            'total_skills': skill_count,
            'programming_skills': category_counts.get('programming', 0),
            'web_skills': category_counts.get('web', 0),
            'data_ml_skills': category_counts.get('data_ml', 0),
            'database_skills': category_counts.get('database', 0),
            'cloud_skills': category_counts.get('cloud', 0),
            'mobile_skills': category_counts.get('mobile', 0),
            'experience_years': experience_years,
            'word_count': quality['word_count'],
            'unique_ratio': quality['unique_ratio'],
            'avg_word_length': quality['avg_word_length'],
            'bert_embedding_norm': embedding_norm,
            'bert_embedding_mean': embedding_mean,
            'bert_embedding_std': embedding_std,
            'skill_density': skill_count / max(quality['word_count'], 1) * 100,
            'has_programming': 1 if category_counts.get('programming', 0) > 0 else 0,
            'has_ml': 1 if category_counts.get('data_ml', 0) > 0 else 0,
            'has_cloud': 1 if category_counts.get('cloud', 0) > 0 else 0,
            'matched_skills': ', '.join(matched_skills[:20])
        }
        
        all_features.append(features)
        
        if i % 100 == 0:
            print(f"Processed: {i}/{total}")
    
    except Exception as e:
        print(f"Error with {filename}: {e}")

print(f"\nProcessing summary:")
print(f"  Total files: {total}")
print(f"  Skipped (too short): {skipped_short}")
print(f"  Skipped (no BERT match): {skipped_no_bert}")
print(f"  Successfully processed: {len(all_features)}")

if len(all_features) == 0:
    print("\nERROR: No features were extracted!")
    print("\nDebug info:")
    print(f"  BERT resume_ids (first 5): {bert_info['resume_id'].head().tolist()}")
    print(f"  Cleaned resume files (first 5): {resume_files[:5]}")
    print("\nPossible issues:")
    print("  1. Resume ID mismatch between step4 and step5")
    print("  2. All resume files are too short (<50 chars)")
    print("  3. File naming doesn't match expected pattern")
    exit()

df_features = pd.DataFrame(all_features)

print(f"\nDataFrame shape: {df_features.shape}")
print(f"Columns: {list(df_features.columns)}")

# Save results
df_features.to_csv(f'{output_folder}/resume_features.csv', index=False)

ml_columns = [
    'resume_id',
    'total_skills', 'programming_skills', 'web_skills', 'data_ml_skills',
    'database_skills', 'cloud_skills', 'mobile_skills',
    'experience_years', 'word_count', 'unique_ratio', 'avg_word_length',
    'bert_embedding_norm', 'bert_embedding_mean', 'bert_embedding_std',
    'skill_density', 'has_programming', 'has_ml', 'has_cloud'
]

# Verify all columns exist
missing_cols = [col for col in ml_columns if col not in df_features.columns]
if missing_cols:
    print(f"ERROR: Missing columns: {missing_cols}")
    exit()

df_ml = df_features[ml_columns].copy()
df_ml.to_csv(f'{output_folder}/ml_ready_features.csv', index=False)

print(f"Processed {len(df_features)} resumes")
print("Saved: resume_features.csv")
print("Saved: ml_ready_features.csv")
