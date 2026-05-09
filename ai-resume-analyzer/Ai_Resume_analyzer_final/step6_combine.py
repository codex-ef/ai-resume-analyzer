# PERSON 2 - STEP 6: Combine All Features & Create Labels

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import os
import pickle

# Configuration
ml_folder = "ml_features"
output_folder = "final_dataset"

# Validate inputs
if not os.path.exists(ml_folder):
    print("ERROR: Run step5_skill_matching.py first")
    exit()

os.makedirs(output_folder, exist_ok=True)

# Load features
print("Loading features from step 5...")
df_features = pd.read_csv(f'{ml_folder}/ml_ready_features.csv')
print(f"Loaded {len(df_features)} resumes")
print(f"Columns: {list(df_features.columns)}")

# Verify required columns exist
required_cols = [
    'resume_id', 'total_skills', 'programming_skills', 'web_skills', 'data_ml_skills',
    'database_skills', 'cloud_skills', 'mobile_skills', 'experience_years', 
    'word_count', 'unique_ratio', 'avg_word_length', 'bert_embedding_norm', 
    'bert_embedding_mean', 'bert_embedding_std', 'skill_density', 
    'has_programming', 'has_ml', 'has_cloud'
]

missing = [col for col in required_cols if col not in df_features.columns]
if missing:
    print(f"ERROR: Missing columns: {missing}")
    exit()

print("All required columns present")

# Create quality scores
def calculate_quality_score(row):
    score = 0
    
    # Skills score (40 points max)
    skills_score = min(row['total_skills'] * 2, 40)
    score += skills_score
    
    # Experience score (20 points max)
    exp_score = min(row['experience_years'] * 4, 20)
    score += exp_score
    
    # Diversity score (20 points max)
    categories = [
        row['programming_skills'] > 0,
        row['web_skills'] > 0,
        row['data_ml_skills'] > 0,
        row['database_skills'] > 0,
        row['cloud_skills'] > 0
    ]
    diversity = sum(categories) * 4
    score += diversity
    
    # Text quality score (10 points max)
    if row['word_count'] >= 100:
        score += 5
    if row['unique_ratio'] >= 0.5:
        score += 5
    
    # BERT quality score (10 points max)
    if row['bert_embedding_norm'] > 20:
        score += 5
    if row['bert_embedding_std'] > 0.1:
        score += 5
    
    return min(score, 100)

df_features['quality_score'] = df_features.apply(calculate_quality_score, axis=1)

print(f"Average quality score: {df_features['quality_score'].mean():.1f}")

# Create categorical labels
def score_to_category(score):
    if score >= 70:
        return 'Excellent'
    elif score >= 50:
        return 'Good'
    elif score >= 30:
        return 'Average'
    else:
        return 'Poor'

df_features['quality_category'] = df_features['quality_score'].apply(score_to_category)

# Create numeric labels
category_map = {'Poor': 0, 'Average': 1, 'Good': 2, 'Excellent': 3}
df_features['quality_label'] = df_features['quality_category'].map(category_map)

print("\nLabel Distribution:")
label_dist = df_features['quality_category'].value_counts().sort_index()
for category, count in label_dist.items():
    pct = (count / len(df_features)) * 100
    print(f"  {category}: {count} ({pct:.1f}%)")

# Prepare features for MLP
feature_columns = [
    'total_skills', 'programming_skills', 'web_skills', 'data_ml_skills',
    'database_skills', 'cloud_skills', 'mobile_skills',
    'experience_years', 'word_count', 'unique_ratio', 'avg_word_length',
    'bert_embedding_norm', 'bert_embedding_mean', 'bert_embedding_std',
    'skill_density', 'has_programming', 'has_ml', 'has_cloud'
]

X = df_features[feature_columns].copy()
y = df_features['quality_label'].copy()

# Normalize features
print("\nNormalizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled_df = pd.DataFrame(X_scaled, columns=feature_columns)
X_scaled_df.insert(0, 'resume_id', df_features['resume_id'].values)

# Save results
df_full = df_features.copy()
df_full.to_csv(f'{output_folder}/complete_dataset.csv', index=False)

X_scaled_df.to_csv(f'{output_folder}/X_scaled.csv', index=False)

y_df = pd.DataFrame({
    'resume_id': df_features['resume_id'],
    'quality_label': y,
    'quality_category': df_features['quality_category'],
    'quality_score': df_features['quality_score']
})
y_df.to_csv(f'{output_folder}/y_labels.csv', index=False)

with open(f'{output_folder}/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("\nSaved: complete_dataset.csv")
print("Saved: X_scaled.csv")
print("Saved: y_labels.csv")
print("Saved: scaler.pkl")

# Feature descriptions
descriptions = {
    'total_skills': 'Total number of skills found',
    'programming_skills': 'Count of programming languages',
    'web_skills': 'Count of web development skills',
    'data_ml_skills': 'Count of ML/Data Science skills',
    'database_skills': 'Count of database skills',
    'cloud_skills': 'Count of cloud/DevOps skills',
    'mobile_skills': 'Count of mobile development skills',
    'experience_years': 'Years of experience extracted',
    'word_count': 'Total words in resume',
    'unique_ratio': 'Ratio of unique words',
    'avg_word_length': 'Average word length',
    'bert_embedding_norm': 'BERT embedding magnitude',
    'bert_embedding_mean': 'BERT embedding average',
    'bert_embedding_std': 'BERT embedding variance',
    'skill_density': 'Skills per 100 words',
    'has_programming': 'Has programming skills (0/1)',
    'has_ml': 'Has ML skills (0/1)',
    'has_cloud': 'Has cloud skills (0/1)'
}

with open(f'{output_folder}/feature_descriptions.txt', 'w') as f:
    f.write("FEATURE DESCRIPTIONS\n\n")
    for feature, desc in descriptions.items():
        f.write(f"{feature}: {desc}\n")

print("Saved: feature_descriptions.txt")

print("\nDataset Summary:")
print(f"  Samples: {len(df_features)}")
print(f"  Features: {len(feature_columns)}")
print(f"  Classes: 4 (Poor, Average, Good, Excellent)")
