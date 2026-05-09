# AI RESUME SCORER - Batch Score All Resumes

import pandas as pd
import numpy as np
import pickle
import re
import os
from transformers import BertTokenizer, BertModel
import torch
import warnings
warnings.filterwarnings('ignore')

print("=" * 70)
print("AI RESUME SCORER - Batch Processing")

print("=" * 70)

# Load trained model and tools
print("\nLoading trained model and tools...")

try:
    with open('final_dataset/mlp_model.pkl', 'rb') as f:
        mlp_model = pickle.load(f)
    
    with open('final_dataset/scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    
    with open('skills_list.txt', 'r', encoding='utf-8') as f:
        skills_list = [line.strip().lower() for line in f if line.strip()]
    
    print("Loading BERT model...")
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    bert_model = BertModel.from_pretrained('bert-base-uncased')
    bert_model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bert_model = bert_model.to(device)
    
    print("All models loaded successfully")
    
except Exception as e:
    print(f"ERROR: {e}")
    exit()

# Helper functions
def clean_text(text):
    text = text.lower()
    text = re.sub(r'\S+@\S+', ' ', text)
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'\+?\d[\d\s\-\(\)]{7,}\d', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def get_bert_embedding(text, max_length=512):
    try:
        inputs = tokenizer(text, return_tensors='pt', max_length=max_length,
                          truncation=True, padding='max_length')
        inputs = {k: v.to(device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = bert_model(**inputs)
        
        embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        return embedding.flatten()
    except:
        return np.zeros(768)

def extract_skills(text, skills_list):
    text_lower = text.lower()
    matched_skills = []
    
    for skill in skills_list:
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower):
            matched_skills.append(skill)
    
    return matched_skills

def count_category_skills(matched_skills):
    skill_categories = {
        'programming': ['python', 'java', 'javascript', 'c++', 'c#', 'php', 'ruby', 'go', 'rust'],
        'web': ['react', 'angular', 'vue', 'nodejs', 'django', 'flask', 'html', 'css'],
        'data_ml': ['machine learning', 'deep learning', 'tensorflow', 'pytorch', 'pandas', 'numpy'],
        'database': ['mysql', 'postgresql', 'mongodb', 'sql', 'oracle', 'redis'],
        'cloud': ['aws', 'azure', 'gcp', 'docker', 'kubernetes', 'jenkins'],
        'mobile': ['android', 'ios', 'react native', 'flutter']
    }
    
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

def extract_features(resume_text):
    cleaned_text = clean_text(resume_text)
    
    matched_skills = extract_skills(cleaned_text, skills_list)
    skill_count = len(matched_skills)
    category_counts = count_category_skills(matched_skills)
    
    experience_years = extract_experience_years(cleaned_text)
    quality = calculate_text_quality(cleaned_text)
    
    bert_embedding = get_bert_embedding(cleaned_text)
    embedding_norm = np.linalg.norm(bert_embedding)
    embedding_mean = bert_embedding.mean()
    embedding_std = bert_embedding.std()
    
    features = {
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
        'has_cloud': 1 if category_counts.get('cloud', 0) > 0 else 0
    }
    
    return features, matched_skills

def calculate_quality_score(features):
    score = (
        min(features['total_skills'] * 2, 40) +
        min(features['experience_years'] * 4, 20) +
        sum([
            features['programming_skills'] > 0,
            features['web_skills'] > 0,
            features['data_ml_skills'] > 0,
            features['database_skills'] > 0,
            features['cloud_skills'] > 0
        ]) * 4 +
        (5 if features['word_count'] >= 100 else 0) +
        (5 if features['unique_ratio'] >= 0.5 else 0) +
        (5 if features['bert_embedding_norm'] > 20 else 0) +
        (5 if features['bert_embedding_std'] > 0.1 else 0)
    )
    return min(score, 100)

def score_resume(resume_text, resume_id):
    features, matched_skills = extract_features(resume_text)
    
    feature_vector = np.array([list(features.values())])
    feature_vector_scaled = scaler.transform(feature_vector)
    
    prediction = mlp_model.predict(feature_vector_scaled)[0]
    probabilities = mlp_model.predict_proba(feature_vector_scaled)[0]
    
    class_names = ['Poor', 'Average', 'Good', 'Excellent']
    predicted_class = class_names[prediction]
    confidence = probabilities[prediction]
    
    quality_score = calculate_quality_score(features)
    
    result = {
        'resume_id': resume_id,
        'predicted_category': predicted_class,
        'quality_score': quality_score,
        'confidence': confidence * 100,
        'total_skills': features['total_skills'],
        'programming_skills': features['programming_skills'],
        'web_skills': features['web_skills'],
        'data_ml_skills': features['data_ml_skills'],
        'database_skills': features['database_skills'],
        'cloud_skills': features['cloud_skills'],
        'mobile_skills': features['mobile_skills'],
        'experience_years': features['experience_years'],
        'word_count': features['word_count'],
        'matched_skills': ', '.join(matched_skills[:10])
    }
    
    for i, prob in enumerate(probabilities):
        result[f'prob_{class_names[i]}'] = prob * 100
    
    return result

# Main function - Score all resumes
def score_all_resumes():
    input_folder = 'cleaned_resumes'
    output_file = 'scored_resumes.csv'
    
    if not os.path.exists(input_folder):
        print(f"ERROR: '{input_folder}' folder not found")
        print("Please run Person 1 and Person 2 scripts first")
        return
    
    resume_files = sorted([f for f in os.listdir(input_folder) if f.endswith('.txt')])
    total = len(resume_files)
    
    if total == 0:
        print(f"ERROR: No resume files found in '{input_folder}'")
        return
    
    print(f"\nFound {total} resumes to score")
    print("Processing...\n")
    
    results = []
    
    for i, filename in enumerate(resume_files, 1):
        try:
            filepath = os.path.join(input_folder, filename)
            
            with open(filepath, 'r', encoding='utf-8') as f:
                resume_text = f.read().strip()
            
            if len(resume_text) < 50:
                continue
            
            resume_id = filename.replace('_clean.txt', '').replace('resume_', '')
            
            result = score_resume(resume_text, resume_id)
            results.append(result)
            
            if i % 50 == 0:
                print(f"Processed: {i}/{total} resumes")
        
        except Exception as e:
            print(f"Error processing {filename}: {e}")
    
    print(f"\nCompleted: {len(results)} resumes scored")
    
    # Save results
    df_results = pd.DataFrame(results)
    df_results.to_csv(output_file, index=False)
    print(f"Saved: {output_file}")
    
    # Display summary statistics
    print("\n" + "=" * 70)
    print("SCORING SUMMARY")
    print("=" * 70)
    
    print(f"\nTotal Resumes Scored: {len(df_results)}")
    
    print("\nCategory Distribution:")
    category_dist = df_results['predicted_category'].value_counts().sort_index()
    for category, count in category_dist.items():
        pct = (count / len(df_results)) * 100
        print(f"  {category:<12}: {count:4d} ({pct:5.1f}%)")
    
    print("\nQuality Score Statistics:")
    print(f"  Mean: {df_results['quality_score'].mean():.1f}")
    print(f"  Median: {df_results['quality_score'].median():.1f}")
    print(f"  Min: {df_results['quality_score'].min():.1f}")
    print(f"  Max: {df_results['quality_score'].max():.1f}")
    
    print("\nTop 10 Highest Scoring Resumes:")
    print("-" * 70)
    top_10 = df_results.nlargest(10, 'quality_score')[['resume_id', 'predicted_category', 'quality_score', 'total_skills', 'experience_years']]
    print(top_10.to_string(index=False))
    
    print("\n" + "=" * 70)
    
    # Create summary report
    summary_file = 'scoring_summary.txt'
    with open(summary_file, 'w') as f:
        f.write("AI RESUME ANALYZER - SCORING SUMMARY\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Total Resumes Scored: {len(df_results)}\n\n")
        f.write("Category Distribution:\n")
        for category, count in category_dist.items():
            pct = (count / len(df_results)) * 100
            f.write(f"  {category:<12}: {count:4d} ({pct:5.1f}%)\n")
        f.write(f"\nQuality Score Statistics:\n")
        f.write(f"  Mean: {df_results['quality_score'].mean():.1f}\n")
        f.write(f"  Median: {df_results['quality_score'].median():.1f}\n")
        f.write(f"  Min: {df_results['quality_score'].min():.1f}\n")
        f.write(f"  Max: {df_results['quality_score'].max():.1f}\n")
    
    print(f"Summary report saved: {summary_file}")
    
    return df_results

# View specific resume details - FIXED VERSION
def view_resume_details(df_results, resume_id):
    # Try to convert resume_id to match the dataframe's type
    try:
        # First, check if resume_id column is numeric
        if df_results['resume_id'].dtype in ['int64', 'int32', 'float64']:
            resume_id = int(resume_id)
        else:
            resume_id = str(resume_id)
    except:
        pass
    
    # Search for the resume
    resume = df_results[df_results['resume_id'] == resume_id]
    
    if resume.empty:
        print(f"\n Resume ID {resume_id} not found")
        print(f"\n Available Resume IDs (first 20): {sorted(df_results['resume_id'].tolist())[:20]}")
        print(f" Total resumes in database: {len(df_results)}")
        return
    
    resume = resume.iloc[0]
    
    print("\n" + "=" * 70)
    print(f"RESUME DETAILS - ID: {resume_id}")
    print("=" * 70)
    
    print(f"\n Predicted Category: {resume['predicted_category']}")
    print(f" Quality Score: {resume['quality_score']:.1f}/100")
    print(f" Confidence: {resume['confidence']:.1f}%")
    
    print("\n Skills Breakdown:")
    print(f"  Total Skills: {resume['total_skills']}")
    print(f"  Programming: {resume['programming_skills']}")
    print(f"  Web Development: {resume['web_skills']}")
    print(f"  Data/ML: {resume['data_ml_skills']}")
    print(f"  Database: {resume['database_skills']}")
    print(f"  Cloud/DevOps: {resume['cloud_skills']}")
    print(f"  Mobile: {resume['mobile_skills']}")
    
    print(f"\n Experience: {resume['experience_years']} years")
    print(f" Word Count: {resume['word_count']}")
    
    print("\n Prediction Probabilities:")
    print(f"  Poor: {resume['prob_Poor']:.1f}%")
    print(f"  Average: {resume['prob_Average']:.1f}%")
    print(f"  Good: {resume['prob_Good']:.1f}%")
    print(f"  Excellent: {resume['prob_Excellent']:.1f}%")
    
    print(f"\n🔧 Top Skills Found:")
    print(f"  {resume['matched_skills']}")
    
    print("\n" + "=" * 70)

# Main program
if __name__ == "__main__":
    print("\nSelect option:")
    print("  1. Score all resumes in 'cleaned_resumes' folder")
    print("  2. View details of a specific resume (requires scored_resumes.csv)")
    print("  3. Exit")
    
    choice = input("\nEnter choice (1/2/3): ").strip()
    
    if choice == '1':
        df_results = score_all_resumes()
        
    elif choice == '2':
        if not os.path.exists('scored_resumes.csv'):
            print("\n ERROR: scored_resumes.csv not found")
            print("Please run option 1 first")
        else:
            df_results = pd.read_csv('scored_resumes.csv')
            
            # Show some available IDs to help the user
            print(f"\n Total resumes in database: {len(df_results)}")
            all_ids = sorted(df_results['resume_id'].tolist())
            print(f" Sample Resume IDs: {all_ids[:20]}")
            if len(all_ids) > 20:
                print(f"   ... and {len(all_ids) - 20} more")
            
            resume_id = input("\n Enter resume ID: ").strip()
            view_resume_details(df_results, resume_id)
            
    elif choice == '3':
        print("\n Goodbye!")
    
    else:
        print("\n Invalid choice")