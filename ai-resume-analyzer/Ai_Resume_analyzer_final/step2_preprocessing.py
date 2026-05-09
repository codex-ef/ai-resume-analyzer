import os
import re
from datetime import datetime

print("=" * 70)
print("     PERSON 1 - CLEANING RESUMES")
print("=" * 70)

# Folders
input_folder = "resumes"
output_folder = "cleaned_resumes"

# Check input folder
if not os.path.exists(input_folder):
    print(f"\n ERROR: '{input_folder}' folder not found!")
    print("Make sure you ran step1_load_dataset.py first!")
    exit()

# Create output folder
os.makedirs(output_folder, exist_ok=True)
print(f"\nInput: {input_folder}/")
print(f"Output: {output_folder}/")

def clean_text(text):
    """Clean resume text for AI processing"""
    # Lowercase
    text = text.lower()
    
    # Remove emails
    text = re.sub(r'\S+@\S+', ' ', text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    
    # Remove phone numbers
    text = re.sub(r'\+?\d[\d\s\-\(\)]{7,}\d', ' ', text)
    
    # Keep only letters, numbers, spaces
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    
    # Remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

# Get all files
resume_files = [f for f in os.listdir(input_folder) if f.endswith('.txt')]
total = len(resume_files)

print(f"\nFound {total} resumes to clean")
print(f" Estimated time: 3-5 minutes\n")
print("Cleaning...\n")

# Process
success = 0
skipped = 0
errors = 0
start = datetime.now()

for i, filename in enumerate(resume_files, 1):
    path = os.path.join(input_folder, filename)
    
    try:
        # Read
        with open(path, 'r', encoding='utf-8-sig', errors='ignore') as f:
            raw = f.read().strip()
        
        # Skip if too short
        if len(raw) < 50:
            skipped += 1
            continue
        
        # Clean
        cleaned = clean_text(raw)
        
        # Skip if empty after cleaning
        if len(cleaned) < 30:
            skipped += 1
            continue
        
        # Save
        out_name = filename.replace('.txt', '_clean.txt')
        out_path = os.path.join(output_folder, out_name)
        
        with open(out_path, 'w', encoding='utf-8') as f:
            f.write(cleaned)
        
        success += 1
        
        # Progress
        if success % 100 == 0:
            elapsed = (datetime.now() - start).seconds
            print(f"   Cleaned: {success} ({i}/{total}) | Time: {elapsed}s ")
    
    except Exception as e:
        errors += 1
        if errors <= 3:
            print(f"Error: {filename}")

# Final
elapsed = (datetime.now() - start).seconds
print(f"   Cleaned: {success} ({total}/{total}) | Time: {elapsed}s ")

print("\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)
print(f"Cleaned: {success}")
print(f" Skipped: {skipped}")
print(f"Errors: {errors}")
print(f" Time: {elapsed // 60}m {elapsed % 60}s")
