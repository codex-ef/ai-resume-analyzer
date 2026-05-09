import pandas as pd
import os

print("=" * 70)
print("     PERSON 1 - LOADING RESUME DATASET")
print("=" * 70)

# Load the dataset
print("\n Loading Resume.csv...")
try:
    df = pd.read_csv('Resume.csv', encoding='utf-8')
    print("Dataset loaded successfully!")
except FileNotFoundError:
    print(" ERROR: Resume.csv not found!")
    print("Make sure you renamed UpdatedResumeDataSet.csv to Resume.csv")
    print("And it's in the same folder as this script!")
    exit()
except Exception as e:
    print(f"ERROR: {e}")
    exit()

# Display info
print(f"\nDATASET INFORMATION:")
print(f"   Total resumes: {len(df)}")
print(f"   Columns: {list(df.columns)}")

# Show columns
print("\nAvailable columns:")
for i, col in enumerate(df.columns, 1):
    print(f"   {i}. {col}")

# The dataset should have 'Category' and 'Resume' columns
if 'Resume' not in df.columns:
    print("\nERROR: 'Resume' column not found!")
    print("Available columns:", df.columns.tolist())
    exit()

print(f"\nFound resume column: 'Resume'")

# Show example
print("\n" + "=" * 70)
print("EXAMPLE: First Resume (200 characters)")
print("=" * 70)
first_resume = str(df['Resume'].iloc[0])[:200]
print(first_resume + "...")

# Show categories
print("\nJob Categories in dataset:")
if 'Category' in df.columns:
    categories = df['Category'].value_counts()
    print(categories.head(10))

# Use ALL resumes (962)
num_resumes = len(df)
print("\n" + "=" * 70)
print(f" USING ALL {num_resumes} RESUMES!")
print("=" * 70)
print(f" Processing time: ~8-10 minutes")
print(f" Storage needed: ~25 MB")
print(f" Expected MLP accuracy: 85-90% (Excellent!)")

# Use full dataset
df_selected = df.copy()

# Save
print(f"\n Saving dataset...")
df_selected.to_csv('selected_resumes.csv', index=False)
print(f"Saved to: selected_resumes.csv")

# Create resumes folder
os.makedirs('resumes', exist_ok=True)
print("\nCreated 'resumes' folder")

# Save each resume as txt file
print(f"\n Saving {num_resumes} resumes as .txt files...")
print(" Please wait 3-5 minutes...\n")

count = 0
errors = 0

for index, row in df_selected.iterrows():
    try:
        resume_text = str(row['Resume'])
        filename = f"resumes/resume_{count+1}.txt"
        
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(resume_text)
        
        count += 1
        
        # Show progress every 100 resumes
        if count % 100 == 0:
            percentage = (count / num_resumes) * 100
            print(f"   Progress: {count}/{num_resumes} ({percentage:.0f}%)")
            
    except Exception as e:
        errors += 1
        if errors <= 3:
            print(f"Error with resume {count+1}: {e}")

# Final progress
percentage = (count / num_resumes) * 100
print(f"   Progress: {count}/{num_resumes} ({percentage:.0f}%)")



