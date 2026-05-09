# Comprehensive skills database
all_skills = []

# Programming Languages
programming = [
    'python', 'java', 'javascript', 'c++', 'c#', 'c', 'php', 'ruby',
    'swift', 'kotlin', 'go', 'golang', 'rust', 'typescript', 'scala',
    'r', 'perl', 'matlab', 'dart', 'objective-c', 'sql', 'html', 'css'
]
all_skills.extend(programming)

# Web Development
web = [
    'react', 'reactjs', 'angular', 'vue', 'vuejs', 'nodejs', 'node.js',
    'express', 'django', 'flask', 'fastapi', 'spring', 'spring boot',
    'asp.net', 'laravel', 'jquery', 'bootstrap', 'tailwind', 'sass',
    'rest api', 'graphql', 'api', 'ajax', 'webpack'
]
all_skills.extend(web)

# Data Science & ML
data_ml = [
    'machine learning', 'deep learning', 'artificial intelligence',
    'data science', 'data analysis', 'tensorflow', 'pytorch', 'keras',
    'scikit-learn', 'sklearn', 'pandas', 'numpy', 'scipy', 'matplotlib',
    'seaborn', 'nlp', 'natural language processing', 'computer vision',
    'neural networks', 'cnn', 'rnn', 'lstm', 'xgboost', 'random forest'
]
all_skills.extend(data_ml)

# Databases
databases = [
    'mysql', 'postgresql', 'postgres', 'sql server', 'oracle',
    'mongodb', 'cassandra', 'redis', 'sqlite', 'dynamodb',
    'elasticsearch', 'firebase'
]
all_skills.extend(databases)

# Cloud & DevOps
cloud_devops = [
    'aws', 'amazon web services', 'azure', 'microsoft azure', 'gcp',
    'google cloud', 'docker', 'kubernetes', 'k8s', 'jenkins', 'ci/cd',
    'terraform', 'ansible', 'git', 'github', 'gitlab', 'linux',
    'bash', 'shell scripting'
]
all_skills.extend(cloud_devops)

# Analytics Tools
analytics = [
    'tableau', 'power bi', 'excel', 'google analytics', 'looker',
    'qlik', 'sap', 'hadoop', 'spark', 'kafka', 'airflow'
]
all_skills.extend(analytics)

# Mobile Development
mobile = [
    'android', 'ios', 'react native', 'flutter', 'xamarin',
    'mobile development', 'mobile app'
]
all_skills.extend(mobile)

# Testing
testing = [
    'testing', 'selenium', 'junit', 'pytest', 'jest', 'cucumber',
    'test automation', 'qa', 'quality assurance'
]
all_skills.extend(testing)

# Project Management
management = [
    'agile', 'scrum', 'kanban', 'jira', 'confluence', 'trello',
    'project management'
]
all_skills.extend(management)

# Other Important Skills
other = [
    'microservices', 'system design', 'oop', 'algorithms',
    'data structures', 'debugging', 'networking', 'security'
]
all_skills.extend(other)

# Remove duplicates and sort
all_skills = sorted(list(set(all_skills)))

print(f"\nCreated skills list with {len(all_skills)} skills!")

# Save to file
with open('skills_list.txt', 'w', encoding='utf-8') as f:
    for skill in all_skills:
        f.write(skill + '\n')

print(f"Saved to: skills_list.txt")

# Display by category
print("\n" + "=" * 70)
print("SKILLS BY CATEGORY")
print("=" * 70)

print(f"\nProgramming Languages ({len(programming)})")
print("   " + ", ".join(programming[:8]) + "...")

print(f"\nWeb Development ({len(web)})")
print("   " + ", ".join(web[:8]) + "...")

print(f"\nData Science & ML ({len(data_ml)})")
print("   " + ", ".join(data_ml[:8]) + "...")

print(f"\nDatabases ({len(databases)})")
print("   " + ", ".join(databases[:8]) + "...")

print(f"\nCloud & DevOps ({len(cloud_devops)})")
print("   " + ", ".join(cloud_devops[:8]) + "...")

print(f"\nAnalytics Tools ({len(analytics)})")
print("   " + ", ".join(analytics))

print(f"\nMobile Development ({len(mobile)})")
print("   " + ", ".join(mobile))

print(f"\nTesting ({len(testing)})")
print("   " + ", ".join(testing[:6]) + "...")

print(f"\nProject Management ({len(management)})")
print("   " + ", ".join(management))

# Show all skills
print("\n" + "=" * 70)
print("ALL SKILLS (Alphabetical)")
print("=" * 70)

# Display in columns
for i in range(0, len(all_skills), 4):
    row = all_skills[i:i+4]
    print("   ".join(f"{s:20}" for s in row))

# Statistics
print("\n" + "=" * 70)
print("STATISTICS")
print("=" * 70)
print(f"Total skills: {len(all_skills)}")
print(f"Categories: 9")
print(f"File saved: skills_list.txt")
