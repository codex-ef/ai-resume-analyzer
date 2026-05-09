# PERSON 3 - MLP MODEL TRAINING & EVALUATION
# AI Resume Analyzer - Final Classification System

import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, classification_report, 
                            confusion_matrix, precision_recall_fscore_support)
import warnings
import os
warnings.filterwarnings('ignore')

print("=" * 70)
print("PERSON 3 - MLP CLASSIFIER TRAINING")
print("=" * 70)

# Load data from Person 2
print("\nLoading data from Person 2...")

try:
    X_scaled = pd.read_csv('final_dataset/X_scaled.csv')
    y_labels = pd.read_csv('final_dataset/y_labels.csv')
    complete_df = pd.read_csv('final_dataset/complete_dataset.csv')
    print("Data loaded successfully")
    print(f"X_scaled shape: {X_scaled.shape}")
    print(f"y_labels shape: {y_labels.shape}")
    
except FileNotFoundError as e:
    print("ERROR: Required files not found")
    print("Please run Person 2 scripts first (step4, step5, step6)")
    exit()

# Prepare data for MLP
print("\nPreparing data...")

resume_ids = X_scaled['resume_id'].values
X = X_scaled.drop('resume_id', axis=1).values
y = y_labels['quality_label'].values
feature_names = X_scaled.drop('resume_id', axis=1).columns.tolist()

print(f"Total resumes: {X.shape[0]}")
print(f"Features: {X.shape[1]}")
print(f"Classes: {len(np.unique(y))}")

# Show class distribution
print("\nClass Distribution:")
class_names = ['Poor', 'Average', 'Good', 'Excellent']
for i, name in enumerate(class_names):
    count = (y == i).sum()
    pct = (count / len(y)) * 100
    print(f"  {name}: {count} samples ({pct:.1f}%)")

# Split data
print("\nSplitting data (80% train, 20% test)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Build MLP model
print("\nBuilding MLP model...")
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32, 16),
    activation='relu',
    solver='adam',
    learning_rate_init=0.001,
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.1,
    n_iter_no_change=20,
    verbose=False
)

print("MLP Architecture:")
print(f"  Input Layer: {X.shape[1]} features")
print("  Hidden Layer 1: 64 neurons (ReLU)")
print("  Hidden Layer 2: 32 neurons (ReLU)")
print("  Hidden Layer 3: 16 neurons (ReLU)")
print("  Output Layer: 4 classes")

# Train model
print("\nTraining MLP model...")
mlp.fit(X_train, y_train)
print("Training complete")
print(f"Total iterations: {mlp.n_iter_}")
print(f"Final loss: {mlp.loss_:.4f}")

# Make predictions
print("\nMaking predictions...")
y_train_pred = mlp.predict(X_train)
y_test_pred = mlp.predict(X_test)
y_test_proba = mlp.predict_proba(X_test)

# Evaluate performance
print("\n" + "=" * 70)
print("MODEL PERFORMANCE")
print("=" * 70)

train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print(f"\nOverall Accuracy:")
print(f"  Training Accuracy: {train_accuracy:.2%}")
print(f"  Test Accuracy: {test_accuracy:.2%}")
print(f"  Difference: {abs(train_accuracy - test_accuracy):.2%}")

# Classification report
print("\n" + "-" * 70)
print("Classification Report (Test Set):")
print("-" * 70)
print(classification_report(y_test, y_test_pred, target_names=class_names, digits=3))

# Per-class metrics
precision, recall, f1, support = precision_recall_fscore_support(
    y_test, y_test_pred, labels=[0,1,2,3]
)

print("\nPer-Class Performance:")
print("-" * 70)
print(f"{'Class':<15} {'Precision':<12} {'Recall':<12} {'F1-Score':<12} {'Support':<10}")
print("-" * 70)
for i, name in enumerate(class_names):
    print(f"{name:<15} {precision[i]:<12.3f} {recall[i]:<12.3f} {f1[i]:<12.3f} {int(support[i]):<10}")

# Confusion matrix
print("\nConfusion Matrix (Test Set):")
print("-" * 70)
cm = confusion_matrix(y_test, y_test_pred)
print(cm)

# Save model and results
print("\nSaving model and results...")

with open('final_dataset/mlp_model.pkl', 'wb') as f:
    pickle.dump(mlp, f)
print("Saved: mlp_model.pkl")

predictions_df = pd.DataFrame({
    'actual_label': y_test,
    'predicted_label': y_test_pred,
    'actual_category': [class_names[i] for i in y_test],
    'predicted_category': [class_names[i] for i in y_test_pred],
    'confidence': [y_test_proba[i][y_test_pred[i]] for i in range(len(y_test_pred))],
    'correct': y_test == y_test_pred
})

for i, class_name in enumerate(class_names):
    predictions_df[f'prob_{class_name}'] = y_test_proba[:, i]

predictions_df.to_csv('final_dataset/test_predictions.csv', index=False)
print("Saved: test_predictions.csv")

summary = {
    'model_type': 'MLPClassifier',
    'architecture': '18-64-32-16-4',
    'train_samples': len(X_train),
    'test_samples': len(X_test),
    'train_accuracy': train_accuracy,
    'test_accuracy': test_accuracy,
    'n_iterations': mlp.n_iter_,
    'final_loss': mlp.loss_,
    'features': feature_names,
    'classes': class_names
}

with open('final_dataset/model_summary.pkl', 'wb') as f:
    pickle.dump(summary, f)
print("Saved: model_summary.pkl")

# Create visualizations
print("\nCreating visualizations...")

plt.style.use('seaborn-v0_8-darkgrid')
os.makedirs('final_dataset/plots', exist_ok=True)

# 1. Confusion Matrix
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=class_names, yticklabels=class_names,
            cbar_kws={'label': 'Count'})
plt.title('Confusion Matrix - MLP Classifier', fontsize=14, fontweight='bold')
plt.ylabel('Actual Quality', fontsize=11)
plt.xlabel('Predicted Quality', fontsize=11)
plt.tight_layout()
plt.savefig('final_dataset/plots/confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Saved: plots/confusion_matrix.png")
plt.close()

# 2. Accuracy Comparison
plt.figure(figsize=(10, 6))
accuracies = [train_accuracy, test_accuracy]
labels = ['Training', 'Test']
colors = ['#2ecc71', '#3498db']
bars = plt.bar(labels, accuracies, color=colors, edgecolor='black', linewidth=2)
plt.ylim(0, 1.1)
plt.ylabel('Accuracy', fontsize=11)
plt.title('Model Accuracy Comparison', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
for bar, acc in zip(bars, accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
             f'{acc:.2%}', ha='center', va='bottom', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('final_dataset/plots/accuracy_comparison.png', dpi=300, bbox_inches='tight')
print("Saved: plots/accuracy_comparison.png")
plt.close()

# 3. Class-wise Accuracy
class_accuracies = []
for i in range(len(class_names)):
    mask = y_test == i
    if mask.sum() > 0:
        class_acc = (y_test_pred[mask] == i).sum() / mask.sum()
        class_accuracies.append(class_acc)
    else:
        class_accuracies.append(0)

plt.figure(figsize=(12, 6))
colors_class = ['#e74c3c', '#f39c12', '#2ecc71', '#9b59b6']
bars = plt.bar(class_names, class_accuracies, color=colors_class, 
               edgecolor='black', linewidth=2)
plt.ylim(0, 1.1)
plt.ylabel('Accuracy', fontsize=11)
plt.xlabel('Resume Quality Class', fontsize=11)
plt.title('Class-wise Accuracy', fontsize=14, fontweight='bold')
plt.grid(axis='y', alpha=0.3)
for bar, acc in zip(bars, class_accuracies):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
             f'{acc:.2%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig('final_dataset/plots/class_accuracy.png', dpi=300, bbox_inches='tight')
print("Saved: plots/class_accuracy.png")
plt.close()

# 4. Prediction Confidence Distribution
plt.figure(figsize=(12, 6))
for i, class_name in enumerate(class_names):
    mask = predictions_df['predicted_label'] == i
    confidences = predictions_df.loc[mask, 'confidence']
    plt.hist(confidences, bins=20, alpha=0.6, label=class_name, edgecolor='black', linewidth=0.5)
plt.xlabel('Prediction Confidence', fontsize=11)
plt.ylabel('Count', fontsize=11)
plt.title('Prediction Confidence Distribution', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig('final_dataset/plots/confidence_distribution.png', dpi=300, bbox_inches='tight')
print("Saved: plots/confidence_distribution.png")
plt.close()

# Feature importance
print("\nAnalyzing feature importance...")

if hasattr(mlp, 'coefs_'):
    first_layer_weights = np.abs(mlp.coefs_[0])
    feature_importance = first_layer_weights.mean(axis=1)
    
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': feature_importance
    }).sort_values('importance', ascending=False)
    
    importance_df.to_csv('final_dataset/feature_importance.csv', index=False)
    print("Saved: feature_importance.csv")
    
    plt.figure(figsize=(12, 8))
    top_features = importance_df.head(10)
    plt.barh(top_features['feature'], top_features['importance'], 
             color='steelblue', edgecolor='black', linewidth=1.5)
    plt.xlabel('Importance Score', fontsize=11)
    plt.title('Top 10 Most Important Features', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    plt.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    plt.savefig('final_dataset/plots/feature_importance.png', dpi=300, bbox_inches='tight')
    print("Saved: plots/feature_importance.png")
    plt.close()

# Final summary
print("\n" + "=" * 70)
print("PROJECT SUMMARY")
print("=" * 70)

print(f"\nDataset Statistics:")
print(f"  Total Resumes: {len(X)}")
print(f"  Features: {X.shape[1]}")
print(f"  Quality Categories: {len(class_names)}")

print(f"\nModel Performance:")
print(f"  Training Accuracy: {train_accuracy:.2%}")
print(f"  Test Accuracy: {test_accuracy:.2%}")
print(f"  Average F1-Score: {f1.mean():.2%}")

print(f"\nFiles Created:")
print("  - mlp_model.pkl")
print("  - test_predictions.csv")
print("  - model_summary.pkl")
print("  - feature_importance.csv")
print("  - plots/confusion_matrix.png")
print("  - plots/accuracy_comparison.png")
print("  - plots/class_accuracy.png")
print("  - plots/confidence_distribution.png")
print("  - plots/feature_importance.png")
