"""
Evaluate cross-lingual transfer results
Calculate ROUGE and BLEU scores
"""

import json
from collections import Counter

def simple_rouge_1(reference, generated):
    """Calculate ROUGE-1 F1 score"""
    ref_words = set(reference.split())
    gen_words = set(generated.split())
    
    if not gen_words:
        return 0.0
    
    overlap = len(ref_words & gen_words)
    precision = overlap / len(gen_words) if gen_words else 0
    recall = overlap / len(ref_words) if ref_words else 0
    
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * (precision * recall) / (precision + recall)
    return f1

def evaluate():
    """Evaluate Stage 1 (English) and Stage 2 (Tamil)"""
    
    print("="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    
    # Stage 1: English
    with open("stage1_english_results.json", 'r', encoding='utf-8') as f:
        stage1 = json.load(f)
    
    stage1_scores = []
    for item in stage1:
        if 'generated_summary' in item and 'original_summary' in item:
            score = simple_rouge_1(item['original_summary'], item['generated_summary'])
            stage1_scores.append(score)
    
    print(f"\nStage 1 (English):")
    print(f"  Samples: {len(stage1_scores)}")
    print(f"  Avg ROUGE-1: {sum(stage1_scores)/len(stage1_scores):.3f}")
    
    # Stage 2: Tamil
    with open("stage2_tamil_results.json", 'r', encoding='utf-8') as f:
        stage2 = json.load(f)
    
    stage2_scores = []
    for item in stage2:
        if 'generated_summary' in item and 'original_summary' in item:
            score = simple_rouge_1(item['original_summary'], item['generated_summary'])
            stage2_scores.append(score)
    
    print(f"\nStage 2 (Tamil):")
    print(f"  Samples: {len(stage2_scores)}")
    print(f"  Avg ROUGE-1: {sum(stage2_scores)/len(stage2_scores):.3f}")
    
    print("\n" + "="*70)

if __name__ == "__main__":
    evaluate()
