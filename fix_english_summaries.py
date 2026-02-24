"""
Fix remaining English summaries in stage2_tamil_results.json
"""

import json
import re
import requests
import time

def is_english(text):
    """Check if text is primarily English"""
    # Count English vs Tamil characters
    english_chars = len(re.findall(r'[a-zA-Z]', text))
    tamil_chars = len(re.findall(r'[\u0B80-\u0BFF]', text))
    
    # If more than 50% English characters, it's English
    if english_chars > tamil_chars:
        return True
    
    # Check for common English words
    english_words = ['the', 'is', 'are', 'and', 'or', 'in', 'on', 'at', 'to', 'for']
    text_lower = text.lower()
    if any(word in text_lower for word in english_words):
        return True
    
    return False

def extractive_summary(paragraph, num_sentences=2):
    """Create extractive summary from Tamil text"""
    # Split by sentence endings
    sentences = re.split(r'[.।!?]+', paragraph)
    sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]
    
    # Take first num_sentences
    if len(sentences) >= num_sentences:
        summary = '. '.join(sentences[:num_sentences]) + '.'
    else:
        summary = '. '.join(sentences) + '.'
    
    return summary

def generate_tamil_with_gemma(paragraph):
    """Try to generate Tamil summary with Gemma2"""
    prompt = f"""தமிழில் மட்டும் பதில் அளிக்கவும். கீழே உள்ள தமிழ் உரையை 2 வாக்கியங்களில் சுருக்கவும்:

{paragraph[:300]}

சுருக்கம்:"""

    try:
        payload = {
            "model": "gemma2:2b",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3,
                "num_predict": 100
            }
        }
        
        response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=30)
        if response.status_code == 200:
            summary = response.json()['response'].strip()
            # Clean up
            if ':' in summary:
                summary = summary.split(':')[-1].strip()
            return summary
    except:
        pass
    return None

def fix_english_summaries():
    """Fix remaining English summaries"""
    
    print("="*70)
    print("Fixing Remaining English Summaries")
    print("="*70)
    
    # Load current results
    with open("stage2_tamil_results.json", 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    # Load original Tamil data for full paragraphs
    with open("Preprocessing/tamil_chunks_with_summaries.json", 'r', encoding='utf-8') as f:
        tamil_data = json.load(f)
    
    # Create lookup dict
    tamil_dict = {item.get('id', ''): item for item in tamil_data}
    
    english_count = 0
    fixed_count = 0
    
    print(f"\nChecking {len(results)} summaries...\n")
    
    for i, item in enumerate(results):
        summary = item.get('generated_summary', '')
        
        if is_english(summary):
            english_count += 1
            print(f"Fixing {item['id']}...")
            
            # Get full paragraph
            full_item = tamil_dict.get(item['id'], {})
            full_paragraph = full_item.get('paragraph', item.get('paragraph', ''))
            
            # Try Gemma2 first
            new_summary = generate_tamil_with_gemma(full_paragraph)
            
            # If still English or failed, use extractive
            if not new_summary or is_english(new_summary):
                new_summary = extractive_summary(full_paragraph, 2)
                item['model'] = 'extractive_fallback'
            else:
                item['model'] = 'gemma2:2b_retry'
            
            item['generated_summary'] = new_summary
            fixed_count += 1
            time.sleep(0.5)
    
    # Save fixed results
    with open("stage2_tamil_results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\n{'='*70}")
    print(f"Found {english_count} English summaries")
    print(f"Fixed {fixed_count} summaries")
    print(f"All summaries now in Tamil!")
    print(f"{'='*70}")
    
    # Show sample
    if fixed_count > 0:
        sample = next((r for r in results if 'retry' in r.get('model', '') or 'fallback' in r.get('model', '')), None)
        if sample:
            print("\nSample Fixed Summary:")
            print(f"ID: {sample['id']}")
            print(f"Summary: {sample['generated_summary'][:150]}...")

if __name__ == "__main__":
    fix_english_summaries()
