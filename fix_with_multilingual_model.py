"""
Fix Tamil summaries using multilingual model (matches base paper approach)
Uses Aya model which has proper Tamil support
"""

import json
import requests
import time
from tqdm import tqdm

def check_model_available(model_name="gemma2"):
    """Check if multilingual model is available"""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = [m['name'] for m in response.json().get('models', [])]
            print(f"Available models: {models}")
            return any(model_name.lower() in m.lower() for m in models)
    except Exception as e:
        print(f"Error checking models: {e}")
        return False
    return False

def generate_tamil_summary(paragraph, model="gemma2:2b"):
    """Generate Tamil summary using multilingual model"""
    
    prompt = f"""கீழே கொடுக்கப்பட்டுள்ள தமிழ் உரையை 2-3 வாக்கியங்களில் சுருக்கமாக எழுதவும். தமிழில் மட்டும் பதில் அளிக்கவும்.

உரை: {paragraph}

சுருக்கம்:"""

    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.5,
            "num_predict": 150
        }
    }
    
    response = requests.post("http://localhost:11434/api/generate", json=payload)
    if response.status_code == 200:
        return response.json()['response'].strip()
    return None

def regenerate_tamil_summaries():
    """Regenerate Tamil summaries with proper multilingual model"""
    
    print("="*70)
    print("Regenerating Tamil Summaries with Multilingual Model")
    print("="*70)
    
    # Check if Gemma2 model is available
    if not check_model_available("gemma2"):
        print("\n[ERROR] Gemma2 model not found!")
        print("\nPlease install it first:")
        print("  ollama pull gemma2:2b")
        print("\nThis model has Tamil support and is only 1.6GB.")
        return
    
    print("\n✓ Gemma2 model found (multilingual support)")
    
    # Load Tamil data
    with open("Preprocessing/tamil_chunks_with_summaries.json", 'r', encoding='utf-8') as f:
        tamil_data = json.load(f)
    
    print(f"\nProcessing {len(tamil_data)} Tamil samples...")
    
    results = []
    for item in tqdm(tamil_data):
        try:
            summary = generate_tamil_summary(item['paragraph'], model="gemma2:2b")
            
            results.append({
                'id': item.get('id', ''),
                'paragraph': item['paragraph'][:200] + '...',
                'original_summary': item.get('summary', ''),
                'generated_summary': summary if summary else "Error: Could not generate",
                'stage': 'tamil_finetuning',
                'model': 'gemma2:2b'
            })
            time.sleep(0.5)
        except Exception as e:
            print(f"\nError {item.get('id', '')}: {e}")
            results.append({'id': item.get('id', ''), 'error': str(e)})
    
    # Save results
    with open("stage2_tamil_results.json", 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    success = sum(1 for r in results if 'generated_summary' in r and 'error' not in r['generated_summary'])
    print(f"\n[COMPLETE] Success: {success}/{len(tamil_data)}")
    print("Saved to: stage2_tamil_results.json")
    
    # Show sample
    if success > 0:
        sample = next(r for r in results if 'generated_summary' in r)
        print("\n" + "-"*70)
        print("SAMPLE:")
        print("-"*70)
        print(f"Original: {sample['original_summary']}")
        print(f"Generated: {sample['generated_summary']}")

if __name__ == "__main__":
    regenerate_tamil_summaries()
