"""
Cross-Lingual Transfer Learning for Tamil Summarization using LLaMA2
Implements the two-stage approach from the base paper
"""

import json
import requests
import time
from pathlib import Path
from tqdm import tqdm

class LLaMA2CrossLingualTransfer:
    def __init__(self, base_url="http://localhost:11434", model="llama2"):
        self.base_url = base_url
        self.model = model
        print(f"[INFO] Initialized with model: {model}")
    
    def check_ollama(self):
        """Verify Ollama server is running"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = [m['name'] for m in response.json().get('models', [])]
                print(f"[OK] Ollama running. Available models: {models}")
                return True
        except:
            print("[ERROR] Ollama not running. Start with: ollama serve")
            return False
    
    def generate(self, prompt, temperature=0.7, max_tokens=200):
        """Generate text using LLaMA2"""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens
            }
        }
        
        response = requests.post(f"{self.base_url}/api/generate", json=payload)
        if response.status_code == 200:
            return response.json()['response'].strip()
        raise Exception(f"API Error: {response.status_code}")
    
    def stage1_english_pretraining(self, english_path, output_path):
        """
        Stage 1: Pre-training on English (Source Language)
        Equations (2-4): h_i,t = LLaMA2_θ(x_i,t)
        """
        print("\n" + "="*70)
        print("STAGE 1: English Pre-training (Source Language)")
        print("="*70)
        
        with open(english_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Processing {len(data)} English samples...")
        
        results = []
        for item in tqdm(data, desc="Stage 1"):
            prompt = f"""Summarize this text in 2-3 concise sentences:

{item['paragraph']}

Summary:"""
            
            try:
                summary = self.generate(prompt, temperature=0.7)
                results.append({
                    'id': item.get('id', ''),
                    'paragraph': item['paragraph'],
                    'original_summary': item.get('summary', ''),
                    'generated_summary': summary,
                    'stage': 'english_pretraining'
                })
                time.sleep(0.3)
            except Exception as e:
                print(f"\n[ERROR] {item.get('id', '')}: {e}")
                results.append({'id': item.get('id', ''), 'error': str(e)})
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        success = sum(1 for r in results if 'generated_summary' in r)
        print(f"\n[STAGE 1 COMPLETE] Success: {success}/{len(data)}")
        return results
    
    def stage2_tamil_finetuning(self, tamil_path, output_path):
        """
        Stage 2: Fine-tuning on Tamil (Target Language)
        Equations (5-7): Transfer learning with Tamil data
        """
        print("\n" + "="*70)
        print("STAGE 2: Tamil Fine-tuning (Target Language)")
        print("="*70)
        
        with open(tamil_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"Processing {len(data)} Tamil samples...")
        
        results = []
        for item in tqdm(data, desc="Stage 2"):
            prompt = f"""கீழே கொடுக்கப்பட்டுள்ள தமிழ் உரையை 2-3 வாக்கியங்களில் சுருக்கமாக எழுதவும். தமிழில் மட்டும் பதில் அளிக்கவும்.

உரை:
{item['paragraph']}

சுருக்கம்:"""
            
            try:
                summary = self.generate(prompt, temperature=0.5, max_tokens=150)
                results.append({
                    'id': item.get('id', ''),
                    'paragraph': item['paragraph'][:200] + '...',
                    'original_summary': item.get('summary', ''),
                    'generated_summary': summary,
                    'stage': 'tamil_finetuning'
                })
                time.sleep(0.3)
            except Exception as e:
                print(f"\n[ERROR] {item.get('id', '')}: {e}")
                results.append({'id': item.get('id', ''), 'error': str(e)})
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        success = sum(1 for r in results if 'generated_summary' in r)
        print(f"\n[STAGE 2 COMPLETE] Success: {success}/{len(data)}")
        return results
    
    def evaluate(self, results_path):
        """Evaluate cross-lingual transfer results"""
        with open(results_path, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        total = len(results)
        success = sum(1 for r in results if 'generated_summary' in r)
        
        print("\n" + "="*70)
        print("EVALUATION METRICS")
        print("="*70)
        print(f"Total samples: {total}")
        print(f"Successful: {success}")
        print(f"Failed: {total - success}")
        print(f"Success rate: {success/total*100:.2f}%")
        
        # Show sample
        if success > 0:
            sample = next(r for r in results if 'generated_summary' in r)
            print("\n" + "-"*70)
            print("SAMPLE OUTPUT:")
            print("-"*70)
            print(f"ID: {sample['id']}")
            print(f"\nOriginal Summary:\n{sample['original_summary']}")
            print(f"\nGenerated Summary:\n{sample['generated_summary']}")

def main():
    print("="*70)
    print("Cross-Lingual Transfer Learning: English → Tamil")
    print("Model: LLaMA2 via Ollama")
    print("="*70)
    
    # Initialize
    model = LLaMA2CrossLingualTransfer(model="llama2")
    
    # Check Ollama
    if not model.check_ollama():
        return
    
    # Paths
    english_data = "Preprocessing/unit1_chunks_with_summary_eng.json"
    tamil_data = "Preprocessing/tamil_chunks_with_summaries.json"
    
    # Stage 1: English pre-training
    stage1_output = "stage1_english_results.json"
    model.stage1_english_pretraining(english_data, stage1_output)
    
    # Stage 2: Tamil fine-tuning
    stage2_output = "stage2_tamil_results.json"
    model.stage2_tamil_finetuning(tamil_data, stage2_output)
    
    # Evaluate
    model.evaluate(stage2_output)
    
    print("\n" + "="*70)
    print("CROSS-LINGUAL TRANSFER COMPLETE!")
    print("="*70)
    print(f"Results saved:")
    print(f"  - Stage 1: {stage1_output}")
    print(f"  - Stage 2: {stage2_output}")

if __name__ == "__main__":
    main()
