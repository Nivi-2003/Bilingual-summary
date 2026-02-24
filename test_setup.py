"""
Quick test script to verify setup before running full cross-lingual transfer
"""

import json
import requests

def test_ollama():
    """Test Ollama connection"""
    print("Testing Ollama connection...")
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=5)
        if response.status_code == 200:
            models = response.json().get('models', [])
            print(f"✓ Ollama is running")
            print(f"✓ Available models: {[m['name'] for m in models]}")
            return True
    except:
        print("✗ Ollama not running. Start with: ollama serve")
        return False

def test_data_files():
    """Test if data files exist"""
    print("\nTesting data files...")
    files = [
        "Preprocessing/unit1_chunks_with_summary_eng.json",
        "Preprocessing/tamil_chunks_with_summaries.json"
    ]
    
    for file in files:
        try:
            with open(file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            print(f"✓ {file} - {len(data)} samples")
        except Exception as e:
            print(f"✗ {file} - Error: {e}")
            return False
    return True

def test_llama2_generation():
    """Test LLaMA2 generation"""
    print("\nTesting LLaMA2 generation...")
    try:
        payload = {
            "model": "llama2",
            "prompt": "Summarize: The sun is a star. It provides light and heat.",
            "stream": False,
            "options": {"num_predict": 50}
        }
        response = requests.post("http://localhost:11434/api/generate", json=payload, timeout=30)
        if response.status_code == 200:
            result = response.json()['response']
            print(f"✓ LLaMA2 generation works")
            print(f"  Sample output: {result[:100]}...")
            return True
    except Exception as e:
        print(f"✗ Generation failed: {e}")
        return False

def main():
    print("="*60)
    print("Cross-Lingual Transfer Learning - Setup Test")
    print("="*60)
    
    all_ok = True
    all_ok &= test_ollama()
    all_ok &= test_data_files()
    all_ok &= test_llama2_generation()
    
    print("\n" + "="*60)
    if all_ok:
        print("✓ ALL TESTS PASSED - Ready to run cross-lingual transfer!")
        print("\nRun: python run_cross_lingual.py")
    else:
        print("✗ SOME TESTS FAILED - Fix issues before proceeding")
    print("="*60)

if __name__ == "__main__":
    main()
