"""
Complete Cross-Lingual Transfer Learning Pipeline
Run this single script to execute the entire process
"""

import subprocess
import sys
import json
from pathlib import Path

def print_header(text):
    print("\n" + "="*70)
    print(text.center(70))
    print("="*70 + "\n")

def check_dependencies():
    """Check if required packages are installed"""
    print_header("Checking Dependencies")
    
    required = ['requests', 'tqdm']
    missing = []
    
    for package in required:
        try:
            __import__(package)
            print(f"✓ {package}")
        except ImportError:
            missing.append(package)
            print(f"✗ {package} - MISSING")
    
    if missing:
        print(f"\nInstalling missing packages: {', '.join(missing)}")
        subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing)
        print("✓ All dependencies installed")
    
    return True

def run_test():
    """Run setup test"""
    print_header("Running Setup Test")
    
    try:
        result = subprocess.run([sys.executable, "test_setup.py"], 
                              capture_output=False, text=True)
        return result.returncode == 0
    except Exception as e:
        print(f"✗ Test failed: {e}")
        return False

def run_cross_lingual():
    """Run cross-lingual transfer"""
    print_header("Running Cross-Lingual Transfer")
    
    try:
        subprocess.run([sys.executable, "run_cross_lingual.py"], 
                      capture_output=False, text=True)
        return True
    except Exception as e:
        print(f"✗ Transfer failed: {e}")
        return False

def show_results():
    """Display final results"""
    print_header("Results Summary")
    
    results_file = "stage2_tamil_results.json"
    
    if Path(results_file).exists():
        with open(results_file, 'r', encoding='utf-8') as f:
            results = json.load(f)
        
        total = len(results)
        success = sum(1 for r in results if 'generated_summary' in r)
        
        print(f"Total Tamil samples processed: {total}")
        print(f"Successful summaries: {success}")
        print(f"Success rate: {success/total*100:.2f}%")
        
        # Show first successful example
        if success > 0:
            sample = next(r for r in results if 'generated_summary' in r)
            print("\n" + "-"*70)
            print("SAMPLE TAMIL SUMMARY:")
            print("-"*70)
            print(f"ID: {sample['id']}")
            print(f"\nOriginal: {sample['original_summary'][:150]}...")
            print(f"\nGenerated: {sample['generated_summary'][:150]}...")
    else:
        print(f"✗ Results file not found: {results_file}")

def main():
    print_header("Cross-Lingual Transfer Learning Pipeline")
    print("Model: LLaMA2")
    print("Task: English → Tamil Summarization")
    
    # Step 1: Check dependencies
    if not check_dependencies():
        print("\n✗ Dependency check failed")
        return
    
    # Step 2: Run test
    print("\nProceed with setup test? (y/n): ", end='')
    if input().lower() != 'y':
        print("Aborted by user")
        return
    
    if not run_test():
        print("\n✗ Setup test failed. Fix issues before proceeding.")
        return
    
    # Step 3: Run cross-lingual transfer
    print("\nProceed with cross-lingual transfer? (y/n): ", end='')
    if input().lower() != 'y':
        print("Aborted by user")
        return
    
    run_cross_lingual()
    
    # Step 4: Show results
    show_results()
    
    print_header("Pipeline Complete!")
    print("Output files:")
    print("  - stage1_english_results.json")
    print("  - stage2_tamil_results.json")

if __name__ == "__main__":
    main()
