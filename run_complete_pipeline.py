"""
Complete Cross-Lingual NAS Pipeline
Runs all 4 stages sequentially
"""

import subprocess
import sys
import json
from pathlib import Path

def run_stage(stage_num, script_name, description):
    """Run a stage and report results"""
    print("\n" + "="*80)
    print(f"STAGE {stage_num}: {description}")
    print("="*80)
    
    try:
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=True,
            text=True,
            check=True
        )
        print(result.stdout)
        return True
    except subprocess.CalledProcessError as e:
        print(f"ERROR in Stage {stage_num}:")
        print(e.stderr)
        return False

def main():
    print("="*80)
    print("CROSS-LINGUAL NAS PIPELINE FOR TAMIL SUMMARIZATION")
    print("="*80)
    print("\nThis pipeline implements:")
    print("  Stage 1: English Pre-training (Equations 2-4)")
    print("  Stage 2: Tamil Fine-tuning (Equations 5-7)")
    print("  Stage 3: Embedding Alignment (Equations 8-11)")
    print("  Stage 4: NAS Adaptation (Equations 12-17)")
    print("\n")
    
    stages = [
        (1, "run_cross_lingual.py", "Cross-Lingual Transfer Learning"),
        (3, "stage3_embedding_alignment.py", "Embedding Alignment"),
        (4, "stage4_nas_adaptation.py", "Task-Specific NAS Adaptation")
    ]
    
    results = {}
    
    for stage_num, script, desc in stages:
        success = run_stage(stage_num, script, desc)
        results[f"stage_{stage_num}"] = "SUCCESS" if success else "FAILED"
        
        if not success:
            print(f"\nPipeline stopped at Stage {stage_num}")
            break
    
    # Summary
    print("\n" + "="*80)
    print("PIPELINE EXECUTION SUMMARY")
    print("="*80)
    
    for stage, status in results.items():
        print(f"{stage}: {status}")
    
    # Check output files
    print("\n" + "="*80)
    print("OUTPUT FILES")
    print("="*80)
    
    output_files = [
        "stage1_english_results.json",
        "stage2_tamil_results.json",
        "stage3_alignment_results.json",
        "stage4_nas_results.json",
        "embedding_aligner.pth",
        "optimal_architecture.pth"
    ]
    
    for file in output_files:
        if Path(file).exists():
            print(f"✓ {file}")
        else:
            print(f"✗ {file} (not found)")
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)

if __name__ == "__main__":
    main()
