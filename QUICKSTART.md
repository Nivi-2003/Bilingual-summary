# Quick Start Guide - Cross-Lingual Transfer Learning

## What This Does
Implements cross-lingual transfer learning (English → Tamil) for text summarization using **LLaMA2**.

## Prerequisites

1. **Install Ollama**
   - Download from: https://ollama.ai
   - Install and start: `ollama serve`

2. **Pull LLaMA2**
   ```bash
   ollama pull llama2
   ```

3. **Install Python packages**
   ```bash
   pip install requests tqdm
   ```

## Run Options

### Option 1: Complete Pipeline (Recommended)
```bash
python run_pipeline.py
```
This will:
- Check dependencies
- Test setup
- Run Stage 1 (English)
- Run Stage 2 (Tamil)
- Show results

### Option 2: Step by Step

**Step 1: Test Setup**
```bash
python test_setup.py
```

**Step 2: Run Transfer**
```bash
python run_cross_lingual.py
```

### Option 3: Individual Stages

**Stage 1 Only (English)**
```python
from run_cross_lingual import LLaMA2CrossLingualTransfer

model = LLaMA2CrossLingualTransfer()
model.stage1_english_pretraining(
    "Preprocessing/unit1_chunks_with_summary_eng.json",
    "stage1_english_results.json"
)
```

**Stage 2 Only (Tamil)**
```python
model.stage2_tamil_finetuning(
    "Preprocessing/tamil_chunks_with_summaries.json",
    "stage2_tamil_results.json"
)
```

## Output Files

- `stage1_english_results.json` - English pre-training results
- `stage2_tamil_results.json` - **Final Tamil summaries**

## Troubleshooting

### "Ollama not running"
```bash
# Start Ollama server
ollama serve
```

### "Model not found"
```bash
# Pull LLaMA2
ollama pull llama2
```

### "Connection timeout"
- Check if Ollama is running on port 11434
- Try: `curl http://localhost:11434/api/tags`

### "Out of memory"
- Close other applications
- Use smaller model: `ollama pull llama2:7b-chat`

## Expected Runtime

- **Stage 1 (English)**: ~5-10 minutes (depends on data size)
- **Stage 2 (Tamil)**: ~10-20 minutes (depends on data size)
- **Total**: ~15-30 minutes

## Verification

Check if it's working:
```bash
# Should show JSON with summaries
cat stage2_tamil_results.json
```

## Key Features

✓ Two-stage transfer learning (English → Tamil)
✓ Uses LLaMA2 (7B parameters)
✓ Implements equations (2-7) from base paper
✓ Local inference (no API keys needed)
✓ Progress bars and error handling
✓ Automatic evaluation metrics

## Next Steps

After successful run:
1. Check `stage2_tamil_results.json` for Tamil summaries
2. Compare with original summaries
3. Evaluate quality metrics (ROUGE, BLEU)
4. Fine-tune parameters if needed

## Support

For issues:
1. Check `test_setup.py` output
2. Verify data files exist in `Preprocessing/`
3. Ensure Ollama is running
4. Check Python version (3.8+)
