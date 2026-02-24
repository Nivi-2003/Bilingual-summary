# Cross-Lingual Transfer Learning for Tamil Summarization

## Overview
This implements the two-stage cross-lingual transfer learning approach using **LLaMA2** for Tamil text summarization.

## Architecture

### Stage 1: English Pre-training (Source Language)
- **Equations (2-4)** from base paper
- Pre-train on English summarization data
- Learn general summarization patterns

### Stage 2: Tamil Fine-tuning (Target Language)  
- **Equations (5-7)** from base paper
- Transfer knowledge to Tamil
- Adapt to Tamil language structure

## Requirements

```bash
pip install -r requirements.txt
```

**Prerequisites:**
- Ollama installed and running
- LLaMA2 model pulled: `ollama pull llama2`

## Quick Start

### 1. Test Setup
```bash
python test_setup.py
```

### 2. Run Cross-Lingual Transfer
```bash
python run_cross_lingual.py
```

## Files

- `run_cross_lingual.py` - Main implementation
- `test_setup.py` - Verify setup before running
- `requirements.txt` - Python dependencies

## Data Files

- **English**: `Preprocessing/unit1_chunks_with_summary_eng.json`
- **Tamil**: `Preprocessing/tamil_chunks_with_summaries.json`

## Output

- `stage1_english_results.json` - English pre-training results
- `stage2_tamil_results.json` - Tamil fine-tuning results (final output)

## Implementation Details

### Cross-Lingual Transfer Process

1. **Stage 1 (English)**:
   - Process English text-summary pairs
   - LLaMA2 learns summarization task
   - Hidden representations: h_i,t = LLaMA2_θ(x_i,t)

2. **Stage 2 (Tamil)**:
   - Transfer learned knowledge to Tamil
   - Fine-tune on Tamil text-summary pairs
   - Cross-entropy loss: L_CE = -Σ y_i,t * log(f_θ(x_i)_t)

### Model: LLaMA2

- **Architecture**: Transformer-based causal language model
- **Parameters**: 7B (via Ollama)
- **Context**: 4096 tokens
- **Deployment**: Local via Ollama API

## Notes

- Uses Ollama for efficient local inference
- Implements equations (2-7) from base paper
- Temperature=0.7 for balanced creativity
- 0.3s delay between requests to avoid overload

## Troubleshooting

**Ollama not running:**
```bash
ollama serve
```

**LLaMA2 not found:**
```bash
ollama pull llama2
```

**Out of memory:**
- Reduce batch processing
- Use smaller model: `ollama pull llama2:7b-chat`
