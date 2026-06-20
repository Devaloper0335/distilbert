# DistilBERT - Knowledge Distilled BERT

## Overview
DistilBERT is a smaller, faster, cheaper version of BERT (Hugging Face, 2019).

## Key Stats
- 40% smaller than BERT (66M vs 110M params)
- 60% faster inference
- Retains 97% of BERT's accuracy on GLUE benchmarks

## Architecture
- 6 transformer layers (vs 12 in BERT)
- 768 hidden dimensions
- 12 attention heads

## API (port 8006)
```bash
uvicorn api.main:app --port 8006
```

## Endpoints
- POST /sentiment, POST /classify
- GET /distillation-info, POST /benchmark
- GET /model-info, GET /health

## Paper
Sanh, V., et al. (2019). DistilBERT, a distilled version of BERT.
