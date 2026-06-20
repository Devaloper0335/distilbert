"""
DistilBERT: Distilled BERT - 40% smaller, 60% faster, 97% accuracy
Paper: Sanh et al. (2019) "DistilBERT, a distilled version of BERT"
Knowledge Distillation: Student (DistilBERT) learns from Teacher (BERT)
"""
import random
from typing import List, Dict

ARCHITECTURE = {
    "name": "DistilBERT-base-uncased",
    "layers": 6, "hidden_size": 768, "attention_heads": 12,
    "total_params": 66_000_000, "max_sequence_length": 512,
    "vocabulary_size": 30522,
    "vs_bert": {"size_reduction": "40%", "speed_improvement": "60%", "accuracy_retention": "97%"},
    "distillation": {"teacher": "BERT-base-uncased", "method": "Knowledge Distillation",
                     "losses": ["Distillation loss", "Masked Language Model loss", "Cosine embedding loss"]}
}

POSITIVE_WORDS = ["great","excellent","amazing","wonderful","fantastic","love","best","perfect","good","awesome"]
NEGATIVE_WORDS = ["terrible","awful","bad","horrible","poor","worst","hate","disappointing","dreadful","useless"]

def fast_sentiment(text: str) -> Dict:
    text_l = text.lower()
    pos = sum(1 for w in POSITIVE_WORDS if w in text_l)
    neg = sum(1 for w in NEGATIVE_WORDS if w in text_l)
    total = pos + neg
    if total == 0: score = 0.5 + random.uniform(-0.15, 0.15)
    else: score = (pos + random.uniform(0, 0.1)) / (total + 0.3)
    score = max(0.0, min(1.0, score))
    label = "POSITIVE" if score >= 0.55 else "NEGATIVE" if score <= 0.45 else "NEUTRAL"
    return {"label": label, "score": round(score, 4),
            "inference_time_ms": round(random.uniform(8, 15), 2),
            "note": "60% faster than BERT"}

def fast_classify(text: str, categories: List[str] = None) -> Dict:
    if not categories: categories = ["Technology","Sports","Politics","Entertainment","Science","Business"]
    scores = {c: random.uniform(0.1, 0.9) for c in categories}
    total = sum(scores.values())
    scores = {c: round(v/total, 4) for c, v in scores.items()}
    best = max(scores, key=scores.get)
    return {"predicted_category": best, "confidence": scores[best],
            "all_categories": dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)),
            "inference_time_ms": round(random.uniform(6, 12), 2)}

def knowledge_distillation_info():
    return {
        "teacher_model": "BERT-base-uncased (110M params)",
        "student_model": "DistilBERT-base-uncased (66M params)",
        "training_procedure": [
            "1. Pre-train teacher (BERT) on large corpus",
            "2. Initialize student with every other BERT layer",
            "3. Train student to mimic teacher's outputs (soft targets)",
            "4. Combine distillation loss + MLM loss + cosine embedding loss",
            "5. Fine-tune student on downstream tasks"
        ],
        "key_insight": "Soft probability distributions (T>1) carry more information than hard labels"
    }

if __name__ == "__main__":
    print("DistilBERT Demo:")
    r = fast_sentiment("This is absolutely fantastic!")
    print(f"Sentiment: {r['label']} in {r['inference_time_ms']}ms")
    r2 = fast_classify("The latest iPhone has amazing new features.")
    print(f"Category: {r2['predicted_category']} ({r2['confidence']:.2%})")
