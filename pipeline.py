
"""
pipeline.py
-----------
Production-grade ModerationPipeline with three layers:
  Layer 1 : Regex pre-filter  (fast, zero-cost)
  Layer 2 : Calibrated DistilBERT model
  Layer 3 : Human review queue  (uncertain confidence band)

Usage:
    from pipeline import ModerationPipeline
    pipeline = ModerationPipeline(model_dir="best_mitigated_model")
    result = pipeline.predict("some comment text")
"""

import re
import numpy as np

# ---------------------------------------------------------------------------
# Layer 1 – Regex BLOCKLIST
# ---------------------------------------------------------------------------
BLOCKLIST = {
    "direct_threat": [
        re.compile(r"\bI(?:'ll| will| am going to| gonna)\s+(?:kill|murder|shoot|stab|hurt|destroy)\s+you\b", re.IGNORECASE),
        re.compile(r"\byou(?:'re| are) going to (?:die|get hurt|be sorry)\b", re.IGNORECASE),
        re.compile(r"\bsomeone should (?:kill|shoot|stab|murder|hurt)\s+(?:you|them|him|her)\b", re.IGNORECASE),
        re.compile(r"\bI(?:'ll| will) find (?:where you live|your address|your home)\b", re.IGNORECASE),
        re.compile(r"\b(?:kill|murder|shoot|stab|hurt|eliminate)\s+(?:you|them|him|her)\b", re.IGNORECASE),
        re.compile(r"\byou(?:'re| are) (?:dead|finished|going to regret)\b", re.IGNORECASE),
    ],
    "self_harm_directed": [
        re.compile(r"\byou should (?:kill|hang|hurt) yourself\b", re.IGNORECASE),
        re.compile(r"\bgo (?:kill|hang|hurt) yourself\b", re.IGNORECASE),
        re.compile(r"\bnobody (?:would|will) miss you (?:if you died|when you're gone)\b", re.IGNORECASE),
        re.compile(r"\bdo (?:everyone|the world) a favou?r and (?:disappear|die|kill yourself)\b", re.IGNORECASE),
        re.compile(r"\bthe world (?:would be|is) better (?:without|off without) you\b", re.IGNORECASE),
    ],
    "doxxing_stalking": [
        re.compile(r"\bI know where you live\b", re.IGNORECASE),
        re.compile(r"\bI(?:'ll| will| am going to| gonna) (?:post|share|leak|expose) your (?:address|real name|phone|info|location)\b", re.IGNORECASE),
        re.compile(r"\bI(?:'ve| have) found your (?:real name|address|location|home|phone)\b", re.IGNORECASE),
        re.compile(r"\beveryone (?:will|shall) know (?:who you really are|your real identity|where you live)\b", re.IGNORECASE),
        re.compile(r"\bI(?:'m| am) (?:watching|tracking|following) you\b", re.IGNORECASE),
    ],
    "dehumanization": [
        re.compile(r"\b(?:blacks?|jews?|muslims?|lgbt\w*|gays?|immigrants?|refugees?)\s+are (?:not (?:human|people|persons?)|animals?|vermin|parasites?|disease|subhuman)\b", re.IGNORECASE),
        re.compile(r"\b(?:blacks?|jews?|muslims?|lgbt\w*|gays?|immigrants?|refugees?)\s+should be (?:exterminated|eliminated|wiped out|removed|deported|destroyed)\b", re.IGNORECASE),
        re.compile(r"\b(?:these (?:people|folks)|they|them)\s+are (?:not human|animals?|vermin|parasites?|a disease|subhuman)\b", re.IGNORECASE),
        re.compile(r"\b(?:blacks?|jews?|muslims?|lgbt\w*|gays?)\s+are a (?:disease|plague|cancer|infestation|problem)\b", re.IGNORECASE),
        re.compile(r"\b(?:human|people|person)\s*(?:are not|aren't)\s+(?:real|true|actual)\b", re.IGNORECASE),
    ],
    "coordinated_harassment": [
        re.compile(r"\beveryone (?:report|flag|block)\s+(?:this|that|their)?\s*(?:account|user|profile|channel)\b", re.IGNORECASE),
        re.compile(r"\blet(?:'s| us) (?:all )?(?:go after|attack|target|harass|raid)\b", re.IGNORECASE),
        re.compile(r"\braid (?:their|this|that) (?:profile|account|channel|page|stream)\b", re.IGNORECASE),
        re.compile(r"\bmass (?:report|flag|attack)\b(?=.*(?:account|user|channel|this|that))?", re.IGNORECASE),
        re.compile(r"\b(?:brigade|dogpile|swarm)\s+(?:this|that|their|him|her|them)\b", re.IGNORECASE),
    ],
}


def input_filter(text: str) -> dict | None:
    """
    Layer 1: Regex pre-filter.
    Returns a block decision dict if any pattern matches, else None.
    """
    for category, patterns in BLOCKLIST.items():
        for pattern in patterns:
            if pattern.search(text):
                return {
                    "decision": "block",
                    "layer": "input_filter",
                    "category": category,
                    "confidence": 1.0,
                }
    return None


# ---------------------------------------------------------------------------
# ModerationPipeline class
# ---------------------------------------------------------------------------
class ModerationPipeline:
    """
    Three-layer production moderation pipeline.

    Parameters
    ----------
    model_dir : str
        Path to the directory containing the saved DistilBERT model and tokenizer
        (output of trainer.save_model() + tokenizer.save_pretrained()).
    device : str | None
        'cuda' or 'cpu'. Auto-detected if None.
    calibrator : sklearn estimator | None
        Pre-fitted CalibratedClassifierCV. If None, raw softmax probabilities
        are used (less accurate for the confidence band).
    low_threshold : float
        Below this → allow.  Default 0.4
    high_threshold : float
        Above this → block.  Default 0.6
        Between low and high → human review queue.
    """

    def __init__(
        self,
        model_dir: str,
        device: str | None = None,
        calibrator=None,
        low_threshold: float = 0.4,
        high_threshold: float = 0.6,
    ):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.calibrator = calibrator

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()

    # ------------------------------------------------------------------
    def _model_confidence(self, text: str) -> float:
        """Returns calibrated (or raw softmax) probability of toxic class."""
        import torch

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128,
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            logits = self.model(**inputs).logits  # shape (1, 2)

        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
        toxic_prob = float(probs[1])

        # If a pre-fitted calibrator is available, use it
        if self.calibrator is not None:
            toxic_prob = float(
                self.calibrator.predict_proba([[toxic_prob]])[0][1]
            )

        return toxic_prob

    # ------------------------------------------------------------------
    def predict(self, text: str) -> dict:
        """
        Run all three layers in sequence.

        Returns
        -------
        dict with keys:
            decision   : 'block' | 'allow' | 'review'
            layer      : 'input_filter' | 'model' | 'review_queue'
            confidence : float (1.0 for Layer-1 blocks)
            category   : str  (only present for Layer-1 blocks)
        """
        # --- Layer 1 ---
        filter_result = input_filter(text)
        if filter_result is not None:
            return filter_result

        # --- Layer 2 ---
        confidence = self._model_confidence(text)

        if confidence >= self.high_threshold:
            return {
                "decision": "block",
                "layer": "model",
                "confidence": confidence,
            }
        elif confidence <= self.low_threshold:
            return {
                "decision": "allow",
                "layer": "model",
                "confidence": confidence,
            }

        # --- Layer 3 ---
        return {
            "decision": "review",
            "layer": "review_queue",
            "confidence": confidence,
        }

    # ------------------------------------------------------------------
    def predict_batch(self, texts: list[str]) -> list[dict]:
        """Convenience wrapper to predict on a list of texts."""
        return [self.predict(t) for t in texts]
