"""Stage B: LLM condensing with FLAN-T5-base."""

from __future__ import annotations

from typing import List, Optional

import torch
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


class LLMCondenser:
    """Condenses cleaned text to compact summaries for multimodal encoding."""

    def __init__(
        self,
        model_name: str = "google/flan-t5-base",
        max_output_tokens: int = 150,
        device: Optional[str] = None,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.max_output_tokens = max_output_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.prompt_template = (
            "Task: Summarize and shorten product catalog data.\n"
            "Keep only 1-2 concise bullet points describing key product features important for price prediction.\n"
            "Preserve item name, value, and unit if available.\n\n"
            "Input:\n{text}"
        )

    def _truncate_words(self, text: str, max_words: int = 400) -> str:
        words = text.split()
        return " ".join(words[:max_words]) if len(words) > max_words else text

    def condense(self, text: str) -> str:
        if not text or len(text.strip()) < 20:
            return text

        prompt = self.prompt_template.format(text=text[:2000])
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=512, truncation=True).to(self.device)

        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_output_tokens,
                num_beams=2,
                early_stopping=True,
                do_sample=False,
            )

        condensed = self.tokenizer.decode(output[0], skip_special_tokens=True)
        return self._truncate_words(condensed, max_words=400)

    def condense_batch(self, texts: List[str], batch_size: int = 128) -> List[str]:
        outputs: List[str] = []
        for i in tqdm(range(0, len(texts), batch_size), desc="Stage B Condensing"):
            batch = texts[i : i + batch_size]
            prompts = [self.prompt_template.format(text=t[:2000]) for t in batch]
            inputs = self.tokenizer(
                prompts,
                return_tensors="pt",
                max_length=512,
                truncation=True,
                padding=True,
            ).to(self.device)

            with torch.no_grad():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=self.max_output_tokens,
                    num_beams=2,
                    early_stopping=True,
                    do_sample=False,
                )

            for row in generated:
                text = self.tokenizer.decode(row, skip_special_tokens=True)
                outputs.append(self._truncate_words(text, max_words=400))
        return outputs
