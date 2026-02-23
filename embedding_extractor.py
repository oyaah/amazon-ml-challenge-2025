"""LLaVA-based multimodal embedding extraction."""

from __future__ import annotations

import concurrent.futures
from io import BytesIO
from typing import List, Optional

import numpy as np
import requests
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, LlavaForConditionalGeneration

from text_preprocessing import TextPreprocessor
from llm_condenser import LLMCondenser


class EmbeddingExtractor:
    """Extracts 4096-dim embeddings from image + text using frozen LLaVA-1.5-7B."""

    def __init__(
        self,
        model_id: str = "llava-hf/llava-1.5-7b-hf",
        device: Optional[str] = None,
        use_stage_b: bool = True,
    ) -> None:
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.use_stage_b = use_stage_b

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = LlavaForConditionalGeneration.from_pretrained(
            model_id,
            torch_dtype=torch.float16 if self.device.startswith("cuda") else torch.float32,
            device_map="auto" if self.device.startswith("cuda") else None,
        )
        if not self.device.startswith("cuda"):
            self.model = self.model.to(self.device)
        self.model.eval()

        self.text_preprocessor = TextPreprocessor()
        self.llm_condenser = LLMCondenser() if use_stage_b else None
        self.placeholder_image = Image.new("RGB", (224, 224), color="gray")

    def download_image(self, url: str, timeout: int = 10) -> Image.Image:
        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            return Image.open(BytesIO(response.content)).convert("RGB")
        except Exception:
            return self.placeholder_image

    def download_images_parallel(self, urls: List[str], num_workers: int = 64) -> List[Image.Image]:
        results: List[Optional[Image.Image]] = [None] * len(urls)
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(self.download_image, url): idx for idx, url in enumerate(urls)}
            for future in tqdm(concurrent.futures.as_completed(futures), total=len(futures), desc="Downloading images"):
                results[futures[future]] = future.result()
        return [img if img is not None else self.placeholder_image for img in results]

    def preprocess_texts(self, texts: List[str], stage_b_batch_size: int = 128) -> List[str]:
        cleaned = [self.text_preprocessor.preprocess(t)["cleaned_text"] for t in tqdm(texts, desc="Stage A")]
        if self.llm_condenser is None:
            return cleaned
        return self.llm_condenser.condense_batch(cleaned, batch_size=stage_b_batch_size)

    def extract_batch(self, images: List[Image.Image], texts: List[str], batch_size: int = 32) -> np.ndarray:
        all_embeddings: List[np.ndarray] = []
        for i in tqdm(range(0, len(images), batch_size), desc="Extracting embeddings"):
            batch_images = images[i : i + batch_size]
            batch_texts = texts[i : i + batch_size]
            prompts = [f"<image>\nDescribe this product: {t}" for t in batch_texts]

            inputs = self.processor(text=prompts, images=batch_images, return_tensors="pt", padding=True).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True, return_dict=True)

            last_hidden = outputs.hidden_states[-1]
            batch_embeddings = last_hidden.mean(dim=1).cpu().numpy()
            all_embeddings.append(batch_embeddings)

        return np.vstack(all_embeddings)

    def process_dataset(
        self,
        texts: List[str],
        image_urls: List[str],
        batch_size: int = 32,
        num_download_workers: int = 64,
        stage_b_batch_size: int = 128,
    ) -> np.ndarray:
        processed_texts = self.preprocess_texts(texts, stage_b_batch_size=stage_b_batch_size)
        images = self.download_images_parallel(image_urls, num_workers=num_download_workers)
        return self.extract_batch(images, processed_texts, batch_size=batch_size)
