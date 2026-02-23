"""Stage A: Rule-based text preprocessing for catalog content."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Dict, List, Optional


class TextPreprocessor:
    """Cleans and lightly structures product catalog text."""

    def __init__(self) -> None:
        self._emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"
            "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF"
            "\U0001F1E0-\U0001F1FF"
            "\U00002702-\U000027B0"
            "\U000024C2-\U0001F251"
            "\U0001F900-\U0001F9FF"
            "\U0001FA00-\U0001FAFF"
            "]+",
            flags=re.UNICODE,
        )
        self._fluff_patterns = [
            r"click here.*?for.*?(?:more|details|info)",
            r"visit our (?:website|store)",
            r"check out our",
            r"follow us on",
            r"subscribe to",
            r"limited time offer",
            r"act now",
            r"don't miss out",
            r"order today",
            r"buy now",
            r"shop now",
        ]

    @staticmethod
    def _remove_urls(text: str) -> str:
        return re.sub(r"http[s]?://\S+", " ", text)

    @staticmethod
    def _normalize_unicode(text: str) -> str:
        text = unicodedata.normalize("NFKD", text)
        return "".join(c for c in text if not unicodedata.combining(c))

    @staticmethod
    def _normalize_spacing(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip()

    @staticmethod
    def _extract_ipq(text: str) -> Optional[str]:
        match = re.search(r"(?:IPQ|Item Pack Quantity|Pack of|Quantity)[:\s]*(\d+)", text, re.IGNORECASE)
        return match.group(1) if match else None

    @staticmethod
    def _extract_bullets(text: str) -> List[str]:
        bullets = re.findall(r"[•\-*]\s*([^\n•\-*]+)", text)
        return [b.strip() for b in bullets if len(b.strip()) > 10]

    def preprocess(self, text: str) -> Dict[str, object]:
        if not text or not isinstance(text, str):
            return {"cleaned_text": "", "ipq": None, "bullet_points": []}

        ipq = self._extract_ipq(text)
        bullet_points = self._extract_bullets(text)

        text = html.unescape(text)
        text = self._emoji_pattern.sub(" ", text)
        text = self._normalize_unicode(text)
        text = self._remove_urls(text)
        for pattern in self._fluff_patterns:
            text = re.sub(pattern, " ", text, flags=re.IGNORECASE)
        text = self._normalize_spacing(text).lower()

        return {"cleaned_text": text, "ipq": ipq, "bullet_points": bullet_points}
