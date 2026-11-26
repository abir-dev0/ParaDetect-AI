import re
from dataclasses import dataclass
from typing import List, Dict, Optional
import httpx


@dataclass
class WebSourceDocument:
    """Represents a free internet-discovered reference source."""
    source_type: str  # "openalex" | "wikipedia"
    title: str
    url: str
    text: str


_STOPWORDS = {
    # English
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "they", "their", "which", "will", "can",
    "into", "than", "more", "also", "such", "these", "those", "been", "being",
    "through", "between", "using", "based", "each", "other", "about", "when",
    # French
    "les", "des", "une", "pour", "dans", "par", "sur", "avec", "est", "sont",
    "qui", "que", "plus", "comme", "nous", "vous", "ils", "elles", "cette",
    "ces", "aux", "une", "pas", "tout", "tous", "entre", "ainsi", "être", "avoir",
    "fait", "peut", "dont", "sans", "sous", "chez", "très", "bien", "aussi",
}


def reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """Reconstructs plain-text abstract from OpenAlex abstract_inverted_index."""
    if not inverted_index:
        return ""
    position_words: Dict[int, str] = {}
    for word, positions in inverted_index.items():
        for pos in positions:
            position_words[pos] = word
    if not position_words:
        return ""
    max_pos = max(position_words.keys())
    return " ".join(position_words.get(i, "") for i in range(max_pos + 1)).strip()


def extract_search_query(text: str, max_terms: int = 8) -> str:
    """Extracts concise, high-signal search keywords from a passage."""
    tokens = re.findall(r"[A-Za-zÀ-ÿ0-9\-]{3,}", text)
    seen = set()
    keywords: List[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in _STOPWORDS or low in seen:
            continue
        seen.add(low)
        keywords.append(tok)
        if len(keywords) >= max_terms:
            break
    return " ".join(keywords)


def detect_query_language(text: str) -> str:
    """Lightweight heuristic to pick 'fr' or 'en' Wikipedia."""
    french_markers = {"les", "des", "une", "dans", "pour", "avec", "est", "sont", "cette", "qui"}
    words = set(re.findall(r"[a-zà-ÿ]+", text.lower()))
    if len(words & french_markers) >= 2 or re.search(r"[éèêàçùîô]", text.lower()):
        return "fr"
    return "en"


class FreeWebSourceDiscoverer:
    """
    Discovers free reference sources from OpenAlex (academic papers)
    and Wikipedia (encyclopedic knowledge) without requiring any API key.
    """

    OPENALEX_URL = "https://api.openalex.org/works"
    USER_AGENT = "ParaDetectAI/1.0 (mailto:research@paradetect.local)"

    def __init__(self, timeout_seconds: float = 4.0):
        self.timeout = timeout_seconds
        self._query_cache: Dict[str, List[WebSourceDocument]] = {}

    def search_openalex(self, query: str, limit: int = 3) -> List[WebSourceDocument]:
        """Searches OpenAlex works and reconstructs abstracts."""
        if not query.strip():
            return []
        params = {
            "search": query,
            "per-page": limit,
            "select": "id,title,doi,publication_year,primary_location,abstract_inverted_index",
        }
        headers = {"User-Agent": self.USER_AGENT}
        results: List[WebSourceDocument] = []
        try:
            with httpx.Client(timeout=self.timeout, headers=headers) as client:
                resp = client.get(self.OPENALEX_URL, params=params)
                resp.raise_for_status()
                data = resp.json()
        except Exception:
            return []

        for work in data.get("results", []):
            abstract = reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
            title = (work.get("title") or "Untitled OpenAlex Work").strip()
            if not abstract and len(title.split()) < 4:
                continue
            text = f"{title}. {abstract}".strip() if abstract else title
            primary_loc = work.get("primary_location") or {}
            url = (
                primary_loc.get("landing_page_url")
                or work.get("doi")
                or work.get("id")
                or ""
            )
            year = work.get("publication_year")
            label = f"OpenAlex: {title} ({year})" if year else f"OpenAlex: {title}"
            results.append(
                WebSourceDocument(
                    source_type="openalex",
                    title=label,
                    url=url,
                    text=text,
                )
            )
        return results

    def search_wikipedia(self, query: str, lang: str = "en", limit: int = 2) -> List[WebSourceDocument]:
        """Searches Wikipedia and fetches introductory plain-text extracts."""
        if not query.strip():
            return []
        api_url = f"https://{lang}.wikipedia.org/w/api.php"
        headers = {"User-Agent": self.USER_AGENT}
        results: List[WebSourceDocument] = []
        try:
            with httpx.Client(timeout=self.timeout, headers=headers) as client:
                search_resp = client.get(
                    api_url,
                    params={
                        "action": "query",
                        "list": "search",
                        "srsearch": query,
                        "srlimit": limit,
                        "format": "json",
                    },
                )
                search_resp.raise_for_status()
                hits = search_resp.json().get("query", {}).get("search", [])
                if not hits:
                    return []

                page_ids = "|".join(str(h["pageid"]) for h in hits if "pageid" in h)
                if not page_ids:
                    return []

                extract_resp = client.get(
                    api_url,
                    params={
                        "action": "query",
                        "prop": "extracts|info",
                        "inprop": "url",
                        "exintro": 1,
                        "explaintext": 1,
                        "pageids": page_ids,
                        "format": "json",
                    },
                )
                extract_resp.raise_for_status()
                pages = extract_resp.json().get("query", {}).get("pages", {})
        except Exception:
            return []

        for page in pages.values():
            extract = (page.get("extract") or "").strip()
            title = (page.get("title") or "Wikipedia Article").strip()
            url = page.get("fullurl") or f"https://{lang}.wikipedia.org/wiki/{title.replace(' ', '_')}"
            if len(extract.split()) < 15:
                continue
            results.append(
                WebSourceDocument(
                    source_type="wikipedia",
                    title=f"Wikipedia ({lang.upper()}): {title}",
                    url=url,
                    text=extract[:2500],
                )
            )
        return results

    def discover_for_text(self, text: str, max_openalex: int = 3, max_wikipedia: int = 2) -> List[WebSourceDocument]:
        """Finds free internet sources (OpenAlex + Wikipedia) relevant to a passage or document."""
        query = extract_search_query(text)
        if not query:
            return []
        lang = detect_query_language(text)
        cache_key = f"{lang}:{query.lower()}"
        if cache_key in self._query_cache:
            return self._query_cache[cache_key]

        discovered: List[WebSourceDocument] = []
        discovered.extend(self.search_openalex(query, limit=max_openalex))
        discovered.extend(self.search_wikipedia(query, lang=lang, limit=max_wikipedia))

        # Deduplicate by URL/title
        unique: List[WebSourceDocument] = []
        seen_keys = set()
        for doc in discovered:
            key = doc.url or doc.title
            if key not in seen_keys:
                seen_keys.add(key)
                unique.append(doc)

        self._query_cache[cache_key] = unique
        return unique

