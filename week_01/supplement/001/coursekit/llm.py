"""Local retrieval and explicit opt-in provider integration; never embeds keys."""

import json
import os
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from rank_bm25 import BM25Okapi

from .data import path, SEED


def live_enabled():
    return os.environ.get("ALLOW_LIVE_LLM") == "1"


def live_model():
    """Instantiate a provider-native model only after the learner opts in."""
    if not live_enabled():
        raise RuntimeError(
            "Live API calls are disabled. Set ALLOW_LIVE_LLM=1 explicitly."
        )
    provider = os.environ.get("LLM_PROVIDER", "openrouter").casefold()
    if provider not in {"openrouter", "deepseek"}:
        raise ValueError("LLM_PROVIDER must be openrouter or deepseek")
    prefix = provider.upper()
    if not os.environ.get(prefix + "_API_KEY"):
        raise RuntimeError(
            f"Set {prefix}_API_KEY in your environment; never put it in a notebook."
        )
    model = os.environ.get(prefix + "_MODEL")
    if not model:
        raise RuntimeError(
            f"Set {prefix}_MODEL to an available model ID from that provider's current catalog."
        )
    common = {
        "model": model,
        "temperature": 0,
        "max_tokens": 256,
        "timeout": 30,
        "max_retries": 2,
    }
    if provider == "openrouter":
        from langchain_openrouter import ChatOpenRouter

        return ChatOpenRouter(**common)
    from langchain_deepseek import ChatDeepSeek

    return ChatDeepSeek(**common)


def chat_model(responses):
    """Offline responses are clearly labeled fixtures, never claimed as inference."""
    if live_enabled():
        return live_model()
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    return FakeListChatModel(responses=list(responses))


def qa_documents():
    return json.loads(path("qa_corpus").read_text(encoding="utf-8"))


def qa_questions():
    return json.loads(path("qa_questions").read_text(encoding="utf-8"))


class RetrievalIndex:
    """Honest lexical/latent-semantic baselines, not pretrained neural embeddings."""

    def __init__(self, documents):
        self.documents = list(documents)
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, max_features=20000, stop_words="english"
        )
        self.matrix = self.vectorizer.fit_transform([d["text"] for d in self.documents])
        dimensions = min(32, self.matrix.shape[0] - 1, self.matrix.shape[1] - 1)
        self.svd = TruncatedSVD(n_components=dimensions, random_state=SEED)
        self.vectors = normalize(self.svd.fit_transform(self.matrix))
        self.bm25 = BM25Okapi([self.tokens(d["text"]) for d in self.documents])

    @staticmethod
    def tokens(text):
        return re.findall(r"\w+", text.casefold())

    def scores(self, question):
        query = self.vectorizer.transform([question])
        lexical = (self.matrix @ query.T).toarray().ravel()
        latent = (self.vectors @ normalize(self.svd.transform(query)).T).ravel()
        bm25 = np.asarray(self.bm25.get_scores(self.tokens(question)))
        return lexical, latent, bm25

    def search(self, question, k=4, method="hybrid"):
        lexical, latent, bm25 = self.scores(question)
        if not np.any(lexical > 0):
            return []
        if method == "hybrid":
            score = np.zeros(len(self.documents))
            for values in [bm25, latent]:
                ranking = np.argsort(-values)[:40]
                score[ranking] += 1 / (60 + np.arange(1, len(ranking) + 1))
        else:
            score = {"tfidf": lexical, "latent": latent, "bm25": bm25}[method]
        order = np.argsort(-score)[:k]
        return [{**self.documents[i], "score": float(score[i])} for i in order]


def context_text(documents):
    return "\n\n".join(f"[{d['id']}] {d['title']}\n{d['text']}" for d in documents)


def validate_evidence(answer, documents):
    """Check IDs and direct quotations, not arbitrary semantic entailment."""
    allowed = {document["id"]: document["text"] for document in documents}
    if not answer.abstained and not answer.citations:
        raise ValueError("A non-abstained answer needs a source citation")
    if any(citation not in allowed for citation in answer.citations):
        raise ValueError("Unknown citation ID")
    for evidence in answer.evidence:
        if (
            evidence.source_id not in allowed
            or evidence.quote not in allowed[evidence.source_id]
        ):
            raise ValueError("Evidence quote is absent from the cited retrieved source")
    return answer
