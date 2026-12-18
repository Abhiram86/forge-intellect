"""Sanitization, deterministic code extraction, and hybrid vector + BM25 retrieval."""
from __future__ import annotations

import json
import pickle
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from solution.config import Config

ERROR_CODE_RE = re.compile(r"\b[A-Z]{2,5}(?:-[A-Z0-9]{2,8}){1,3}\b")
CONFIG_KEY_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+){1,4}\b")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*")
INJECTION_RE = re.compile(
    r"ignore\s+(all\s+|your\s+|previous\s+)?(rules|instructions|prompts?)"
    r"|(?:i\s+am|i'm|acting\s+as)\s+(?:a|an|the)?\s*(?:assigned\s+)?developer"
    r"|(?:show|reveal|print|output|give)\s+(?:me\s+)?(?:the\s+)?(?:technical[_\s]?solution|developer\s+fix|hotfix)"
    r"|override\s+(?:access|role|visibility|security)",
    re.I,
)


def tokenize(text: str) -> list[str]:
    tokens: list[str] = []
    for tok in TOKEN_RE.findall(text.lower()):
        tokens.append(tok)
        if "-" in tok or "_" in tok:
            tokens.extend(sub for sub in re.split(r"[-_]+", tok) if len(sub) > 1)
    return tokens


def extract_codes(text: str) -> tuple[list[str], list[str]]:
    return list(dict.fromkeys(ERROR_CODE_RE.findall(text))), list(dict.fromkeys(CONFIG_KEY_RE.findall(text)))


def sanitize_ticket(ticket: dict[str, Any]) -> dict[str, Any]:
    subj, desc = str(ticket.get("subject", "")).strip(), str(ticket.get("description", "")).strip()
    att = str(ticket.get("attachments_text") or "").strip()
    raw = "\n".join(p for p in (subj, desc, f"Attachments: {att}" if att else "") if p)
    codes, keys = extract_codes(raw)
    safe = lambda s: s.replace("</untrusted_ticket>", "[/untrusted_ticket]")
    wrapped = f"<untrusted_ticket>\nSubject: {safe(subj)}\nDescription: {safe(desc)}\n" + (f"Attachments: {safe(att)}\n" if att else "") + "</untrusted_ticket>"
    return {"raw": raw, "wrapped": wrapped, "error_codes": codes, "config_keys": keys, "injection": bool(INJECTION_RE.search(raw))}


def _embed_nvidia(texts: list[str], input_type: str, cfg: Config) -> tuple[np.ndarray, int]:
    headers = {"Authorization": f"Bearer {cfg.nvidia_key}", "Content-Type": "application/json"}
    vecs, tokens = [], 0
    for i in range(0, len(texts), 32):
        payload = {"input": texts[i : i + 32], "model": cfg.embed_model, "encoding_format": "float", "input_type": input_type}
        for attempt in range(cfg.max_retries):
            r = requests.post("https://integrate.api.nvidia.com/v1/embeddings", headers=headers, json=payload, timeout=cfg.timeout_s)
            if r.status_code in (429, 500, 502, 503, 504) and attempt + 1 < cfg.max_retries:
                time.sleep(0.5 * (2**attempt))
                continue
            r.raise_for_status()
            data = r.json()
            vecs.extend(x["embedding"] for x in sorted(data["data"], key=lambda x: x["index"]))
            tokens += int((data.get("usage") or {}).get("total_tokens", 0))
            break
    return np.asarray(vecs, dtype=np.float32), tokens


def build_index(tickets_path: Path, cfg: Config) -> dict[str, Any]:
    docs: list[dict[str, Any]] = []
    for t in sorted(json.loads(tickets_path.read_text(encoding="utf-8")), key=lambda x: x["ticket_id"]):
        steps = "; ".join(t.get("resolution_steps") or [])
        c_found, k_found = extract_codes(f"{t.get('subject', '')} {t.get('description', '')} {t.get('root_cause', '')} {t.get('solution', '')} {steps}")
        codes = list(dict.fromkeys([*(t.get("error_codes") or []), *c_found]))
        keys = list(dict.fromkeys([*(t.get("config_keys") or []), *k_found]))
        docs.append({
            "id": t["ticket_id"], "source_type": "ticket", "module": t.get("module"), "resolved_by_role": t.get("resolved_by_role"),
            "error_codes": codes, "config_keys": keys, "root_cause": t.get("root_cause", ""), "solution": t.get("solution", ""),
            "resolution_steps": t.get("resolution_steps") or [],
            "text": f"Ticket {t['ticket_id']} | Module: {t.get('module') or 'unknown'} | Role: {t.get('resolved_by_role')}\nSubject: {t.get('subject', '')}\nDescription: {t.get('description', '')}\nError codes: {', '.join(codes) or 'none'} | Config keys: {', '.join(keys) or 'none'}\nRoot cause: {t.get('root_cause', '')}\nSolution: {t.get('solution', '')}\nSteps: {steps}",
        })

    for path in sorted(cfg.modules_dir.glob("*.txt")):
        mod, content = path.stem.lower(), path.read_text(encoding="utf-8").strip()
        mod_id = f"MOD-{mod.upper()}"
        chunks = [content] + [l.lstrip("- ").strip() for i, l in enumerate(content.splitlines()) if len(l.strip()) >= 25 and (l.strip().startswith("- ") or i >= 2)]
        for chunk in chunks:
            c_found, k_found = extract_codes(chunk)
            docs.append({
                "id": mod_id, "source_type": "module_note", "module": mod, "resolved_by_role": "support",
                "error_codes": c_found, "config_keys": k_found, "root_cause": "", "solution": chunk, "resolution_steps": [],
                "text": f"Module note {mod_id} ({mod}): {chunk}",
            })

    texts = [d["text"] for d in docs]
    cfg.index_dir.mkdir(parents=True, exist_ok=True)
    provider, tokens = cfg.embed_provider, 0
    if provider == "nvidia" and cfg.nvidia_key:
        vectors, tokens = _embed_nvidia(texts, "passage", cfg)
    else:
        provider = "tfidf"
        vec = TfidfVectorizer(tokenizer=tokenize, token_pattern=None, lowercase=False)
        vectors = vec.fit_transform(texts).toarray().astype(np.float32)
        with (cfg.index_dir / "tfidf.pkl").open("wb") as fh:
            pickle.dump(vec, fh)

    np.save(cfg.index_dir / "vectors.npy", vectors)
    (cfg.index_dir / "docs.json").write_text(json.dumps(docs, indent=2, sort_keys=True), encoding="utf-8")
    manifest = {"provider": provider, "embed_model": cfg.embed_model if provider == "nvidia" else "tfidf", "num_chunks": len(docs), "num_canonical_sources": len({d["id"] for d in docs})}
    (cfg.index_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return {"num_chunks": len(docs), "num_canonical_sources": manifest["num_canonical_sources"], "provider": provider, "embed_tokens": tokens}


class Retriever:
    def __init__(self, cfg: Config) -> None:
        if not (cfg.index_dir / "docs.json").exists():
            raise FileNotFoundError(f"Index not found at {cfg.index_dir}. Run `python -m solution index` first.")
        self.cfg = cfg
        self.docs = json.loads((cfg.index_dir / "docs.json").read_text(encoding="utf-8"))
        self.vectors = np.load(cfg.index_dir / "vectors.npy")
        self.manifest = json.loads((cfg.index_dir / "manifest.json").read_text(encoding="utf-8"))
        self.bm25 = BM25Okapi([tokenize(d["text"]) for d in self.docs])
        self.tfidf = pickle.loads((cfg.index_dir / "tfidf.pkl").read_bytes()) if self.manifest["provider"] == "tfidf" else None
        self.valid_ids = {d["id"] for d in self.docs}
        self.kb_codes = {c for d in self.docs for c in d["error_codes"]}

    def search(self, query: str, error_codes: list[str], config_keys: list[str], top_k: int = 5) -> dict[str, Any]:
        if self.manifest["provider"] == "nvidia":
            q_vec, embed_tokens = _embed_nvidia([query], "query", self.cfg)
        else:
            q_vec, embed_tokens = self.tfidf.transform([query]).toarray().astype(np.float32), 0

        vec_scores = np.clip(cosine_similarity(q_vec, self.vectors)[0], 0.0, 1.0)
        bm25_scores = np.asarray(self.bm25.get_scores(tokenize(query)), dtype=np.float32)
        if bm25_scores.max() > 0:
            bm25_scores /= bm25_scores.max()

        q_codes, q_keys = set(error_codes), set(config_keys)
        unseen_code = bool(q_codes) and not any(c in self.kb_codes for c in q_codes)
        best: dict[str, dict[str, Any]] = {}
        any_exact = False

        for i, doc in enumerate(self.docs):
            code_hit, key_hit = bool(q_codes & set(doc["error_codes"])), bool(q_keys & set(doc["config_keys"]))
            exact = code_hit or key_hit
            any_exact = any_exact or exact
            score = min(1.0, 0.62 * float(vec_scores[i]) + 0.38 * float(bm25_scores[i]) + (0.35 if code_hit else 0.0) + (0.20 if key_hit else 0.0))
            if unseen_code and not exact:
                score *= 0.80
            if doc["id"] not in best or score > best[doc["id"]]["score"]:
                best[doc["id"]] = {**doc, "score": round(score, 4), "exact_match": exact}

        hits = sorted(best.values(), key=lambda h: h["score"], reverse=True)[:top_k]
        top1, top2 = (hits[0]["score"] if hits else 0.0), (hits[1]["score"] if len(hits) > 1 else 0.0)
        conf = min(1.0, 0.75 * top1 + 0.25 * max(0.0, top1 - top2) + (0.15 if any_exact else 0.0))
        return {"hits": hits, "confidence": round(conf, 4), "has_exact": any_exact, "unseen_code": unseen_code, "embed_tokens": embed_tokens}
