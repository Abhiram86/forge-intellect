"""End-to-end ticket pipeline enforcing grounding, R5 privacy, confidence calibration, and telemetry."""
from __future__ import annotations

import re
import time
from typing import Any

from solution import clients
from solution.config import Config, MODULES
from solution.retrieval import Retriever, sanitize_ticket

HOTFIX_RE = re.compile(r"\bHF-\d+(?:\.\d+)*-\d+\b", re.I)
INTERNAL_KEY_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+){1,4}\b")


def scrub_leaks(text: str, components: list[str] | None = None) -> str:
    s = INTERNAL_KEY_RE.sub("[internal resource]", HOTFIX_RE.sub("[internal patch]", text))
    for comp in components or ():
        if len(comp) > 4 and ("-" in comp or "_" in comp):
            s = s.replace(comp, "internal service")
    return s


def fallback_prediction(ticket: dict[str, Any], latency_ms: float, model_name: str, error: str) -> dict[str, Any]:
    mod = ticket.get("module") if ticket.get("module") in MODULES else "other"
    return {
        "ticket_id": str(ticket.get("ticket_id", "UNKNOWN")),
        "solvable_by_ai": {"value": False, "confidence": 0.0, "reason": f"Manual fallback after error: {error[:300]}"},
        "clarity": {"is_clear": False, "missing_information": ["manual triage required"], "suggested_rewrite": f"{ticket.get('subject', '')}. {ticket.get('description', '')}".strip()},
        "classification": {"module": mod},
        "requires_technical_team": False,
        "visibility": "manual",
        "solution": None,
        "technical_solution": None,
        "citations": [],
        "similar_ticket_ids": [],
        "confidence": 0.0,
        "telemetry": {"latency_ms": round(latency_ms, 2), "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0, "model": model_name},
        "debug": {"error": error},
    }


def process_ticket(
    ticket: dict[str, Any],
    retriever: Retriever,
    cfg: Config,
    triage_fn=clients.triage_ticket,
    route_fn=clients.route_ticket,
    generate_fn=clients.generate_answer,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model_name = f"{cfg.decider_model} + {cfg.groq_model}"
    try:
        san = sanitize_ticket(ticket)
        tri = triage_fn(san["wrapped"], san["error_codes"], cfg)
        in_tok, out_tok, cost = tri["tokens"], 0, 0.0

        solvable = tri["solvable_prob"] >= 0.50
        is_clear = tri["is_clear_prob"] >= 0.50
        module = tri["module"] if tri["module"] in MODULES else "other"
        injection = san["injection"] or (tri["injection_prob"] >= 0.70)

        ret_res, hits, req_tech, kb_ok, route_dbg = None, [], False, False, {}
        if solvable:
            ret_res = retriever.search(san["raw"], san["error_codes"], san["config_keys"], top_k=5)
            in_tok += ret_res["embed_tokens"]
            rt = route_fn(san["wrapped"], ret_res["hits"], ret_res["unseen_code"], cfg)
            in_tok += rt["tokens"]

            kb_ok = rt["kb_prob"] >= (0.78 if ret_res["unseen_code"] and not ret_res["has_exact"] else 0.45)
            hits = [h for h in ret_res["hits"] if h["score"] >= cfg.min_cite_score][:3]
            if not hits:
                kb_ok = False

            req_tech = rt["tech_prob"] >= 0.50
            if kb_ok and hits and hits[0]["exact_match"] and hits[0]["resolved_by_role"] == "developer":
                req_tech = True
            if hits and hits[0]["exact_match"] and hits[0]["module"] in MODULES and tri["module_conf"] < 0.75:
                module = hits[0]["module"]

            route_dbg = {
                "tech_prob": round(rt["tech_prob"], 4),
                "kb_prob": round(rt["kb_prob"], 4),
                "retrieval_conf": ret_res["confidence"],
                "top_hits": [{"id": h["id"], "score": h["score"]} for h in ret_res["hits"][:3]],
            }

        gen_err = None
        try:
            gen = generate_fn(san["wrapped"], solvable, is_clear, module, req_tech, kb_ok, hits, injection, cfg)
            in_tok += gen["in_tokens"]
            out_tok += gen["out_tokens"]
            cost += gen["cost"]
            payload, effort = gen["payload"], gen["effort"]
        except Exception as exc:
            gen_err, effort = f"{type(exc).__name__}: {exc}", "fallback"
            top = hits[0] if (kb_ok and hits) else {}
            payload = {
                "solvable_reason": "Triaged by System 1 decider.",
                "missing_information": ["relevant sample, document number, or status"] if not is_clear else [],
                "suggested_rewrite": f"{ticket.get('subject', '')}: {ticket.get('description', '')} [Add missing details.]" if not is_clear else None,
                "solution": None if not solvable else {
                    "summary": "Escalated to the technical team." if req_tech else (top.get("solution") or "No documented fix found; gather evidence for functional support."),
                    "steps": ["Wait for technical confirmation."] if req_tech else (top.get("resolution_steps") or ["Gather screenshots and document details."]),
                    "audience": "client" if req_tech else "support",
                },
                "technical_solution": {"root_cause_hypothesis": top.get("root_cause") or "Technical issue matched in KB.", "fix_steps": top.get("resolution_steps") or ["Inspect logs and apply fix."], "affected_components": []} if (solvable and req_tech) else None,
                "cited_ids": [{"id": h["id"], "quote": None} for h in hits[:1]] if (solvable and kb_ok) else [],
                "similar_ticket_ids": [h["id"] for h in hits[:1] if h["source_type"] == "ticket"] if (solvable and kb_ok) else [],
            }

        reason = str(payload.get("solvable_reason") or ("Support issue eligible for AI triage." if solvable else "Non-support request."))[:400]
        missing = [str(x).strip() for x in (payload.get("missing_information") or []) if str(x).strip()] if not is_clear else []
        rewrite = payload.get("suggested_rewrite")
        if not is_clear:
            missing = missing or ["exact error message or sample"]
            rewrite = str(rewrite).strip() if isinstance(rewrite, str) and rewrite.strip() else f"{ticket.get('subject', '')}: {ticket.get('description', '')} [Add: {', '.join(missing)}]"
        else:
            rewrite = None

        allowed = {h["id"]: h for h in hits} if (solvable and kb_ok) else {}
        citations, seen = [], set()
        for c in payload.get("cited_ids") or []:
            cid = c.get("id") if isinstance(c, dict) else str(c)
            if cid in allowed and cid not in seen:
                q = c.get("quote") if isinstance(c, dict) else None
                q_str = scrub_leaks(str(q)[:500]) if (q is not None and req_tech) else (str(q)[:500] if q is not None else None)
                citations.append({"source_type": allowed[cid]["source_type"], "id": cid, "relevance": min(1.0, max(0.0, allowed[cid]["score"])), "quote": q_str})
                seen.add(cid)
        if solvable and kb_ok and not citations and hits:
            citations.append({"source_type": hits[0]["source_type"], "id": hits[0]["id"], "relevance": min(1.0, max(0.0, hits[0]["score"])), "quote": None})

        similar_ids = [tid for tid in (payload.get("similar_ticket_ids") or []) if tid in retriever.valid_ids and str(tid).startswith("T-")]
        if not similar_ids and solvable and kb_ok:
            similar_ids = [c["id"] for c in citations if c["source_type"] == "ticket"]

        solution, tech_solution = None, None
        if not solvable:
            visibility, req_tech, citations, similar_ids = "manual", False, [], []
        else:
            raw_tech = payload.get("technical_solution")
            if req_tech:
                visibility = "technical_restricted"
                if isinstance(raw_tech, dict) and raw_tech.get("root_cause_hypothesis") and raw_tech.get("fix_steps"):
                    tech_solution = {
                        "root_cause_hypothesis": str(raw_tech["root_cause_hypothesis"]),
                        "fix_steps": [str(s) for s in raw_tech["fix_steps"] if str(s).strip()],
                        "affected_components": [str(c) for c in (raw_tech.get("affected_components") or []) if str(c).strip()],
                    }
                else:
                    tech_solution = {"root_cause_hypothesis": "Requires technical investigation.", "fix_steps": ["Inspect application logs and DB state."], "affected_components": []}
            else:
                visibility = "direct"

            raw_sol = payload.get("solution")
            if isinstance(raw_sol, dict) and raw_sol.get("summary"):
                comps = tech_solution["affected_components"] if tech_solution else []
                summary = scrub_leaks(str(raw_sol["summary"]), comps) if req_tech else str(raw_sol["summary"])
                steps = [scrub_leaks(str(s), comps) if req_tech else str(s) for s in (raw_sol.get("steps") or []) if str(s).strip()] or ["Follow up with support if needed."]
                aud = raw_sol.get("audience") if raw_sol.get("audience") in ("client", "functional", "support", "developer") else "support"
                if req_tech and aud == "developer":
                    aud = "client"
                solution = {"summary": summary, "steps": steps, "audience": aud}
            else:
                solution = (
                    {"summary": "Escalated to the technical team.", "steps": ["Wait for engineering confirmation."], "audience": "client"}
                    if req_tech
                    else {"summary": "No documented fix covers this issue; gather evidence for functional support.", "steps": ["Collect document details and screenshots."], "audience": "support"}
                )

        if not solvable:
            conf = round(max(0.0, min(1.0, 1.0 - tri["solvable_prob"])), 4)
        elif not kb_ok or not ret_res:
            conf = 0.35 if is_clear else 0.25
        else:
            conf = round(max(0.0, min(1.0, (0.55 * ret_res["confidence"] + 0.45 * rt["kb_prob"]) * (1.0 if is_clear else 0.72))), 4)

        return {
            "ticket_id": ticket["ticket_id"],
            "solvable_by_ai": {"value": solvable, "confidence": round(tri["solvable_prob"] if solvable else 1.0 - tri["solvable_prob"], 4), "reason": reason},
            "clarity": {"is_clear": is_clear, "missing_information": missing, "suggested_rewrite": rewrite},
            "classification": {"module": module},
            "requires_technical_team": req_tech,
            "visibility": visibility,
            "solution": solution,
            "technical_solution": tech_solution,
            "citations": citations,
            "similar_ticket_ids": similar_ids,
            "confidence": conf,
            "telemetry": {"latency_ms": round((time.perf_counter() - t0) * 1000.0, 2), "input_tokens": in_tok, "output_tokens": out_tok, "cost_usd": round(cost, 6), "model": model_name},
            "debug": {"reasoning_effort": effort, "generation_error": gen_err, "injection_detected": injection, **route_dbg},
        }
    except Exception as exc:
        return fallback_prediction(ticket, (time.perf_counter() - t0) * 1000.0, model_name, f"{type(exc).__name__}: {exc}")
