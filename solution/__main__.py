"""CLI entry point, metrics evaluation, and role-based ticket viewer."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, f1_score

from solution.config import Config, load_config
from solution.pipeline import fallback_prediction, process_ticket
from solution.retrieval import Retriever, build_index

ROLES = ("client", "support", "functional", "developer")


def calculate_metrics(items: list[dict[str, Any]], preds: list[dict[str, Any]]) -> dict[str, float]:
    if not items:
        return {k: 0.0 for k in ("solvability_accuracy", "clarity_f1", "technical_routing_f1", "citation_hit_rate", "avg_cost_usd_per_ticket")}
    solv_acc = accuracy_score([bool(it["gold"]["solvable_by_ai"]) for it in items], [p["solvable_by_ai"]["value"] for p in preds])
    clr_f1 = f1_score([not bool(it["gold"]["is_clear"]) for it in items], [not p["clarity"]["is_clear"] for p in preds], zero_division=1.0)
    tech_f1 = f1_score([bool(it["gold"]["requires_technical_team"]) for it in items], [p["requires_technical_team"] for p in preds], zero_division=1.0)
    cited = [(set(it["gold"].get("relevant_source_ids") or []), {c["id"] for c in p["citations"]}) for it, p in zip(items, preds) if it["gold"].get("relevant_source_ids")]
    cite_rate = sum(1 for g, p in cited if g & p) / len(cited) if cited else 0.0
    avg_cost = sum(p["telemetry"]["cost_usd"] for p in preds) / len(items)
    return {
        "solvability_accuracy": round(float(solv_acc), 4),
        "clarity_f1": round(float(clr_f1), 4),
        "technical_routing_f1": round(float(tech_f1), 4),
        "citation_hit_rate": round(cite_rate, 4),
        "avg_cost_usd_per_ticket": round(avg_cost, 4),
    }


def evaluate_dataset(gold_path: Path, out_path: Path, retriever: Retriever, cfg: Config, predictions_out: Path | None = None, **pipeline_kwargs: Any) -> dict[str, Any]:
    items = json.loads(gold_path.read_text(encoding="utf-8"))
    preds = [process_ticket(it["input"], retriever, cfg, **pipeline_kwargs) for it in items]
    result = {"schema_version": "1.0", "candidate_name": cfg.candidate_name, "dataset": gold_path.name, "n_tickets": len(items), "metrics": calculate_metrics(items, preds)}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if predictions_out:
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        predictions_out.write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")
    return result


def render_ticket_view(pred: dict[str, Any], role: str, user: str | None = None, assigned_to: str | None = None) -> dict[str, Any]:
    if role not in ROLES:
        raise ValueError(f"Invalid role {role!r}")
    is_assigned_dev = role == "developer" and bool(user and user.strip()) and bool(assigned_to and assigned_to.strip()) and user.strip() == assigned_to.strip()
    req_tech, vis = bool(pred.get("requires_technical_team")), pred.get("visibility")
    citations = [{k: v for k, v in c.items() if k != "quote"} if (req_tech and not is_assigned_dev and isinstance(c, dict)) else c for c in pred.get("citations", [])]
    view: dict[str, Any] = {
        "ticket_id": pred["ticket_id"], "viewer_role": role, "module": (pred.get("classification") or {}).get("module"),
        "visibility": vis, "clarity": pred.get("clarity"), "solution": pred.get("solution"), "citations": citations, "confidence": pred.get("confidence"),
    }
    if vis == "manual":
        view["status"] = "Routed to a human agent for manual handling."
        return view
    if role == "client":
        view["status"] = "Escalated to the technical team." if req_tech else "Ready for client or support resolution."
        return view
    view["requires_technical_team"] = req_tech
    view["similar_ticket_ids"] = pred.get("similar_ticket_ids", [])
    if not req_tech:
        view["status"] = "Non-technical issue; no developer fix required."
    elif is_assigned_dev:
        view["assigned_developer"] = user
        view["technical_solution"] = pred.get("technical_solution")
    else:
        view["technical_notice"] = "Technical ticket. Only the assigned developer can view technical_solution."
    return view


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m solution")
    sub = p.add_subparsers(dest="cmd", required=True)
    p_idx = sub.add_parser("index"); p_idx.add_argument("--tickets", required=True)
    p_prd = sub.add_parser("predict"); p_prd.add_argument("--input", required=True); p_prd.add_argument("--output", required=True)
    p_evl = sub.add_parser("evaluate"); p_evl.add_argument("--gold", required=True); p_evl.add_argument("--out", required=True); p_evl.add_argument("--predictions-out", default=None)
    p_vw = sub.add_parser("view"); p_vw.add_argument("--predictions", required=True); p_vw.add_argument("--ticket-id", required=True); p_vw.add_argument("--role", required=True, choices=ROLES); p_vw.add_argument("--user", default=None); p_vw.add_argument("--assigned-to", default=None)
    args = p.parse_args(argv)
    cfg = load_config()

    if args.cmd == "index":
        print(json.dumps(build_index(Path(args.tickets), cfg), indent=2))
    elif args.cmd == "predict":
        ret = Retriever(cfg)
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        lines = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines() if l.strip()]
        with out_path.open("w", encoding="utf-8") as fout:
            for raw in lines:
                pred = process_ticket(raw, ret, cfg) if "ticket_id" in raw else fallback_prediction(raw, 0.0, cfg.groq_model, "Missing ticket_id")
                fout.write(json.dumps(pred) + "\n")
        print(f"Wrote {len(lines)} predictions to {out_path}")
    elif args.cmd == "evaluate":
        res = evaluate_dataset(Path(args.gold), Path(args.out), Retriever(cfg), cfg, Path(args.predictions_out) if args.predictions_out else None)
        print(json.dumps(res, indent=2))
    elif args.cmd == "view":
        for line in Path(args.predictions).read_text(encoding="utf-8").splitlines():
            if line.strip() and (obj := json.loads(line)).get("ticket_id") == args.ticket_id:
                print(json.dumps(render_ticket_view(obj, args.role, args.user, args.assigned_to), indent=2))
                return
        raise KeyError(f"Ticket {args.ticket_id!r} not found in {args.predictions}")


if __name__ == "__main__":
    main(sys.argv[1:])
