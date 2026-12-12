"""Flask blueprint for missingness-aware triage. Registered by app.py."""
import os

from flask import Blueprint, jsonify, make_response, render_template, request

from triage_core import TriageEngine

ARTIFACT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "triage_artifact.json")
engine = TriageEngine(ARTIFACT)
# Test-set negative predictive value of sequential low-risk calls was 0.81 (conformal_sequential.csv).
LOW_RISK_CAUTION = "About 1 in 5 low-risk results were wrong in testing. This does not rule out diabetes."
triage_bp = Blueprint("triage", __name__)


@triage_bp.route("/triage", methods=["GET"])
def triage_page():
    return render_template("triage.html", ranges=engine.ranges)


@triage_bp.route("/api/triage", methods=["POST", "OPTIONS"])
def api_triage():
    """Accepts any subset of the 8 inputs; blank or absent fields are treated as missing."""
    if request.method == "OPTIONS":
        return make_response("", 204)
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "error": "Send a JSON object"}), 400
    try:
        result = engine.triage(data, alpha=float(data.get("alpha", 0.10)))
    except (TypeError, ValueError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    result["caution"] = LOW_RISK_CAUTION if result["decision"] == "low_risk" else None
    return jsonify({"success": True, **result, "note": engine.meta["note"]})
