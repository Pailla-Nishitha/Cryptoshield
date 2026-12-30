"""Verify candidate references against the OpenAlex API.

Queries OpenAlex with bibliographic strings and prints the top matches
(DOI, year, title, host venue, first author). Only records returned by the
API are reported; nothing is invented. Used to assemble the verified
reference list for the manuscript.

Usage:
    python verify_references.py
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request

ENDPOINT = "https://api.openalex.org/works"
MAILTO = "cryptoshield.research@example.org"

QUERIES = [
    "Anti-Money Laundering in Bitcoin Experimenting with Graph Convolutional Networks for Financial Forensics",
    "XGBoost A Scalable Tree Boosting System",
    "Random Forests Breiman",
    "Fast Implementation of DeLong Algorithm Comparing Areas Under Correlated Receiver Operating Characteristic Curves",
    "Comparing the areas under two or more correlated receiver operating characteristic curves nonparametric approach",
    "Predicting good probabilities with supervised learning",
    "On Calibration of Modern Neural Networks",
    "A Unified Approach to Interpreting Model Predictions",
    "Competence of Graph Convolutional Networks for Anti-Money Laundering in Bitcoin Blockchain",
    "Cryptocurrency scams analysis and perspectives",
    "An introduction to ROC analysis",
    "Precision-Recall Plot More Informative than ROC Plot Imbalanced Datasets",
    "SMOTE Synthetic Minority Over-sampling Technique",
    "Logistic Regression in Rare Events Data",
    "A survey on concept drift adaptation",
    "Detection of illicit accounts over the Ethereum blockchain",
    "T-EDGE Temporal Weighted Multidigraph Embedding for Ethereum Transaction Network Analysis",
    "EvolveGCN Evolving Graph Convolutional Networks for Dynamic Graphs",
    "Obtaining Well Calibrated Probabilities Using Bayesian Binning",
    "Learning from Imbalanced Data He Garcia",
    "Scikit-learn Machine Learning in Python",
    "The relationship between Precision-Recall and ROC curves",
    "Detecting Phishing Scams on Ethereum Based on Transaction Records",
    "Bitcoin transaction forecasting with deep network representation learning",
    "Graph neural networks for financial fraud detection review",
    "Cost-sensitive learning class imbalance problem",
    "Anti-money laundering in bitcoin graph neural network temporal",
    "A survey of deep learning for blockchain anomaly detection",
    "Calibration of neural networks for classification reliability",
    "Elliptic bitcoin transaction dataset illicit detection",
]


def fetch(query: str, per_page: int = 3) -> list[dict]:
    params = urllib.parse.urlencode(
        {"search": query, "per-page": per_page, "mailto": MAILTO}
    )
    req = urllib.request.Request(
        f"{ENDPOINT}?{params}", headers={"User-Agent": f"refcheck/1.0 (mailto:{MAILTO})"}
    )
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=40) as resp:
                return json.loads(resp.read().decode("utf-8")).get("results", [])
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(2 + 2 * attempt)
    raise RuntimeError(str(last))


def main() -> None:
    for i, q in enumerate(QUERIES, start=1):
        print(f"\n### Q{i:02d}: {q}")
        try:
            results = fetch(q)
        except Exception as exc:  # noqa: BLE001
            print(f"    ERROR: {exc}")
            continue
        for it in results:
            doi = (it.get("doi") or "").replace("https://doi.org/", "")
            title = (it.get("title") or "?")[:110]
            year = it.get("publication_year", "?")
            src = ((it.get("primary_location") or {}).get("source") or {}).get("display_name") or ""
            auth = (it.get("authorships") or [{}])
            first = ((auth[0].get("author") or {}).get("display_name") or "?") if auth else "?"
            print(f"    {doi} | {year} | {first} | {title}")
            if src:
                print(f"        venue: {src[:110]}")
        time.sleep(1.0)


if __name__ == "__main__":
    main()
