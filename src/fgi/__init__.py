"""Financial Graph Intelligence Platform (MVP foundation).

Engines implemented in this foundation:
  1. Corporate Relationship Intelligence (graph engine, NetworkX)
  2. Financial Anomaly Detection (Isolation Forest + transparent rule detectors)
  4. Risk Intelligence & Explainability (case scoring with reason codes)

Engine 3 (Document Intelligence) is deferred - see TECHNICAL_BLUEPRINT.md.

All data is synthetic. The platform output is an analytical alert for a
human analyst, never an accusation.
"""

__version__ = "0.1.0"
