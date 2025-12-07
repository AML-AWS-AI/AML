# AML AI Verification Toolkit

This folder is designed to be dropped into the `AML-AWS-AI/AML` repository
to provide **working Python code** that verifies an AI-driven AML approach
with:
- Hybrid anomaly scoring (unsupervised + graph + calibrated classifier)
- A simple rule baseline comparison
- Concept drift monitoring
- A lightweight differential-privacy *sanity* check

## Quick start

```bash
pip install -r requirements.txt
python -m verification.cli generate-synth --out ./tmp
python -m verification.cli shadow-run --data ./tmp/transactions.csv --customers ./tmp/customers.csv
python -m verification.cli compare-rules --data ./tmp/transactions.csv --customers ./tmp/customers.csv
python -m verification.cli monitor-drift --baseline ./tmp/baseline_stats.json --data ./tmp/transactions.csv
python -m verification.cli dp-sanity --data ./tmp/transactions.csv --customers ./tmp/customers.csv
pytest -q
```

## What this is / is not

This is an **engineering validation harness** for your manuscript's algorithmic claims.
It is not production AML software and does not replace institutional model risk
management, independent validation, or regulatory review.

For production-grade differential privacy training, integrate Opacus (PyTorch)
or TensorFlow Privacy and document epsilon/delta budgets.

