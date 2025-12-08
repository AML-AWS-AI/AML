import pandas as pd
from verification.data.synthetic_generator import SynthConfig, generate_all
from verification.pipeline.scoring import train_and_score
from verification.pipeline.alerts import generate_alerts
from verification.pipeline.rule_baseline import run_rule_engine
from verification.pipeline.evaluate import compare_ai_vs_rules

def test_end_to_end_synth():
    cfg = SynthConfig(n_customers=200, n_transactions=2000, seed=1, suspicious_rate=0.03)
    customers, tx = generate_all(cfg)

    # Map ids to numeric codes for pipeline consistency
    customers = customers.copy()
    customers["customer_code"] = customers["customer_id"].astype("category").cat.codes.astype("int64")
    map_dict = dict(zip(customers["customer_id"], customers["customer_code"]))
    tx = tx.copy()
    tx["sender_id"] = tx["sender_id"].map(map_dict)
    tx["receiver_id"] = tx["receiver_id"].map(map_dict)
    customers["customer_id"] = customers["customer_code"]
    customers = customers.drop(columns=["customer_code"])

    scores = train_and_score(tx, customers)
    assert "risk_score" in scores.columns
    alerts = generate_alerts(scores, threshold=0.75)
    assert len(alerts) >= 0

    rule_df = run_rule_engine(tx)
    labels = tx.set_index("tx_id")["label_suspicious"].astype(int)
    report = compare_ai_vs_rules(alerts, rule_df, labels)

    assert "ai" in report and "rules" in report

