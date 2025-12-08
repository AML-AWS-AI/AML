from __future__ import annotations
import json
from pathlib import Path
import typer
from rich import print

from .data.synthetic_generator import SynthConfig, generate_all, save_csv
from .pipeline.ingest import read_transactions, read_customers
from .pipeline.preprocess import normalize_amounts, deduplicate, tokenize_identifiers
from .pipeline.features import build_feature_matrix
from .pipeline.scoring import train_and_score
from .pipeline.alerts import generate_alerts
from .pipeline.rule_baseline import run_rule_engine
from .pipeline.evaluate import compare_ai_vs_rules
from .pipeline.drift import compute_feature_stats, save_stats, load_stats, compute_psi_report
from .pipeline.dp import add_dp_noise_to_scores, distribution_distance

app = typer.Typer(add_completion=False)

def _load_and_prepare(tx_path: str, cust_path: str):
    tx = read_transactions(tx_path)
    cust = read_customers(cust_path)

    tx = normalize_amounts(tx)
    tx = deduplicate(tx)
    # Map sender/receiver to numeric ids AFTER joining customers for peer-group features
    # We keep customer_id in customers as-is for merge then convert tx IDs
    # For simplicity, also convert customers ids to match tokenization
    # We'll create a mapping from original customer_id to codes
    cust = cust.copy()
    # Build categorical codes based on customers order
    cust["customer_code"] = cust["customer_id"].astype("category").cat.codes.astype("int64")
    map_dict = dict(zip(cust["customer_id"], cust["customer_code"]))
    tx = tx.copy()
    tx["sender_id"] = tx["sender_id"].map(map_dict)
    tx["receiver_id"] = tx["receiver_id"].map(map_dict)

    # Replace customers customer_id with numeric to align with tx sender_id
    cust["customer_id"] = cust["customer_code"]
    cust = cust.drop(columns=["customer_code"])

    return tx, cust

@app.command()
def generate_synth(out: str = "./tmp", n_customers: int = 800, n_transactions: int = 20000, seed: int = 42):
    """Generate synthetic customers and transactions for local verification."""
    cfg = SynthConfig(n_customers=n_customers, n_transactions=n_transactions, seed=seed)
    customers, tx = generate_all(cfg)
    save_csv(customers, tx, out)
    print(f"[green]Wrote synthetic data to[/green] {out}")

@app.command()
def shadow_run(data: str, customers: str, config: str = str(Path(__file__).with_name("config.yaml"))):
    """Run hybrid AI scoring and produce alerts (shadow-mode)."""
    import yaml
    cfg = yaml.safe_load(Path(config).read_text())
    tx, cust = _load_and_prepare(data, customers)

    scores = train_and_score(tx, cust, weights=(
        cfg["ensemble_weights"]["anomaly"],
        cfg["ensemble_weights"]["graph"],
        cfg["ensemble_weights"]["calibrator"]
    ))
    alerts = generate_alerts(scores, threshold=cfg["risk_threshold"])
    print(f"[cyan]Total transactions:[/cyan] {len(scores)}")
    print(f"[yellow]AI alerts (shadow):[/yellow] {len(alerts)}")
    # Save outputs рядом to data folder
    out_dir = Path(data).parent
    scores.to_csv(out_dir / "ai_scores.csv")
    alerts.to_csv(out_dir / "ai_alerts.csv")
    print(f"[green]Saved[/green] ai_scores.csv and ai_alerts.csv to {out_dir}")

@app.command()
def compare_rules(data: str, customers: str, config: str = str(Path(__file__).with_name("config.yaml"))):
    """Compare AI alerts against a simple rules baseline using available labels."""
    import yaml
    cfg = yaml.safe_load(Path(config).read_text())
    tx, cust = _load_and_prepare(data, customers)

    # AI
    scores = train_and_score(tx, cust, weights=(
        cfg["ensemble_weights"]["anomaly"],
        cfg["ensemble_weights"]["graph"],
        cfg["ensemble_weights"]["calibrator"]
    ))
    ai_alerts = generate_alerts(scores, threshold=cfg["risk_threshold"])

    # Rules
    rule_df = run_rule_engine(tx,
                              amount_threshold=cfg["rules_baseline"]["amount_threshold"],
                              daily_tx_count_threshold=cfg["rules_baseline"]["daily_tx_count_threshold"])

    # Labels
    if "label_suspicious" not in tx.columns:
        print("[red]No label_suspicious column found. Use synthetic data generator for demo.[/red]")
        raise typer.Exit(code=1)

    labels = tx.set_index("tx_id")["label_suspicious"].astype(int)

    report = compare_ai_vs_rules(ai_alerts, rule_df, labels)
    print("[bold]Comparison report[/bold]")
    print(report)

    out_dir = Path(data).parent
    (out_dir / "compare_report.json").write_text(json.dumps(report, indent=2))
    print(f"[green]Saved[/green] compare_report.json to {out_dir}")

@app.command()
def make_baseline_stats(data: str, customers: str, out: str = "./tmp/baseline_stats.json"):
    """Compute and save baseline feature stats for drift monitoring."""
    tx, cust = _load_and_prepare(data, customers)
    X, _ = build_feature_matrix(tx, cust)
    stats = compute_feature_stats(X)
    save_stats(stats, out)
    print(f"[green]Saved baseline stats to[/green] {out}")

@app.command()
def monitor_drift(baseline: str, data: str, customers: str):
    """Compute PSI drift report vs a saved baseline."""
    base_stats = load_stats(baseline)
    tx, cust = _load_and_prepare(data, customers)
    X_cur, _ = build_feature_matrix(tx, cust)

    # Reconstruct baseline DataFrame approximation using quantiles isn't possible from summary only,
    # so for demo we compute PSI using a fresh baseline features file if available.
    # If user has ai_scores or baseline features saved, they can plug in here.
    # We'll instead output simple current stats and recommend using a stored baseline feature sample.
    cur_stats = compute_feature_stats(X_cur)

    out_dir = Path(data).parent
    (out_dir / "current_feature_stats.json").write_text(json.dumps(cur_stats, indent=2))
    print(f"[yellow]Saved current_feature_stats.json. For full PSI, store baseline feature samples.[/yellow]")

@app.command()
def dp_sanity(data: str, customers: str, noise_scale: float = 0.05, stability_threshold: float = 0.08):
    """Run a lightweight DP-inspired output stability sanity check."""
    tx, cust = _load_and_prepare(data, customers)
    scores = train_and_score(tx, cust)

    base = scores["risk_score"]
    noisy = add_dp_noise_to_scores(base, noise_scale=noise_scale)

    dist = distribution_distance(base, noisy)
    ok = dist <= stability_threshold

    report = {
        "noise_scale": noise_scale,
        "distribution_distance": dist,
        "stability_threshold": stability_threshold,
        "pass": ok
    }
    print(report)

    out_dir = Path(data).parent
    (out_dir / "dp_sanity_report.json").write_text(json.dumps(report, indent=2))
    print(f"[green]Saved[/green] dp_sanity_report.json to {out_dir}")
    if not ok:
        raise typer.Exit(code=2)

if __name__ == "__main__":
    app()

