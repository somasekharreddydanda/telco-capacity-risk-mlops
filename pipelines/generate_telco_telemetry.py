"""Generate realistic multi-link hourly carrier telemetry with diurnal seasonality and precursor hardware degradation."""

from pathlib import Path
import numpy as np
import pandas as pd
from configs.settings import get_settings


def generate_dataset(data_dir: Path, n_days: int = 45, n_links: int = 12, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    n_hours = n_days * 24
    start_ts = 1_730_000_000
    regions = ["us-east", "us-west", "eu-central", "ap-south"]
    rows: list[dict] = []

    for link_idx in range(n_links):
        link_id = f"LNK-{link_idx + 1:03d}"
        region = regions[link_idx % len(regions)]
        base_util = rng.uniform(32.0, 56.0)
        amp = rng.uniform(12.0, 22.0)
        phase = rng.uniform(0.0, 2.0 * np.pi)
        base_temp = rng.uniform(34.0, 44.0)
        base_opt = rng.uniform(-11.0, -7.5)

        # Schedule 2-3 realistic precursor degradation -> failure episodes per link
        failure_hours = set(int(h) for h in rng.choice(np.arange(72, n_hours - 30), size=3, replace=False))

        for h in range(n_hours):
            ts = start_ts + h * 3600
            diurnal = amp * np.sin(2.0 * np.pi * (h % 24) / 24.0 + phase)
            weekly = 4.5 * np.sin(2.0 * np.pi * (h % 168) / 168.0)
            growth = 0.008 * h
            util = float(np.clip(base_util + diurnal + weekly + growth + rng.normal(0, 2.2), 5.0, 99.0))

            # Precursor signature 1..20 hours before an upcoming failure event
            min_dist = min((fh - h for fh in failure_hours if fh >= h), default=999)
            precursor = float(np.exp(-min_dist / 8.0)) if 0 <= min_dist <= 20 else 0.0

            err_cnt = int(rng.poisson(1.2 + 16.0 * precursor))
            crc = int(rng.poisson(0.4 + 12.0 * precursor))
            opt_dbm = round(base_opt - 4.8 * precursor + float(rng.normal(0, 0.25)), 3)
            temp_c = round(base_temp + 0.12 * util + 11.5 * precursor + float(rng.normal(0, 0.6)), 2)
            fail_ev = 1 if h in failure_hours else 0

            rows.append(
                {
                    "link_id": link_id,
                    "region": region,
                    "ts_hour": ts,
                    "utilization_pct": round(util, 3),
                    "error_count": err_cnt,
                    "crc_errors": crc,
                    "optical_rx_dbm": opt_dbm,
                    "temperature_c": temp_c,
                    "failure_event": fail_ev,
                }
            )

    out_dir = data_dir / "raw"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "link_telemetry_hourly.parquet"
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "link_telemetry_hourly.csv", index=False)
    return out_dir / "link_telemetry_hourly.csv"


if __name__ == "__main__":
    s = get_settings()
    p = generate_dataset(s.data_dir)
    print(f"Generated hourly telemetry dataset at {p}")
