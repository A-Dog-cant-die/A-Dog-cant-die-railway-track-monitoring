"""Count colocated top-decile vibration peaks in near-time direction pairs."""

import csv
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def rows(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    profile = {}
    for row in rows("VERTICAL_50M_PROFILES.csv"):
        distance = float(row["bin_start_m"])
        if 800 <= distance < 2950:
            profile.setdefault(row["variant_id"], {})[distance] = float(
                row["log10_median_vertical_rms"]
            )

    output = []
    for pair in rows("NEAR_TIME_PAIRS.csv"):
        incoming = profile.get(pair["inbound_variant_id"], {})
        outgoing = profile.get(pair["outbound_variant_id"], {})
        common = incoming.keys() & outgoing.keys()
        if not common:
            continue
        selected_count = max(1, math.floor(len(common) * 0.1))
        top_in = set(sorted(common, key=lambda b: incoming[b], reverse=True)[:selected_count])
        top_out = set(sorted(common, key=lambda b: outgoing[b], reverse=True)[:selected_count])
        for distance in sorted(top_in & top_out):
            output.append({
                "calendar_date": pair["calendar_date"],
                "phase": pair["phase"],
                "inbound_variant_id": pair["inbound_variant_id"],
                "outbound_variant_id": pair["outbound_variant_id"],
                "bin_start_m": int(distance),
                "common_bin_count": len(common),
                "top_decile_bin_count": selected_count,
            })

    destination = ROOT / "PAIR_TOP_DECILE_OVERLAP.csv"
    fields = [
        "calendar_date", "phase", "inbound_variant_id", "outbound_variant_id",
        "bin_start_m", "common_bin_count", "top_decile_bin_count",
    ]
    with destination.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(output)
    counts = Counter(row["bin_start_m"] for row in output)
    print(f"pairs={len(rows('NEAR_TIME_PAIRS.csv'))} overlaps={len(output)}")
    print("most_common=" + str(counts.most_common(10)))


if __name__ == "__main__":
    main()
