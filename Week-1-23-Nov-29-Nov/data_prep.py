from pathlib import Path
import re

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "organized_fruit_csvs"
OUTPUT_DIR = ROOT / "deliverables"

CHANNELS = list("ABCDEFGHRISJTUVWKL")
WAVELENGTHS = {
    "A": 410, "B": 435, "C": 460, "D": 485, "E": 510, "F": 535,
    "G": 560, "H": 585, "R": 610, "I": 645, "S": 680, "J": 705,
    "T": 730, "U": 760, "V": 810, "W": 860, "K": 900, "L": 940,
}


def harmonise_variety(value):
    value = str(value).strip()
    mapping = {
        "Thailand": "Thai guava",
        "Thailand guava": "Thai guava",
        "Thai": "Thai guava",
        "White": "White guava",
        "White guava": "White guava",
        "Totapuri-3": "Totapuri",
    }
    return mapping.get(value, value)


def parse_fruit_id(filename):
    match = re.search(r"__(?:fruit|fruit_)0*([0-9]+)__subsample_", filename)
    if not match:
        match = re.search(r"fruit_0*([0-9]+)", filename)
    return match.group(1) if match else "unknown"


def _read_references():
    references = []
    for path in sorted((DATA_DIR / "reference").glob("*.csv")):
        frame = pd.read_csv(path)
        received_at = pd.to_datetime(frame["received_at"].iloc[0], utc=True)
        name_match = re.match(
            r"(white|dark)_([0-9]{4}-[0-9]{2}-[0-9]{2})_device_([^_]+)_channel_(.+)\.csv",
            path.name,
        )
        references.append({
            "kind": name_match.group(1) if name_match else path.stem.split("_")[0],
            "date": received_at,
            "filename": path.name,
            "device_id": int(frame["device_id"].iloc[0]),
            "channel_id": int(frame["channel_id"].iloc[0]),
            "mean": frame[CHANNELS].mean(),
        })
    return references


def _latest_preceding_white(sample_time, device_id, channel_id, references):
    eligible = [
        reference for reference in references
        if reference["kind"] == "white"
        and reference["device_id"] == device_id
        and reference["channel_id"] == channel_id
        and reference["date"] <= sample_time
    ]
    return max(eligible, key=lambda reference: reference["date"]) if eligible else None


def build_analysis_table():
    references = _read_references()
    rows = []
    quality = {
        "nonconstant_brix_files": 0,
        "missing_files": 0,
        "missing_channel_values": 0,
        "negative_intensities": 0,
        "no_matching_white": 0,
    }

    for fruit_type in ("Guava", "Mango"):
        for path in sorted((DATA_DIR / fruit_type).glob("*.csv")):
            frame = pd.read_csv(path)
            if frame.empty:
                quality["missing_files"] += 1
                continue

            quality["missing_channel_values"] += int(frame[CHANNELS].isna().sum().sum())
            if (frame[CHANNELS] < 0).any().any():
                quality["negative_intensities"] += 1

            brix_values = frame["brix_value"].dropna().unique()
            if len(brix_values) != 1:
                quality["nonconstant_brix_files"] += 1
                continue

            brix = float(brix_values[0])
            device_id = int(frame["device_id"].dropna().iloc[0])
            channel_id = int(frame["channel_id"].dropna().iloc[0])
            sample_time = pd.to_datetime(frame["received_at"].iloc[0], utc=True)
            original_variety = str(frame["variant"].dropna().iloc[0]).strip()
            variety = harmonise_variety(original_variety)
            fruit_id = parse_fruit_id(path.name)
            reference = _latest_preceding_white(
                sample_time, device_id, channel_id, references
            )

            if reference is None:
                quality["no_matching_white"] += 1
                reference_filename = ""
                reference_date = pd.NaT
                reference_gap_days = np.nan
                white_mean = pd.Series(np.nan, index=CHANNELS)
            else:
                reference_filename = reference["filename"]
                reference_date = reference["date"]
                reference_gap_days = (
                    sample_time - reference["date"]
                ).total_seconds() / 86400
                white_mean = reference["mean"]

            raw_mean = frame[CHANNELS].mean()
            white_features = pd.Series(np.nan, index=CHANNELS, dtype=float)
            for channel in CHANNELS:
                sample_value = raw_mean[channel]
                white_value = white_mean[channel]
                if (
                    np.isfinite(sample_value)
                    and np.isfinite(white_value)
                    and sample_value > 0
                    and white_value > 0
                ):
                    white_features[channel] = -np.log10(sample_value / white_value)

            row = {
                "fruit_type": fruit_type,
                "harmonised_variety": variety,
                "original_variety": original_variety,
                "fruit_id": fruit_id,
                "fruit_group": f"{fruit_type}-{fruit_id}",
                "source_filename": path.name,
                "brix": brix,
                "averaged_readings": len(frame),
                "reference_filename": reference_filename,
                "reference_date": (
                    reference_date.strftime("%Y-%m-%d")
                    if pd.notna(reference_date) else ""
                ),
                "reference_gap_days": reference_gap_days,
                "device_id": device_id,
                "channel_id": channel_id,
                "received_at": sample_time.isoformat(),
            }
            for channel in CHANNELS:
                row[f"raw_{channel}_{WAVELENGTHS[channel]}nm"] = raw_mean[channel]
                row[f"white_{channel}_{WAVELENGTHS[channel]}nm"] = white_features[channel]
            rows.append(row)

    table = pd.DataFrame(rows)
    OUTPUT_DIR.mkdir(exist_ok=True)
    table.to_csv(OUTPUT_DIR / "analysis_table.csv", index=False)
    pd.DataFrame([quality]).to_csv(OUTPUT_DIR / "data_quality.csv", index=False)
    return table, quality
