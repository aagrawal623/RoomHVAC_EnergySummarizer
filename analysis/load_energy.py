"""
STEP 1: Load the 15-minute room energy, fix the time zone, and keep only the study's weekdays.
Runs once per energy method in config.METHODS (ILM and NILM).

Unlike the first version of this script, nighttime readings are kept rather than dropped: room_table.py
(step 2) labels each 15-min row with a 'cycle' flag (1 = inside config.DAY_START/DAY_END, 0 = outside it)
instead, so a model can learn from occupied vs. unoccupied hours rather than only ever seeing occupied ones.

Put this file in:  <repo>/analysis/load_energy.py

In:   data/<building>_room_15min_consumption.csv   (one column per room per method, e.g. "Room 1100 ILM (kBTU)")
Out:  output/analysis/energy_weekday_ILM.pkl, output/analysis/energy_weekday_NILM.pkl
      (rows = 15-min timestamps, all hours, columns = "DBH|2045", "SBSG|1203", ...)

Run (from the repo main folder):  python3 analysis/load_energy.py
"""
import pandas as pd
from config import RAW, PROCESSED, FILES, METHODS, LOCAL_TZ, START, END, HOLIDAYS, DBH_RENAME

# 1. Read each building's file once, fix time, keep the right days ----------------------------
raw = {}
for building, (energy_file, _) in FILES.items():
    df = pd.read_csv(RAW / energy_file)
    print(f"\n=== {building}: raw file {df.shape[0]} rows x {df.shape[1]} columns")

    # The file is in UTC with no zone written, so we tell pandas it is UTC, then convert to Pacific.
    df.index = pd.to_datetime(df["timestamp"]).dt.tz_localize("UTC").dt.tz_convert(LOCAL_TZ)
    df = df.drop(columns="timestamp")
    print(f"  first/last reading (Pacific): {df.index.min()}  ->  {df.index.max()}")

    # Date window, weekdays only (Mon=0 ... Fri=4), no holidays. Every hour of each kept day stays in
    # (day vs. night is a 'cycle' column added in room_table.py, not a filter here).
    local_date = df.index.tz_localize(None).normalize()
    keep = (local_date >= START) & (local_date <= END) & (df.index.dayofweek < 5) \
        & ~local_date.isin(pd.to_datetime(HOLIDAYS))
    df = df[keep]
    n_days = df.index.normalize().nunique()
    print(f"  after window: {n_days} weekdays, {len(df)} readings ({len(df) // n_days} per day, all hours)")
    raw[building] = df

# 2. Split out each method, rename columns, join buildings, save ----------------------------
for method in METHODS:
    print(f"\n--- {method} ---")
    parts = []
    for building, df in raw.items():
        # "Room 1100 ILM (kBTU)" -> "1100". The leading space stops " ILM" from also matching "NILM".
        cols = [c for c in df.columns if c.endswith(f" {method} (kBTU)")]
        part = df[cols].copy()
        part.columns = [c.replace("Room ", "").replace(f" {method} (kBTU)", "") for c in cols]
        if building == "DBH":
            part = part.rename(columns=DBH_RENAME)
        part.columns = [f"{building}|{c}" for c in part.columns]
        print(f"  {building}: {part.shape[1]} rooms, largest 15-min value {part.values.max():.1f} kBTU")
        parts.append(part)

    energy = pd.concat(parts, axis=1)
    print(f"  combined table: {energy.shape[0]} timestamps x {energy.shape[1]} rooms, "
          f"missing values: {int(energy.isna().sum().sum())}")
    print(energy.iloc[:3, :4].round(3))
    out = PROCESSED / f"energy_weekday_{method}.pkl"
    energy.to_pickle(out)
    print(f"  saved {out}")

# Check yourself:
#   - Compare the "largest 15-min value" lines for ILM and NILM. Which one looks suspicious, and in which building?
#   - Why does the script add a space before the method name when picking columns? (Try it without the space in your head.)
#   - This file no longer drops nighttime rows; confirm in room_table.py that 'cycle' catches the difference instead.