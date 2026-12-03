"""
STEP 1: Load the 15-minute room energy and the raw HVAC data, fix the time zone, keep only the study's weekdays.

  a) Energy: runs once per energy method in config.METHODS (ILM and NILM). Nighttime readings are kept; room_table.py
     labels each row with a 'cycle' flag (1 = inside config.DAY_START/DAY_END, 0 = outside) instead of dropping it.
  b) HVAC features: every column of the building's raw HVAC file that could describe a room, its VAV(s), its AHU or
     the building at a timestamp, EXCEPT the columns the ILM/NILM energy is calculated from (and copies of them), so
     the features stay independent of the energy they are used to explain. See config.py for the rules.

Put this file in:  <repo>/analysis/load_energy.py

In:   data/<building>_room_15min_consumption.csv   (one column per room per method, e.g. "Room 1100 ILM (kBTU)")
      data/<building>_vav_room_mapping.csv
      data/<building>2025_combined.csv             (the raw HVAC data main.py reads)
Out:  output/analysis/energy_weekday_ILM.pkl, output/analysis/energy_weekday_NILM.pkl
      (rows = 15-min timestamps, all hours, columns = "DBH|2045", "SBSG|1203", ...)
      output/analysis/hvac_features_<building>.pkl  (the HVAC feature tables room_table.py reads)
      output/analysis/hvac_columns_<building>.csv   (every HVAC column: used as which feature, or why it was left out)

Run (from the repo main folder):  python3 analysis/load_energy.py
"""
import re
import sys
from collections import defaultdict

import numpy as np
import pandas as pd

import config
from config import RAW, PROCESSED, FILES, METHODS, LOCAL_TZ, START, END, HOLIDAYS, DBH_RENAME

sys.path.insert(0, str(config.ROOT))        # so the repo's models/ package (the energy calculation) can be imported
from models import hvac                     # noqa: E402


def in_study_window(index: pd.DatetimeIndex) -> np.ndarray:
    """True for timestamps (Pacific) inside START..END, on a weekday (Mon=0 ... Fri=4), not on a holiday."""
    local_date = index.tz_localize(None).normalize()
    return np.asarray((local_date >= START) & (local_date <= END) & (index.day_of_week < 5)
                      & ~local_date.isin(pd.to_datetime(HOLIDAYS)))


# =====================================================================================================
# a) Energy
# =====================================================================================================
raw = {}
for building, (energy_file, _, _) in FILES.items():
    df = pd.read_csv(RAW / energy_file)
    print(f"\n=== {building}: raw file {df.shape[0]} rows x {df.shape[1]} columns")

    # The file is in UTC with no zone written, so we tell pandas it is UTC, then convert to Pacific.
    df.index = pd.to_datetime(df["timestamp"]).dt.tz_localize("UTC").dt.tz_convert(LOCAL_TZ)
    df = df.drop(columns="timestamp")
    print(f"  first/last reading (Pacific): {df.index.min()}  ->  {df.index.max()}")

    df = df[in_study_window(df.index)]
    n_days = df.index.normalize().nunique()
    print(f"  after window: {n_days} weekdays, {len(df)} readings ({len(df) // max(n_days, 1)} per day, all hours)")
    raw[building] = df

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
    out = PROCESSED / f"energy_weekday_{method}.pkl"
    energy.to_pickle(out)
    print(f"  saved {out}")


# =====================================================================================================
# b) HVAC features
# =====================================================================================================
NUMBER = re.compile(r"^\s*([-+]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)")   # leading number of '38.8%', '472cfm'


def feature_name(text: str) -> str:
    """'supply air damper position cmd' -> 'supply_air_damper_position_cmd'"""
    return re.sub(r"[^0-9a-z]+", "_", text.lower()).strip("_")


def to_numbers(chunk: pd.DataFrame) -> pd.DataFrame:
    """Numbers of every cell, with units stripped ('472cfm' -> 472); NaN where a cell has no number."""
    out = chunk.apply(pd.to_numeric, errors="coerce")
    for col in out.columns[(out.isna() & chunk.notna()).any()]:
        out[col] = pd.to_numeric(chunk[col].str.extract(NUMBER)[0].str.replace(",", ""), errors="coerce")
    return out.astype("float32")


def parse_times(values: pd.Series) -> pd.DatetimeIndex:
    """'2025-01-22 00:00:00+00:00' or '2024-12-29T00:00:00-08:00 Los_Angeles' -> Pacific. No zone written = UTC."""
    text = values.str.strip().str.replace(r" [A-Za-z_/]+$", "", regex=True)
    return pd.DatetimeIndex(pd.to_datetime(text, utc=True, format="mixed")).tz_convert(LOCAL_TZ)


def columnwise_corr(a: pd.DataFrame, b: pd.DataFrame) -> pd.Series:
    """Correlation of each column of a with the same-named column of b (NaN where either does not vary)."""
    common = a.columns.intersection(b.columns)
    x, y = a[common].astype("float64"), b[common].astype("float64")
    ok = x.notna() & y.notna()
    x, y = x.where(ok), y.where(ok)
    x, y = x - x.mean(), y - y.mean()
    den = np.sqrt((x ** 2).sum() * (y ** 2).sum())
    return ((x * y).sum() / den.replace(0, np.nan))


def read_mapping(map_file: str, building: str):
    """Mapped VAV names, {vav: ahu}, and the room numbers, from the VAV-room mapping file."""
    m = pd.read_csv(RAW / map_file, dtype=str)
    room_col = "room_num" if "room_num" in m.columns else "room_number"
    rooms = m[room_col].dropna().str.strip()
    if building == "DBH":
        rooms = rooms.replace(DBH_RENAME)
    m = m.dropna(subset=["vavName"])
    vav_ahu = {v.strip(): str(a).split()[-1] for v, a in zip(m["vavName"], m["ahuRef"])}
    return vav_ahu, set(rooms)


def classify_columns(headers, prefix, vav_ahu, room_nums):
    """
    Decides what every HVAC column is: ('input', ...) = read by the energy calculation (kept only for the leak check),
    ('vav'|'ahu'|'room', owner, measurement) or ('bldg', None, point) = a candidate feature, or ('drop', reason).
    """
    norm = hvac._normalize
    p = norm(prefix)
    vavs = {v.lower(): v for v in vav_ahu}
    ahus = {a.lower(): a for a in set(vav_ahu.values())}
    rooms = {r.lower(): r for r in room_nums}
    header_set = {norm(h) for h in headers}

    # Every column name the ILM/NILM calculation could read (all candidate names, not only the one it picked)
    inputs = {}
    for field in config.ENERGY_INPUT_FIELDS:
        for template in hvac.COLUMN_CANDIDATES[field]:
            if "{v}" in template:
                for v in vav_ahu:
                    inputs[norm(template.format(p=prefix, v=v))] = ("vav", v, field)
            elif "{a}" in template:
                for a in ahus.values():
                    inputs[norm(template.format(p=prefix, a=a))] = ("ahu", a, field)
            else:
                inputs[norm(template.format(p=prefix))] = ("bldg", None, field)
    fan_override = {k.lower(): v for k, v in hvac.FAN_MAP.items()}.get(prefix.lower(), {})
    for fans in fan_override.values():
        for f in fans:
            inputs[norm(hvac.FAN_POWER_COLUMN.format(p=prefix, f=f))] = ("bldg", None, "fan_kw")

    # VAVs that are in the data but not in the mapping: no room to attach them to
    data_vavs = {norm(h)[len(p) + 1:].split(" ")[0] for h in headers
                 if norm(h).startswith(p + " ") and norm(h).endswith(" zone temp")}

    same = [re.compile(pat) for pat in config.SAME_QUANTITY_PATTERNS]
    out = {}
    for h in headers:
        n = norm(h)
        if n == "timestamp" or not n:
            continue
        rest = n[len(p) + 1:] if n.startswith(p + " ") else n
        entity, _, meas = rest.partition(" ")
        if n in inputs:
            out[h] = ("input",) + inputs[n]
        elif any(pat.search(rest) for pat in same) or (
                hvac.FAN_NAME_PATTERN.search(entity) and re.search(r"elec power|elec energy|motor current|vfd current", meas)):
            out[h] = ("drop", "same quantity as an energy input")
        elif entity in vavs:
            out[h] = ("vav", vavs[entity], meas)
        elif entity in data_vavs:
            out[h] = ("drop", "VAV not in the mapping (no room to attach it to)")
        elif entity in ahus:
            out[h] = ("ahu", ahus[entity], meas)
        elif entity in rooms:
            out[h] = ("room", rooms[entity], meas)
        else:
            out[h] = ("bldg", None, rest)
    unused = [n for n in inputs if n not in header_set]
    return out, len(inputs) - len(unused)


def load_hvac_features(building: str, map_file: str, hvac_file: str) -> None:
    path = RAW / hvac_file
    if not path.is_file():
        print(f"\n=== {building}: no HVAC file {path}; its rows will have no HVAC features")
        return
    print(f"\n=== {building}: HVAC features from {path.name}")
    vav_ahu, room_nums = read_mapping(map_file, building)
    headers = list(pd.read_csv(path, nrows=0).columns)
    ts_col = next(h for h in headers if hvac._normalize(h) == "timestamp")
    prefix = hvac.detect_prefix(headers, list(vav_ahu))
    kinds, n_inputs = classify_columns(headers, prefix, vav_ahu, room_nums)
    print(f"  prefix {prefix!r}: {len(headers) - 1} columns, {n_inputs} are energy inputs (left out of the features)")

    # Read only the columns needed, in chunks, keeping only the study window
    wanted = [h for h, k in kinds.items() if k[0] != "drop"]
    nums, texts, text_cols = [], [], None
    for chunk in pd.read_csv(path, usecols=[ts_col] + wanted, dtype=str, chunksize=2000):
        chunk = chunk.dropna(subset=[ts_col])
        chunk.index = parse_times(chunk[ts_col])
        chunk = chunk.drop(columns=ts_col)[in_study_window(chunk.index)]
        if chunk.empty:
            continue
        chunk = chunk.apply(lambda s: s.str.strip()).replace("", np.nan)
        num = to_numbers(chunk)
        if text_cols is None:       # a column is text when under 90% of its filled cells hold a number
            filled = chunk.notna().sum()
            text_cols = [c for c in chunk.columns if filled[c] and num[c].notna().sum() < 0.9 * filled[c]]
        nums.append(num.drop(columns=text_cols))
        texts.append(chunk[text_cols])
    if not nums:
        print("  no HVAC readings inside the study window")
        return
    num = pd.concat(nums)
    text = pd.concat(texts)
    num, text = num[~num.index.duplicated()], text[~text.index.duplicated()]
    print(f"  {len(num)} timestamps in the study window, {num.shape[1]} numeric and {text.shape[1]} text columns read")

    report = [{"column": h, "group": k[0], "owner": "", "feature": "", "status": "left out", "reason": k[1]}
              for h, k in kinds.items() if k[0] == "drop"]

    def note(h, group, owner, feature, status, reason=""):
        report.append({"column": h, "group": group, "owner": owner or "", "feature": feature,
                       "status": status, "reason": reason})

    # Energy inputs, kept aside for the leak check
    inputs = {"vav": defaultdict(dict), "ahu": defaultdict(dict), "bldg": {}}
    for h, k in kinds.items():
        if k[0] == "input":
            note(h, k[1], k[2], "", "left out", f"energy input ({k[3]})")
            if h in num:
                if k[1] == "bldg":
                    inputs["bldg"][h] = num[h]
                else:
                    inputs[k[1]][k[3]][k[2]] = num[h]
    inputs_df = {g: {f: pd.DataFrame(d) for f, d in inputs[g].items()} for g in ("vav", "ahu")}
    bldg_inputs = pd.DataFrame(inputs["bldg"])

    def informative(series_list) -> str:
        """'' if usable, otherwise why not (blank, or a single value over the whole window)."""
        values = pd.concat(series_list)
        if values.notna().sum() == 0:
            return "blank in the study window"
        if values.nunique(dropna=True) <= 1:
            return "constant in the study window"
        return ""

    # Group the candidate columns: per-owner measurements for vav/ahu/room, single points for bldg
    owned = {"vav": defaultdict(dict), "ahu": defaultdict(dict), "room": defaultdict(dict)}
    bldg_cols = []
    for h, k in kinds.items():
        if k[0] in owned:
            owned[k[0]][k[2]][k[1]] = h
        elif k[0] == "bldg":
            bldg_cols.append(h)

    tables = {"vav": {}, "ahu": {}, "room": {}, "bldg": None}
    n_vavs = len(vav_ahu)
    for group in ("vav", "ahu", "room"):
        used_names = set()
        for meas, per_owner in sorted(owned[group].items()):
            # Numeric when most owners' columns are numbers (text cells of the rest become blank), else text
            numeric = sum(c in num for c in per_owner.values()) >= len(per_owner) / 2
            if numeric:
                frame = pd.DataFrame({o: num[c] if c in num else pd.Series(float("nan"), index=num.index, dtype="float32")
                                      for o, c in per_owner.items()})
            else:
                frame = pd.DataFrame({o: text[c] if c in text else num[c].astype(str).where(num[c].notna())
                                      for o, c in per_owner.items()})
            name = feature_name(meas) or "value"
            while name in used_names:
                name += "_2"
            reason = informative([frame[o] for o in frame.columns])
            if not reason and group == "vav" and len(per_owner) < config.MIN_VAV_COVERAGE * n_vavs:
                reason = f"only {len(per_owner)} of {n_vavs} VAVs have it"
            if not reason and not numeric and frame.stack().nunique() > config.MAX_TEXT_LEVELS:
                reason = f"text with over {config.MAX_TEXT_LEVELS} different values"
            if not reason and numeric and group in inputs_df:
                for field, inp in inputs_df[group].items():
                    r = columnwise_corr(frame, inp).abs()
                    if r.notna().any() and (r > config.LEAK_CORR).sum() >= config.LEAK_SHARE * r.notna().sum():
                        reason = f"moves with the energy input {field} (|r| > {config.LEAK_CORR})"
                        break
            for owner, c in per_owner.items():
                note(c, group, owner, "" if reason else f"{group}_{name}", "left out" if reason else "feature", reason)
            if not reason:
                used_names.add(name)
                tables[group][name] = frame

    # Building-wide points: usable, not a copy of another point, not moving with a building energy input
    bldg = {}
    seen = {}
    for h in bldg_cols:
        source = num if h in num else text
        s = source[h]
        reason = informative([s])
        if not reason and source is text and s.nunique() > config.MAX_TEXT_LEVELS:
            reason = f"text with over {config.MAX_TEXT_LEVELS} different values"
        if not reason and source is num and not bldg_inputs.empty:
            r = bldg_inputs.corrwith(s.astype("float64")).abs()
            if (r > config.LEAK_CORR).any():
                reason = f"moves with the energy input {r.idxmax()!r} (|r| > {config.LEAK_CORR})"
        if not reason:
            key = tuple(s.fillna(-9.99e9 if source is num else "").tolist())
            if key in seen:
                reason = f"same values as {seen[key]!r}"
            else:
                seen[key] = h
        name = "bldg_" + feature_name(kinds[h][2])
        while not reason and name in bldg:
            name += "_2"
        note(h, "bldg", "", "" if reason else name, "left out" if reason else "feature", reason)
        if not reason:
            bldg[name] = s
    tables["bldg"] = pd.DataFrame(bldg, index=num.index)

    n_feat = {g: len(tables[g]) for g in ("room", "vav", "ahu")}
    n_feat["bldg"] = tables["bldg"].shape[1]
    print(f"  features kept: {n_feat}")
    pd.to_pickle({"tables": tables, "vav_ahu": vav_ahu}, PROCESSED / f"hvac_features_{building}.pkl")
    rep = pd.DataFrame(report).sort_values(["status", "group", "column"])
    rep.to_csv(PROCESSED / f"hvac_columns_{building}.csv", index=False)
    reasons = rep.loc[rep.status == "left out", "reason"].str.replace(r" \(.*", "", regex=True)
    print(f"  left out: {reasons.value_counts().to_dict()}")
    print(f"  saved hvac_features_{building}.pkl and hvac_columns_{building}.csv")


for building, (_, map_file, hvac_file) in FILES.items():
    load_hvac_features(building, map_file, hvac_file)

# Check yourself:
#   - Compare the "largest 15-min value" lines for ILM and NILM. Which one looks suspicious, and in which building?
#   - Why does the script add a space before the method name when picking columns? (Try it without the space in your head.)
#   - Open hvac_columns_<building>.csv: is every column you know the energy is calculated from marked 'left out'?