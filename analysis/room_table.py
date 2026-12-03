"""
STEP 2: Build one long table per energy method with one row per room per 15-minute timestamp.

Columns:  building_name, room_name, Timestamp | cycle, <features> | energy
  - the first three say which room and time the row is about
  - cycle and the <features> are what a model may use: the room's own labels (config.ROOM_FEATURES), the time of
    day/week, and the HVAC readings that step 1 kept (room_*, vav_*, ahu_*, bldg_*; see config.py)
  - energy is the ILM or NILM kBTU of the room in that 15 minutes, the value to be explained

room_bucket and vav_name are not features: they were decided before the analysis, and this table is meant to find
out whether such groupings are needed. Note that the energy files still split a VAV's energy between its rooms by
room_bucket weight, so for rooms that share a VAV the energy carries that weighting whatever the features are.

In SBSG one VAV often serves 2-6 rooms, so rows of rooms on the same VAV come from one measurement split up; they are
not independent. Keep that in mind when you split rows into training and test sets (e.g. split by VAV or by date).

Put this file in:  <repo>/analysis/room_table.py

In:   output/analysis/energy_weekday_<METHOD>.pkl and output/analysis/hvac_features_<building>.pkl (from step 1)
      data/<building>_vav_room_mapping.csv
Out:  output/analysis/features_<METHOD>.csv

Run (from the repo main folder):  python3 analysis/room_table.py
"""
import re
import pandas as pd
from config import (RAW, PROCESSED, FILES, METHODS, TYPE_MAP, DBH_RENAME, DAY_START, DAY_END,
                    ROOM_FEATURES, TIME_FEATURES, HVAC_FEATURE_GROUPS)

# ---------------------------------------------------------------------------
# 1. One row per room with its labels (the mapping file has one row per VAV-room pair)
# ---------------------------------------------------------------------------
rooms = []
for building, (_, map_file, _) in FILES.items():
    m = pd.read_csv(RAW / map_file)
    room_col = "room_num" if "room_num" in m.columns else "room_number"   # the two file versions differ
    m[room_col] = m[room_col].astype(str).str.strip()
    if building == "DBH":
        m[room_col] = m[room_col].replace(DBH_RENAME)
    m = m.dropna(subset=["vavName"])
    m["vavName"] = m["vavName"].astype(str).str.strip()
    for room, g in m.groupby(room_col):
        floor = re.search(r"Floor-(\d+)", str(g["floorRef"].iloc[0]))
        rooms.append({
            "room_id": f"{building}|{room}",
            "building": building,
            "room": room,
            "type_raw": g["room_type"].iloc[0],
            "room_capacity": g["room_capacity"].dropna().iloc[0] if "room_capacity" in g and g["room_capacity"].notna().any() else None,
            "room_size_sf": g["room_size_sf"].dropna().iloc[0] if g["room_size_sf"].notna().any() else None,
            "floor": int(floor.group(1)) if floor else None,
            "ahu_ref": "|".join(sorted({str(a).split()[-1] for a in g["ahuRef"]})),   # "Bren Hall AH-01" -> "AH-01"
            "vavs": sorted(g["vavName"].unique()),                                      # used to attach VAV readings
        })
rooms = pd.DataFrame(rooms)
rooms["room_type"] = rooms["type_raw"].map(TYPE_MAP).fillna(rooms["type_raw"])
rooms["n_vavs"] = rooms["vavs"].str.len()
print(f"Rooms in the mapping files: {len(rooms)}  {rooms.building.value_counts().to_dict()}")

# ---------------------------------------------------------------------------
# 2. HVAC features from step 1, and the full, fixed column order of the output
# ---------------------------------------------------------------------------
hvac = {}
for building in FILES:
    path = PROCESSED / f"hvac_features_{building}.pkl"
    if path.is_file():
        hvac[building] = pd.read_pickle(path)
    else:
        print(f"  {building}: no {path.name} (run load_energy.py with its HVAC file); its HVAC features stay blank")

hvac_columns = []
for group in ("room", "vav", "ahu", "bldg"):
    if group not in HVAC_FEATURE_GROUPS:
        continue
    for data in hvac.values():
        names = data["tables"][group].columns if group == "bldg" else data["tables"][group].keys()
        for name in names:
            col = name if group == "bldg" else f"{group}_{name}"
            if col not in hvac_columns:
                hvac_columns.append(col)

final_columns = (["building_name", "room_name", "Timestamp", "cycle"] + ROOM_FEATURES + TIME_FEATURES
                 + hvac_columns + ["energy"])
print(f"Feature columns: {len(final_columns) - 4} ({len(ROOM_FEATURES)} room labels, {len(TIME_FEATURES)} time, "
      f"{len(hvac_columns)} HVAC)")


def owner_average(table: pd.DataFrame, owners: list) -> pd.Series:
    """A room's value from the VAVs/AHUs feeding it: the mean of numbers, the first filled value of text."""
    present = [o for o in owners if o in table.columns]
    if not present:
        return pd.Series(index=table.index, dtype="float32")
    part = table[present]
    if all(pd.api.types.is_numeric_dtype(part[c]) for c in present):
        return part.mean(axis=1)
    return part.bfill(axis=1).iloc[:, 0]


def hvac_block(room: pd.Series, index: pd.DatetimeIndex) -> pd.DataFrame:
    """The room's HVAC feature columns at the given timestamps."""
    data = hvac.get(room["building"])
    cols = {}
    if data is not None:
        t = data["tables"]
        ahus = sorted({data["vav_ahu"].get(v) for v in room["vavs"]} - {None})
        if "room" in HVAC_FEATURE_GROUPS:
            for name, table in t["room"].items():
                if room["room"] in table.columns:
                    cols[f"room_{name}"] = table[room["room"]]
        if "vav" in HVAC_FEATURE_GROUPS:
            for name, table in t["vav"].items():
                cols[f"vav_{name}"] = owner_average(table, room["vavs"])
        if "ahu" in HVAC_FEATURE_GROUPS:
            for name, table in t["ahu"].items():
                cols[f"ahu_{name}"] = owner_average(table, ahus)
        if "bldg" in HVAC_FEATURE_GROUPS:
            for name in t["bldg"].columns:
                cols[name] = t["bldg"][name]
    block = pd.DataFrame(cols).reindex(index) if cols else pd.DataFrame(index=index)
    return block.reindex(columns=hvac_columns)


def in_cycle(index: pd.DatetimeIndex) -> pd.Series:
    """1 where a 15-min timestamp's time-of-day falls in [config.DAY_START, config.DAY_END), else 0."""
    start, end = pd.Timestamp(DAY_START).time(), pd.Timestamp(DAY_END).time()
    t = pd.Series(index.time, index=index)
    return ((t >= start) & (t < end)).astype(int)


# ---------------------------------------------------------------------------
# 3. One row per room per timestamp, written room by room to one file per method
# ---------------------------------------------------------------------------
energy = {method: pd.read_pickle(PROCESSED / f"energy_weekday_{method}.pkl") for method in METHODS}
for method, e in energy.items():
    dupes = sorted(set(e.columns[e.columns.duplicated()]))
    if dupes:       # e.g. a DBH_RENAME target that is also a room of its own
        print(f"{method}: room columns found twice in the energy file, first one kept: {dupes}")
        energy[method] = e.loc[:, ~e.columns.duplicated()]
outputs = {method: PROCESSED / f"features_{method}.csv" for method in METHODS}
written = {method: 0 for method in METHODS}
skipped = {method: [] for method in METHODS}
first = {method: True for method in METHODS}

for method in METHODS:
    not_mapped = sorted(set(energy[method].columns) - set(rooms["room_id"]))
    more = f" ... (+{len(not_mapped) - 10} more)" if len(not_mapped) > 10 else ""
    print(f"{method}: rooms in the energy file but not in the mapping (left out): {len(not_mapped)} {not_mapped[:10]}{more}")

for _, room in rooms.sort_values(["building", "room"]).iterrows():
    targets = {}
    for method in METHODS:
        e = energy[method]
        if room["room_id"] not in e.columns:
            continue
        series = e[room["room_id"]].dropna()       # blank where only the other building has readings
        if series.sum() <= 0:                       # no energy the whole period: likely an unmetered room
            skipped[method].append(room["room_id"])
            continue
        targets[method] = series
    if not targets:
        continue

    index = next(iter(targets.values())).index
    targets = {m: s.reindex(index) for m, s in targets.items()}
    rows = pd.DataFrame({
        "building_name": room["building"],
        "room_name": room["room"],
        "Timestamp": index.tz_localize(None),
        "cycle": in_cycle(index).to_numpy(),
    })
    for col in ROOM_FEATURES:
        rows[col] = room[col]
    rows["day_of_week"] = index.day_of_week
    rows["hour"] = index.hour
    rows = pd.concat([rows, hvac_block(room, index).reset_index(drop=True)], axis=1)

    for method, series in targets.items():
        out = rows.assign(energy=series.round(4).to_numpy())[final_columns]
        out.to_csv(outputs[method], mode="w" if first[method] else "a", header=first[method], index=False,
                   float_format="%.6g")
        first[method] = False
        written[method] += len(out)

for method in METHODS:
    more = f" ... (+{len(skipped[method]) - 10} more)" if len(skipped[method]) > 10 else ""
    print(f"\n{method}: dropped, zero energy the whole period (likely unmetered): {len(skipped[method])} "
          f"{skipped[method][:10]}{more}")
    print(f"  saved {outputs[method]}: {written[method]:,} rows x {len(final_columns)} columns")

# Check yourself:
#   - Open output/analysis/hvac_columns_<building>.csv and look at what was left out and why. Is anything you would
#     expect to explain energy missing because it is (a copy of) an energy input?
#   - Compare energy by cycle (0 vs 1): does occupied/unoccupied look useful for ILM, NILM, or both?
#   - Rows of rooms on one VAV are not independent. How will you split training and test data?