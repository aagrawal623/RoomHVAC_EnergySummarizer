"""
STEP 2: Build one long table per energy method with one row per room per 15-minute timestamp: its
labels (room_type, size, floor, ahu, vav), a day/night 'cycle' flag, and the target energy reading.

Note: in SBSG one VAV often serves 2-6 rooms, and the teammate's file splits that VAV's energy between
its rooms (mostly equally), so rows for rooms on the same VAV are not independent measurements at a given
timestamp. The first version of this script addressed that by merging such rooms into one "profile" and
summing their energy and area. This version instead keeps one row per room, as a decision tree needs
room_name as its own column; keep the shared-VAV caveat in mind when you interpret feature importance.

Put this file in:  <repo>/analysis/room_table.py

In:   output/analysis/energy_weekday_<METHOD>.pkl   (from step 1)
      data/<building>_vav_room_mapping.csv
Out:  output/analysis/features_<METHOD>.csv
      (one row per room per 15-min timestamp: building_name, room_name, Timestamp, cycle, features..., energy)

Run (from the repo main folder):  python3 analysis/room_table.py
"""
import re
import pandas as pd
from config import RAW, PROCESSED, FILES, METHODS, TYPE_MAP, DBH_RENAME, FEATURE_COLUMNS, DAY_START, DAY_END

# ---------------------------------------------------------------------------
# 1. One row per room with its labels (the mapping file has one row per VAV-room pair)
# ---------------------------------------------------------------------------
rooms = []
for building, (_, map_file) in FILES.items():
    m = pd.read_csv(RAW / map_file)
    room_col = "room_num" if "room_num" in m.columns else "room_number"   # the two file versions differ
    m[room_col] = m[room_col].astype(str)
    if building == "DBH":
        m[room_col] = m[room_col].replace(DBH_RENAME)
    for room, g in m.groupby(room_col):
        floor = re.search(r"Floor-(\d+)", str(g["floorRef"].iloc[0]))
        rooms.append({
            "room_id": f"{building}|{room}",
            "building": building,
            "room": room,
            "type_raw": g["room_type"].iloc[0],
            "sq_ft": g["room_size_sf"].dropna().iloc[0] if g["room_size_sf"].notna().any() else None,
            "size_fine": g["room_bucket"].iloc[0],
            "floor": int(floor.group(1)) if floor else None,
            "ahu": str(g["ahuRef"].iloc[0]).split()[-1],        # "Bren Hall AH-01" -> "AH-01"
            "vavs": "|".join(sorted(g["vavName"].unique())),     # the set of VAVs serving this room
        })
rooms = pd.DataFrame(rooms)
rooms["room_type"] = rooms["type_raw"].map(TYPE_MAP).fillna(rooms["type_raw"])
print(f"Rooms in the mapping files: {len(rooms)}  {rooms.building.value_counts().to_dict()}")


def in_cycle(timestamps: pd.Series) -> pd.Series:
    """1 where a 15-min timestamp's time-of-day falls in [config.DAY_START, config.DAY_END), else 0."""
    start, end = pd.Timestamp(DAY_START).time(), pd.Timestamp(DAY_END).time()
    t = timestamps.dt.time
    return ((t >= start) & (t < end)).astype(int)


# ---------------------------------------------------------------------------
# 2. For each method: attach energy, drop unusable rooms, melt to one row per room per timestamp
# ---------------------------------------------------------------------------
final_columns = ["building_name", "room_name", "Timestamp", "cycle"] + FEATURE_COLUMNS + ["energy"]
rename_to_schema = {"building": "building_name", "room": "room_name", "size_fine": "room_bucket",
                    "sq_ft": "room_size_sf", "ahu": "ahu_ref", "vavs": "vav_name"}

for method in METHODS:
    print(f"\n{'=' * 60}\n{method}")
    energy = pd.read_pickle(PROCESSED / f"energy_weekday_{method}.pkl")

    in_energy_not_map = sorted(set(energy.columns) - set(rooms["room_id"]))
    print(f"  rooms in the energy file but not in the mapping (dropped): {len(in_energy_not_map)} {in_energy_not_map}")
    energy = energy.drop(columns = in_energy_not_map, errors = "ignore")

    room_totals = energy.sum()
    zero_rooms = sorted(room_totals[room_totals <= 0].index)
    print(f"  dropped, zero energy the whole period (likely unmetered): {len(zero_rooms)} {zero_rooms}")
    energy = energy.drop(columns = zero_rooms)

    no_size = rooms.loc[rooms["room_id"].isin(energy.columns), "sq_ft"].isna()
    print(f"  rooms with no square footage (kept, room_size_sf left blank): {no_size.sum()}")

    # One row per room per 15-min timestamp, labels attached by room_id
    energy = energy.rename_axis("Timestamp").reset_index()
    long = energy.melt(id_vars = "Timestamp", var_name = "room_id", value_name = "energy")
    long = long.merge(rooms, on = "room_id", how = "inner")    # inner drops rooms not in the mapping

    long["cycle"] = in_cycle(long["Timestamp"])
    long["day_of_week"] = long["Timestamp"].dt.dayofweek
    long["hour"] = long["Timestamp"].dt.hour
    long["Timestamp"] = long["Timestamp"].dt.tz_localize(None)
    long["energy"] = long["energy"].round(4)

    long = long.rename(columns = rename_to_schema)[final_columns]
    long = long.sort_values(["Timestamp", "building_name", "room_name"]).reset_index(drop = True)

    print(f"  table: {len(long):,} rows x {long.shape[1]} columns, "
          f"{long['room_name'].nunique()} rooms, cycle=1 for {long['cycle'].mean():.0%} of rows")
    out = PROCESSED / f"features_{method}.csv"
    long.to_csv(out, index = False)
    print(f"  saved {out}")

# Check yourself:
#   - Rows for rooms on the same VAV come from the teammate's split of one measurement; see this file's
#     docstring. Grouping by vav_name lets you see which rows share that non-independence.
#   - Compare the energy column's distribution by cycle (0 vs 1): does occupied/unoccupied look like a
#     feature the tree should find useful, for ILM, for NILM, or both?
#   - Which rooms were dropped as zero-energy the whole period, and are they the same for ILM and NILM?