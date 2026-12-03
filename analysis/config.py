"""
Settings shared by every step of the analysis. Change things here, not inside the scripts.

Put this file in:  <repo>/analysis/config.py
You never run this file directly; the step scripts import it.
"""
from pathlib import Path

# Folder layout. This file lives in <repo>/analysis/, so the repo's main folder is the one above analysis/.
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data"                          # the input CSVs go in the repo's data/ folder
PROCESSED = ROOT / "output" / "analysis"     # each step writes its in-between results here
OUTPUTS = ROOT / "output" / "analysis"       # figures and tables for slides
for folder in (PROCESSED, OUTPUTS):
    folder.mkdir(parents=True, exist_ok=True)

# Input files: building code -> (15-min energy file, VAV-room mapping file, raw HVAC data file)
# The energy file is the one main.py writes with purpose 'profile'; the HVAC file is the one main.py reads.
FILES = {
    "DBH":  ("BrenHall_room_15min_consumption.csv", "BrenHall_vav_room_mapping.csv", "BrenHall2025_combined.csv"),
    "SBSG": ("SBSG_room_15min_consumption.csv",     "SBSG_vav_room_mapping.csv",     "SBSG2025_combined.csv"),
}

# Which energy estimates to analyze. Every step runs once per method and names its files with it.
#   ILM  = physics-based, from each VAV's own airflow and temperatures
#   NILM = building meters split between VAVs by airflow (SBSG NILM has very large spikes)
METHODS = ["ILM", "NILM"]

# The energy files are stamped in UTC (they start at 08:00 = midnight Pacific).
# We convert to Pacific so "7:00am" means 7:00am in the building. HVAC timestamps without a zone are read as UTC too.
LOCAL_TZ = "America/Los_Angeles"

# Date window both buildings cover, weekdays only, holidays removed
START, END = "2025-01-13", "2025-03-28"          # inclusive
HOLIDAYS = ["2025-01-20", "2025-02-17"]          # MLK Day, Presidents' Day

# Mentor's daytime window: 7:00am up to (not including) 10:30pm. Used by room_table.py to label each
# row's "cycle" (1 = inside this window, 0 = outside it) rather than to drop rows.
DAY_START, DAY_END = "07:00", "22:30"

# Room bucket file uses DBH's room numbers 3024/4024/5024; the energy file calls them 3028/4028/5028
DBH_RENAME = {"3024": "3028", "4024": "4028", "5024": "5028"}

# ─── Feature table (room_table.py) ──────────────────────────────────────────────────────
# Column order: building_name, room_name, Timestamp, cycle, <features>, energy
# <features> = ROOM_FEATURES, TIME_FEATURES, then every usable HVAC column, named by what it belongs to:
#   room_<measurement>   points named after the room itself (e.g. a zone co2 sensor for room 1100)
#   vav_<measurement>    the room's VAV(s); a room fed by several VAVs gets their average
#   ahu_<measurement>    the room's AHU(s), averaged the same way
#   bldg_<point>         building-wide points (weather, pumps, fans, schedules, ...), same for every room
# room_bucket and vav_name are left out on purpose: they are labels decided before the analysis, and this table
# is meant to find out whether such groupings are needed at all.
ROOM_FEATURES = ["room_type", "room_capacity", "room_size_sf", "floor", "ahu_ref", "n_vavs"]
TIME_FEATURES = ["day_of_week", "hour"]

# Which HVAC column groups to add. Building-wide columns are identical for every room at a timestamp, so they make
# the file much larger; drop "bldg" here if the file is too big to work with.
HVAC_FEATURE_GROUPS = ["room", "vav", "ahu", "bldg"]

# ─── Keeping the features independent of the energy ─────────────────────────────────────
# Every column the ILM/NILM calculation reads (models/hvac.py COLUMN_CANDIDATES for the fields below, plus the fan
# power columns) is left out of the features automatically, together with the columns these patterns match, which
# hold the same reading under another name or as a running total. Patterns are regexes matched against the
# lower-case header with the building prefix removed, e.g. "vav1.1 supply air flow (%)".
ENERGY_INPUT_FIELDS = ["vav_saf", "vav_sat", "vav_zt", "vav_hhw", "ahu_sat",
                       "electric_kw", "chw_tons", "chw_flow", "chw_return", "chw_supply"]
SAME_QUANTITY_PATTERNS = [
    r"^\S+ supply air flow( \(%\)| cfm)?(\.\d+)?$",            # VAV airflow under its other names / copies
    r"air volume",                                              # VAV airflow filed elsewhere ('CS3.VAV6.26:AIR VOLUME')
    r"^\S+ hhw htg (power|energy)",                             # VAV heating power (NILM heating)
    r"^whole building (electric )?meter",                       # building electric meter (NILM electric), any variant
    r"^(chw|chw btu meter) ",                                   # building chilled-water meter (NILM cooling)
    r"^(sf|rf)-?\d\S* (elec power|elec energy|motor current)",  # supply/return fan power (ILM fan energy)
]
# A kept column is also dropped if its values move almost exactly with an energy input of the same VAV, AHU or
# building (|correlation| above this), which catches a mislabeled copy of an input that the names above miss.
# A VAV measurement is dropped when that happens for at least LEAK_SHARE of the VAVs.
LEAK_CORR = 0.98
LEAK_SHARE = 0.25

# Columns that are dropped as uninformative: blank or constant over the study window, a VAV measurement present for
# fewer than MIN_VAV_COVERAGE of the mapped VAVs, or a text column with more than MAX_TEXT_LEVELS different values.
MIN_VAV_COVERAGE = 0.5
MAX_TEXT_LEVELS = 50

# One shared set of room-type names for both buildings
TYPE_MAP = {
    "office": "Office", "Faculty Office": "Office", "Graduate Office": "Office",
    "student lab": "Lab/Study", "Graduate Study Space": "Lab/Study", "workroom/lab": "Lab/Study",
    "meeting room": "Meeting", "Seminar Room": "Meeting",
    "classroom": "Classroom", "General Assignment Classroom": "Classroom",
    "conference room": "Conference", "Conference Room": "Conference",
    "lecture room": "Lecture", "telecom": "Telecom",
    "subject room": "Subject room", "lobby/reception": "Lobby",
    "food/break": "Food/Break", "corridor": "Corridor", "Support Room": "Support",
}