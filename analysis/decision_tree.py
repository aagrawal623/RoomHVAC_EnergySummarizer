"""
STEP 3: Which features explain how much energy a room uses in a 15-minute interval?

Input: output/analysis/features_<METHOD>.csv from room_table.py, one row per ROOM PER 15-MIN TIMESTAMP:
    building_name | room_name | Timestamp | cycle | features ... | energy
    (column 1 = building, 2 = room, 3 = timestamp, last = energy in kBTU; everything else except 'cycle' is a feature)

Each row ("object") is one room at one timestamp. The tree learns rules like
    "rooms on AH-01, between 9 and 10am, with the damper above 40%  ->  about 0.4 kBTU in those 15 minutes".
Its final groups are groups of (room, timestamp) rows with similar energy.

How it decides how big the tree should be, and which features matter:
  1. Grow a big tree with every feature, then prune it back (cost-complexity pruning). The pruning strength is
     chosen by how well the tree predicts rooms it was NOT built from (GroupKFold: whole rooms are hidden, and
     rooms that share a VAV are hidden together), using the one-standard-error rule.
  2. Rank the features with permutation importance on those hidden rooms: shuffle one column, see how much worse
     the predictions get.

Put this file in:  <repo>/analysis/decision_tree.py
Run (from the repo main folder):
    python3 analysis/decision_tree.py                       # features_ILM.csv and features_NILM.csv
    python3 analysis/decision_tree.py path/to/table.csv     # any table in the same layout
The first run reads the big CSV once and saves a smaller per-building copy (cache_*.pkl); later runs reuse it.

Out (in output/analysis/, <tag> = input file name, e.g. features_ILM):
    trees_<tag>_<building>_tree.txt         the final tree as text
    trees_<tag>_<building>_pruning.csv      every pruning strength tried and its score on hidden rooms
    trees_<tag>_<building>_importance.csv   every feature: how much the tree uses it, and how much it matters
    trees_<tag>_<building>_importance.png   the top features, as a bar chart
    trees_<tag>_<building>_groups.csv       the final groups: size, energy, which rooms / types / hours
    trees_<tag>_summary.csv                 one row per building
"""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # save pictures to files without opening windows
import matplotlib.pyplot as plt
import sklearn
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GroupKFold, cross_validate
from sklearn.inspection import permutation_importance
from config import RAW, PROCESSED, OUTPUTS, METHODS, FILES, DBH_RENAME

# ---- settings you can change ------------------------------------------------
DAYTIME_ONLY = True           # keep only rows with cycle == 1 (7:00-22:30). False = all hours, cycle becomes a feature
PER_SQFT = True               # True = energy / room size (kBTU per sq ft per 15 min). False = raw kBTU
SIZE_COL = "room_size_sf"     # the column with the room's square footage
USE_LOG = False               # True = log10 of the energy so a few huge readings matter less
SEARCH_ROWS = None          # rows sampled per building to choose the pruning and rank features (None = all rows;
                              # more rows = steadier answer but slower: roughly doubles the time per doubling)
MIN_LEAF_SHARE = 0.002        # smallest group a tree may make, as a share of the rows (0.002 = 0.2%)
MAX_DEPTH = 12                # safety cap so the full tree stays a manageable size; pruning decides the rest
N_ALPHAS = 8                  # how many pruning strengths to try (spread along the pruning path)
N_FOLDS = 5                   # GroupKFold: each round hides about 1/5 of the rooms
PERM_REPEATS = 3              # permutation importance: how many times each column is shuffled
N_RESAMPLES = 20              # "is the first split stable?" check (resampling whole rooms)
MAX_CATEGORIES = 30           # text features with more distinct values than this are skipped (probably an ID)
CHUNK_ROWS = 200_000          # rows read from the big CSV at a time
TOP_N = 20                    # how many features to print and plot
# -----------------------------------------------------------------------------

rng = np.random.default_rng(0)
NATIVE_NAN = tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 3)   # trees can take blanks directly


# =============================================================================
# 1. Read the big table once, keep what we need, cache it per building
# =============================================================================
def load_table(path):
    """
    Reads the CSV in pieces of CHUNK_ROWS rows. Keeps daytime rows if DAYTIME_ONLY. Numbers become float32
    (half the memory), text stays text. Splits by building, drops columns that are blank for that building,
    and saves each building as cache_<tag>_<building>.pkl so the next run skips this step.
    """
    tag = path.stem + ("_day" if DAYTIME_ONLY else "_all")
    header = list(pd.read_csv(path, nrows=0).columns)
    b_col, r_col, t_col, target = header[0], header[1], header[2], header[-1]
    caches = {b: PROCESSED / f"cache_{tag}_{b}.pkl" for b in FILES}
    if all(c.is_file() and c.stat().st_mtime > path.stat().st_mtime for c in caches.values()):
        print(f"  using cached copies: {[c.name for c in caches.values()]}")
        return {b: pd.read_pickle(c) for b, c in caches.items()}, b_col, r_col, target

    start = time.time()
    parts, text_cols, n_read = {b: [] for b in FILES}, set(), 0
    for chunk in pd.read_csv(path, chunksize=CHUNK_ROWS, low_memory=False):
        n_read += len(chunk)
        chunk = chunk.drop(columns=t_col)                    # 'hour' and 'day_of_week' already carry the time
        if DAYTIME_ONLY and "cycle" in chunk:
            chunk = chunk[chunk["cycle"] == 1].drop(columns="cycle")
        for col in chunk.columns.drop([b_col, r_col]):
            if not pd.api.types.is_numeric_dtype(chunk[col]):   # text, or numbers mixed with a few words
                num = pd.to_numeric(chunk[col], errors="coerce")
                if num.notna().sum() >= 0.9 * chunk[col].notna().sum() and col not in text_cols:
                    chunk[col] = num
                else:
                    text_cols.add(col)
        num_cols = [c for c in chunk.columns if c not in text_cols and c not in (b_col, r_col)]
        chunk[num_cols] = chunk[num_cols].astype("float32")
        for b, g in chunk.groupby(b_col):
            parts.setdefault(b, []).append(g)
        print(f"  read {n_read:,} rows ({time.time() - start:.0f} s)", end="\r")
    print()

    tables = {}
    for b, ps in parts.items():
        if not ps:
            continue
        d = pd.concat(ps, ignore_index=True)
        for c in text_cols:                                  # a column that was text anywhere is text everywhere
            d[c] = d[c].map(lambda v: v if isinstance(v, str) or pd.isna(v) else f"{v:g}")
        blank = [c for c in d.columns if d[c].isna().all()]
        d = d.drop(columns=blank)
        d[r_col] = d[r_col].astype(str)
        d = d.copy()                                         # store it in one tidy block (faster later)
        print(f"  {b}: {len(d):,} rows, {d[r_col].nunique()} rooms, {d.shape[1] - 3} feature columns "
              f"({len(blank)} columns blank for this building dropped)")
        d.to_pickle(caches[b])
        tables[b] = d
    return tables, b_col, r_col, target


# =============================================================================
# 2. Which rooms must be hidden together (they share a VAV, so their energy is one measurement split up)
# =============================================================================
def vav_groups(building):
    files = FILES[building]
    m = pd.read_csv(RAW / files[1], dtype=str)
    room_col = "room_num" if "room_num" in m.columns else "room_number"
    m = m.dropna(subset=[room_col, "vavName"])
    m[room_col] = m[room_col].str.strip()
    if building == "DBH":
        m[room_col] = m[room_col].replace(DBH_RENAME)
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, g in m.groupby("vavName"):                        # every room on the same VAV joins one group
        rooms = list(g[room_col])
        for r in rooms[1:]:
            parent[find(r)] = find(rooms[0])
    return {r: find(r) for r in m[room_col]}


# =============================================================================
# 3. Features -> the all-numbers table X that scikit-learn needs
# =============================================================================
def prepare_features(d, feature_cols):
    """
    Numbers stay numbers (blanks stay blank if this scikit-learn version handles them, else median-filled).
    Text becomes one 0/1 column per value ("room_type=Office"); blank text becomes its own value "missing".
    `owner` remembers which original column each X column came from.
    """
    X, owner, notes = {}, {}, []
    for f in feature_cols:
        s = d[f]
        if pd.api.types.is_numeric_dtype(s):
            if s.nunique(dropna=True) <= 1:
                notes.append(f"skipped '{f}': one value only")
                continue
            if s.isna().any() and not NATIVE_NAN:
                s = s.fillna(s.median())
            X[f] = s.astype("float32")
            owner[f] = f
        else:
            s = s.fillna("missing").astype(str)
            k = s.nunique()
            if k <= 1 or k > MAX_CATEGORIES:
                notes.append(f"skipped '{f}': {k} different text value(s)")
                continue
            for v, dummy in pd.get_dummies(s, prefix=f, prefix_sep="=").items():
                X[v] = dummy.astype("float32")
                owner[v] = f
    return pd.DataFrame(X, index=d.index), owner, notes


def new_tree(alpha=0.0, min_leaf=MIN_LEAF_SHARE):
    return DecisionTreeRegressor(min_samples_leaf=min_leaf, max_depth=MAX_DEPTH, ccp_alpha=alpha, random_state=0)


def one_se_pick(means, ses, simplicity):
    """Best mean score, then the SIMPLEST option within one standard error of it (bigger simplicity = simpler)."""
    means, ses, simplicity = map(np.asarray, (means, ses, simplicity))
    best = means.argmax()
    ok = np.where(means >= means[best] - ses[best])[0]
    return ok[np.argmax(simplicity[ok])]


def tree_as_text(tree, names, X, unit):
    """The tree's questions, where blank values go, and each final group's size and average energy."""
    t, lines = tree.tree_, []
    has_blanks = X.isna().any().to_numpy()
    left_blank = getattr(t, "missing_go_to_left", None)

    def walk(node, depth):
        pad = "|   " * depth
        if t.children_left[node] == -1:
            lines.append(f"{pad}--> group {node}: {t.n_node_samples[node]:,} rows, "
                         f"average {t.value[node].ravel()[0]:.4g}{' (log10 ' + unit + ')' if USE_LOG else ' ' + unit}")
            return
        f, cut = t.feature[node], t.threshold[node]
        blanks = ["", ""]
        if left_blank is not None and has_blanks[f]:
            blanks[0 if left_blank[node] else 1] = "   (+ blanks)"
        lines.append(f"{pad}|--- {names[f]} <= {cut:.3g}{blanks[0]}")
        walk(t.children_left[node], depth + 1)
        lines.append(f"{pad}|--- {names[f]} >  {cut:.3g}{blanks[1]}")
        walk(t.children_right[node], depth + 1)
    walk(0, 0)
    return "\n".join(lines)


# =============================================================================
# 4. Everything for one building
# =============================================================================
def analyze(tag, building, d, r_col, target):
    print(f"\n{'=' * 78}\n{tag} / {building}")
    d = d[d[target].notna()].reset_index(drop=True).copy()
    unit = "kBTU"
    if PER_SQFT:                                             # energy per square foot of the room
        ok = d[SIZE_COL].notna() & (d[SIZE_COL] > 0)
        if (~ok).any():
            print(f"  dropped {(~ok).sum():,} rows of {d.loc[~ok, r_col].nunique()} room(s) with no {SIZE_COL}")
        d = d[ok].reset_index(drop=True).copy()
        d[target] = d[target] / d[SIZE_COL]
        unit = "kBTU/sq ft"
    y = d[target].to_numpy(dtype="float64")
    if USE_LOG:
        tiny = np.quantile(y[y > 0], 0.01)
        y = np.log10(np.clip(y, 0, None) + tiny)
    groups_map = vav_groups(building)
    groups = d[r_col].map(groups_map).fillna(d[r_col]).to_numpy()
    print(f"{len(d):,} rows, {d[r_col].nunique()} rooms in {len(set(groups))} VAV groups "
          f"(rooms sharing a VAV are always hidden together)")

    feature_cols = [c for c in d.columns if c not in (d.columns[0], r_col, target)]
    X, owner, notes = prepare_features(d, feature_cols)
    for n in notes[:15]:
        print("  note:", n)
    if len(notes) > 15:
        print(f"  note: ... and {len(notes) - 15} more skipped columns")
    print(f"{len(set(owner.values()))} usable features -> {X.shape[1]} columns for the tree"
          f"{'' if NATIVE_NAN else ' (blanks filled with medians: scikit-learn < 1.3)'}")

    # ---- sample for the search -------------------------------------------------
    n = len(d) if SEARCH_ROWS is None else min(SEARCH_ROWS, len(d))
    idx = np.sort(rng.choice(len(d), size=n, replace=False))
    Xs, ys, gs = X.iloc[idx], y[idx], groups[idx]
    cv = GroupKFold(n_splits=N_FOLDS)

    # ---- choose the pruning strength on hidden rooms ------------------------------
    t0 = time.time()
    alphas = np.unique(new_tree().cost_complexity_pruning_path(Xs, ys).ccp_alphas)
    if len(alphas) > N_ALPHAS:
        alphas = alphas[np.unique(np.linspace(0, len(alphas) - 1, N_ALPHAS).round().astype(int))]
    rows = []
    for a in alphas:
        res = cross_validate(new_tree(a), Xs, ys, cv=cv, groups=gs, scoring="r2", return_estimator=True)
        s = res["test_score"]                                # one R^2 per round of hidden rooms
        leaves = int(np.mean([t.get_n_leaves() for t in res["estimator"]]))
        rows.append({"alpha": a, "groups": leaves, "cv_r2": s.mean(), "cv_r2_se": s.std(ddof=1) / np.sqrt(len(s))})
        print(f"  pruning {a:.3g}: {leaves:4d} groups, R^2 on hidden rooms {s.mean():.3f} "
              f"(+/- {rows[-1]['cv_r2_se']:.3f})  [{time.time() - t0:.0f} s]")
    pruning = pd.DataFrame(rows)
    pruning.to_csv(OUTPUTS / f"trees_{tag}_{building}_pruning.csv", index=False)
    i = one_se_pick(pruning["cv_r2"], pruning["cv_r2_se"], pruning["alpha"])
    alpha, cv_r2, cv_se = pruning.loc[i, "alpha"], pruning.loc[i, "cv_r2"], pruning.loc[i, "cv_r2_se"]
    print(f"Chosen (1-SE rule): pruning {alpha:.3g}, R^2 on hidden rooms {cv_r2:.3f} "
          f"(best of all strengths {pruning['cv_r2'].max():.3f})")

    # ---- permutation importance on hidden rooms -----------------------------------
    t0 = time.time()
    perm = pd.Series(0.0, index=X.columns)
    for train, test in cv.split(Xs, ys, gs):
        t = new_tree(alpha).fit(Xs.iloc[train], ys[train])
        used = Xs.columns[t.feature_importances_ > 0]        # columns the tree never uses have importance 0
        if len(used):
            r = permutation_importance(t, Xs.iloc[test], ys[test], scoring="r2", n_repeats=PERM_REPEATS,
                                       random_state=0, n_jobs=1)
            perm += pd.Series(r.importances_mean, index=Xs.columns).reindex(perm.index).fillna(0) / N_FOLDS
    print(f"  permutation importance done [{time.time() - t0:.0f} s]")

    # ---- final tree on all rows ------------------------------------------------
    tree = new_tree(alpha).fit(X, y)
    train_r2 = tree.score(X, y)
    text = tree_as_text(tree, list(X.columns), X, unit)
    (OUTPUTS / f"trees_{tag}_{building}_tree.txt").write_text(text + "\n")
    print(f"\nFinal tree: {tree.get_n_leaves()} groups, depth {tree.get_depth()}, "
          f"R^2 on all rows it was built from {train_r2:.3f}")
    print(text if tree.get_n_leaves() <= 24 else
          "\n".join(text.split("\n")[:40]) + f"\n  ... (full tree in trees_{tag}_{building}_tree.txt)")

    imp = pd.DataFrame({"feature": [owner[c] for c in X.columns], "column": X.columns,
                        "tree_importance": tree.feature_importances_, "hidden_room_importance": perm.values})
    imp = imp.sort_values(["hidden_room_importance", "tree_importance"], ascending=False)
    imp.to_csv(OUTPUTS / f"trees_{tag}_{building}_importance.csv", index=False)
    top = imp[(imp.tree_importance > 0) | (imp.hidden_room_importance > 0)].head(TOP_N)
    print(f"\nTop features (hidden_room_importance = how much R^2 on hidden rooms drops when the column is shuffled):")
    print(top.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    if len(top):
        fig, ax = plt.subplots(figsize=(8, 0.35 * len(top) + 1))
        ax.barh(top["column"][::-1], top["hidden_room_importance"][::-1], color="tab:blue")
        ax.set_xlabel("drop in R^2 on hidden rooms when the column is shuffled")
        ax.set_title(f"{tag} / {building}: most important features")
        fig.savefig(OUTPUTS / f"trees_{tag}_{building}_importance.png", dpi=110, bbox_inches="tight")
        plt.close(fig)

    # first split stability: resample whole VAV groups
    firsts = {}
    uniq = np.unique(gs)
    for _ in range(N_RESAMPLES):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        rows_i = np.concatenate([np.where(gs == g)[0] for g in pick])
        t = new_tree(alpha).fit(Xs.iloc[rows_i], ys[rows_i])
        if t.tree_.node_count > 1:
            f = owner[Xs.columns[t.tree_.feature[0]]]
            firsts[f] = firsts.get(f, 0) + 1
    firsts = pd.Series(firsts, dtype=float).sort_values(ascending=False) / N_RESAMPLES
    print("\nFirst split when whole rooms are resampled:", ", ".join(f"{k} {v:.2f}" for k, v in firsts.items()))

    # ---- the final groups ------------------------------------------------------
    leaf = tree.apply(X)
    g = d.assign(group=leaf, y=y)
    desc = g.groupby("group").agg(rows=("y", "size"), rooms=(r_col, "nunique"),
                                  mean_energy=(target, "mean"), median_energy=(target, "median"),
                                  spread=(target, "std"))                 # in kBTU/sq ft when PER_SQFT
    for col in [c for c in ("room_type", "ahu_ref") if c in g]:
        desc[f"main_{col}"] = g.groupby("group")[col].agg(
            lambda s: f"{s.value_counts().index[0]} ({s.value_counts(normalize=True).iloc[0]:.0%})" if s.notna().any() else "")
    if "hour" in g:
        desc["hours"] = g.groupby("group")["hour"].agg(lambda s: f"{int(s.quantile(.1))}-{int(s.quantile(.9))}")
    desc["top_rooms"] = g.groupby("group")[r_col].agg(
        lambda s: ", ".join(f"{k} ({v:.0%})" for k, v in s.value_counts(normalize=True).head(3).items()))
    desc = desc.sort_values("mean_energy")
    desc.to_csv(OUTPUTS / f"trees_{tag}_{building}_groups.csv")
    print(f"\nFinal groups (energy in {unit} per 15 min, lowest to highest; 'hours' = middle 80% of the rows' hours):")
    print(desc.head(30).to_string(float_format=lambda v: f"{v:.4g}"))
    if len(desc) > 30:
        print(f"  ... {len(desc) - 30} more groups in trees_{tag}_{building}_groups.csv")

    return {"input": tag, "building": building, "rows": len(d), "rooms": d[r_col].nunique(),
            "usable_features": len(set(owner.values())), "groups": tree.get_n_leaves(), "depth": tree.get_depth(),
            "cv_r2_hidden_rooms": round(cv_r2, 3), "cv_r2_se": round(cv_se, 3), "train_r2": round(train_r2, 3),
            "top_feature": top["column"].iloc[0] if len(top) else "",
            "first_split": firsts.index[0] if len(firsts) else "",
            "first_split_share": round(firsts.iloc[0], 2) if len(firsts) else 0.0}


def run_file(path):
    print(f"\n{'#' * 78}\n{path.name}   (daytime only: {DAYTIME_ONLY}, per sq ft: {PER_SQFT}, log: {USE_LOG})")
    tables, b_col, r_col, target = load_table(path)
    rows = [analyze(path.stem, b, d, r_col, target) for b, d in tables.items()]
    summary = pd.DataFrame(rows)
    summary.to_csv(OUTPUTS / f"trees_{path.stem}_summary.csv", index=False)
    print(f"\nSUMMARY for {path.stem} (saved as trees_{path.stem}_summary.csv)")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    paths = [Path(a) for a in sys.argv[1:]] or [PROCESSED / f"features_{m}.csv" for m in METHODS]
    for p in paths:
        if not p.is_file():
            sys.exit(f"Not found: {p}  (put the features files in output/analysis/, or give the path)")
        run_file(p)