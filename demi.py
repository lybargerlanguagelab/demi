"""
DEMI v24 — Direct Effects Multiplicative Inference
=================

Current DEMI v24 DB-first behavior:

- Run-level sample_type controls OR calculation.
- Stored total_effects, total_effects_log, total_effects_abs, phi, phi_abs,
  phi_rank, and direction are each read independently from DEMI edge rows.
  ``total_effects`` is OR scale, ``total_effects_log`` is log-OR scale, and
  ``total_effects_abs`` is absolute log-OR. A finite valid stored value is used
  unchanged; only that missing or invalid value is calculated from the row's
  2x2 counts. Every resolved value carries a ``db_direct`` or
  ``count_fallback`` source label.
- Large target runs use ordinary OR = a*d/(b*c) for all-positive 2x2 cells.
- Large target zero-cell edges use the phi-to-log-OR edge formula.
- Extreme finite log-OR values remain on the log scale; OR-scale exports are
  clipped to finite IEEE-754 bounds instead of raising OverflowError.
- Small target runs use the small-count all-positive formula.
- Small targets use sign(phi) votes only when N*phi^2 exceeds the configured
  chi-square threshold. Zero-cell rows use the same rule.
- Small targets retain all eligible predictors in the model/effect table and
  assign +1, -1, or 0 score weights. Large targets remove below-threshold
  phi predictors before noisy-OR mediation (enabled by default).
- Model and scoring tables use ``predictor_int`` as their integer identifier.
- DEMI effect outputs use mechanism-specific names rather than regression
  terminology: ``effect_df``, ``direct_log_or_z1``, ``direct_log_or_z0``,
  ``direct_log_or_delta``, ``direct_or_z1``, and ``prior_log_odds``.
  Current model/effect tables emit only these DEMI-native names.
- Three-state scoring uses D1 for present predictors, D0 for measured-absent
  predictors, and 0 for unmeasured/missing predictors.
- Large target indirect effects use the noisy-OR mediator formula instead of
  the older Gaussian-copula matrix calculation.
- For noisy-OR models, temporal ordering is global and is read from the indexed
  ``demi_temporal_order_optimized`` table. The outcome is placed last.
  Net-count models do not read or require temporal-order values.
- Small-target hierarchy filtering is enabled by default. It excludes target
  lineage and redundant predictor ancestors using the configured hierarchy.
- Set DEMI_NET_COUNT_ALL_TARGETS=1 to use net counts for large targets too.
- Experimental small-sample pooled-Poisson probabilities are opt-in via
  ``small_sample_probability=True``. They use clustered votes, class rates
  from count cells, an explicit/consistent prior, and the absence offset.
  They are model-based posteriors pending external calibration validation.
  Primary signed-count scores and large-target raw scoring are unchanged.
- Weighted large-target probabilities use sigmoid(prior_log_odds + score),
  applied once in predict_patient. No usable evidence contributes zero and
  returns the target prior. Net-count targets retain three-anchor calibration
  unless the small-sample pooled-Poisson extension is explicitly enabled.
- A logistic conversion of direct log odds ratios is a modeling assumption;
  it does not by itself establish calibrated probabilities across targets.
- Predictor-specific denominators are supported with a separate target prior.
  Directed cluster rows use target=head and predictor=candidate; absent rows
  imply phi=0 and reverse rows never substitute. Same-direction duplicate
  conflicts or invalid inputs remain explicit unavailable probabilities.
  Hierarchy exclusions and primary small-target count weights are unchanged.
- Regenerate calibration score anchors for the v23 scoring/filtering settings;
  v22 score percentiles are not interchangeable with v23 anchors.
- DB-direct total-effect validation is prepared only for outcome edges;
  pairwise mediator edges read stored phi first and calculate phi from their
  2x2 counts only when the stored value is unavailable.
- Large pairwise graphs can be accumulated in bounded SQLite blocks without
  materializing the complete graph; the materialized noisy-OR path remains as
  an explicit reference/compatibility option.

"""

import math as _math
import os
import sqlite3
from collections import defaultdict, deque
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple, Union

import numpy as np
import pandas as pd

# =============================================================================
# CONFIG
# =============================================================================
__version__ = "24.0.0"

DEMI_DB_PATH = os.getenv("DEMI_DB_PATH")
EDGE_TABLE      = os.getenv("DEMI_EDGE_TABLE", os.getenv("DEMI_COUNTS_TABLE", "demi_counts_optimized"))
CONCEPT_TABLE   = os.getenv("DEMI_CONCEPT_TABLE", "concept_names_optimized")
SQLITE_PARAM_LIMIT = 900
CODE_GROUP_MAPPING_TABLE = os.getenv("DEMI_CODE_GROUP_MAPPING_TABLE", "code_group_mapping")
TEMPORAL_ORDER_TABLE = os.getenv(
    "DEMI_TEMPORAL_ORDER_TABLE", "demi_temporal_order_optimized"
)
NOISY_OR_PAIRWISE_COLUMNS = (
    "target_concept_code_int",
    "concept_code_int",
    "n_code_target",
    "n_code_no_target",
    "n_target_no_code",
    "n_no_code_no_target",
    "phi",
)

V6_GROUP_MEMBER_TARGETS = frozenset({
    "aa_meas_suicide_risk",
    "aa_meas_sud_risk",
    "aa_meas_psychiatric_hospitalization",
})

SMALL_THRESHOLD   = 386
HIERARCHY_EXCLUSION_VERSION = "v24_shared_v6_feature_selection_20261215"
CHI_SQUARE_CRITICAL_DEFAULT = 3.841458820694124
PAIRWISE_POLICY_VERSION = "v23_directed_missing_zero_20261019"
SCORING_RULE_NET_COUNT = "net_count_phi_chi_square"
SCORING_RULE_DIRECT_EFFECTS = "v23_noisy_or_three_state_D1_D0_Dmissing"

def _env_flag(name: str, default: bool) -> bool:
    value = os.getenv(name, "1" if default else "0").strip().lower()
    return value not in {"0", "false", "no", "off"} if default else value in {"1", "true", "yes", "on"}

def _env_chi_square_critical() -> float:
    try:
        value = float(os.getenv("DEMI_CHI_SQUARE_CRITICAL", str(CHI_SQUARE_CRITICAL_DEFAULT)))
        return value if np.isfinite(value) and value >= 0 else CHI_SQUARE_CRITICAL_DEFAULT
    except (TypeError, ValueError):
        return CHI_SQUARE_CRITICAL_DEFAULT

CHI_SQUARE_CRITICAL = _env_chi_square_critical()
NET_COUNT_ALL_TARGETS = _env_flag("DEMI_NET_COUNT_ALL_TARGETS", False)
NET_COUNT_HIERARCHY_FILTER = _env_flag("DEMI_NET_COUNT_HIERARCHY_FILTER", True)
LARGE_PHI_FILTER = _env_flag("DEMI_LARGE_PHI_FILTER", True)

# DB-direct source fields, aligned with the DEMI database documentation.
# total_effects is OR scale; total_effects_log is signed log-OR scale;
# total_effects_abs is absolute log-OR.
DB_TOTAL_EFFECT_LOG_COLUMNS = ("total_effects_log",)
DB_TOTAL_EFFECT_OR_COLUMNS = ("total_effects",)
DB_TOTAL_EFFECT_ABS_LOG_COLUMNS = ("total_effects_abs",)
DB_PHI_COLUMNS = ("phi",)
DB_PHI_ABS_COLUMNS = ("phi_abs",)
DB_PHI_RANK_COLUMNS = ("phi_rank",)
DB_DIRECTION_COLUMNS = ("direction",)
DB_DIRECT_STRICT_EFFECTS = os.getenv(
    "DEMI_DB_DIRECT_STRICT_EFFECTS", "0"
).strip().lower() not in {"0", "false", "no", "off"}
DB_EFFECTS_ONLY = os.getenv(
    "DEMI_REQUIRE_DB_EFFECTS_ONLY", "0"
).strip().lower() in {"1", "true", "yes", "on"}
DB_DIRECT_VALIDATION_TOLERANCE = float(
    os.getenv("DEMI_DB_DIRECT_VALIDATION_TOLERANCE", "1e-6")
)

NOISY_OR_ZERO_THRESHOLD = 1e-8

# Logistic-scale conversion constant pi / sqrt(3).
_PI_OVER_SQRT3 = _math.pi / _math.sqrt(3.0)   # ~= 1.8138

# Converting a valid finite log-OR to OR scale can overflow even though all
# downstream DEMI calculations can remain on the log scale.  Keep the full
# log-OR internally and cap only the compatibility OR representation to the
# finite IEEE-754 float range.
_MAX_FINITE_FLOAT = float(np.finfo(np.float64).max)
_MAX_FINITE_LOG_OR = float(_math.log(_MAX_FINITE_FLOAT))


def _finite_or_from_log_or(log_or: float) -> Optional[float]:
    """Return a positive finite OR while preserving the sign of ``log_or``."""
    value = float(log_or)
    if not _math.isfinite(value):
        return None
    clipped = min(max(value, -_MAX_FINITE_LOG_OR), _MAX_FINITE_LOG_OR)
    return float(_math.exp(clipped))


def _finite_or_array_from_log_or(values: Any) -> np.ndarray:
    """Vectorized finite OR representation; NaN inputs remain NaN."""
    array = np.asarray(values, dtype=float)
    return np.exp(np.clip(array, -_MAX_FINITE_LOG_OR, _MAX_FINITE_LOG_OR))


# =============================================================================
# SNOMED HIERARCHY
# =============================================================================
def _is_sqlite_db_path(path: Optional[str]) -> bool:
    if not path:
        return False
    s = str(path)
    if s.lower().endswith((".db", ".sqlite", ".sqlite3")):
        return True
    try:
        with open(s, "rb") as f:
            return f.read(16) == b"SQLite format 3\000"
    except Exception:
        return False


def _sqlite_readonly_uri(db_path: str) -> str:
    return Path(db_path).expanduser().resolve().as_uri() + "?mode=ro"


def _chunks(values: Iterable[int], size: int) -> Iterable[List[int]]:
    vals = list(values)
    for i in range(0, len(vals), max(int(size), 1)):
        yield vals[i:i + max(int(size), 1)]


def _validated_sql_columns(columns: Iterable[str]) -> List[str]:
    """Validate internal column names before interpolating them into SQL."""
    out: List[str] = []
    for column in columns:
        name = str(column)
        if not name or not name.replace("_", "").isalnum() or name[0].isdigit():
            raise ValueError(f"Unsafe SQL column name: {column!r}")
        if name not in out:
            out.append(name)
    if not out:
        raise ValueError("At least one SQL column must be selected.")
    return out


def _snomed_id_from_concept_code(code: Any) -> Optional[str]:
    s = str(code)
    prefix = "dx_SNOMED_"
    return s[len(prefix):] if s.startswith(prefix) else None


def _read_code_group_target_lineage(
    read_query: Callable[[str, Dict[str, Any]], pd.DataFrame],
    table: str,
    outcome: int,
) -> Set[int]:
    """Follow ancestors and descendants through intermediate concepts."""
    table = _validated_sql_columns([table])[0]
    query = f"""
        WITH RECURSIVE
        ancestors(concept_code_int) AS (
            SELECT :target_id
            UNION
            SELECT m.ancestor_concept_code_int
            FROM {table} AS m
            JOIN ancestors AS visited
              ON m.descendant_concept_code_int = visited.concept_code_int
            WHERE m.ancestor_concept_code_int IS NOT NULL
        ),
        descendants(concept_code_int) AS (
            SELECT :target_id
            UNION
            SELECT m.descendant_concept_code_int
            FROM {table} AS m
            JOIN descendants AS visited
              ON m.ancestor_concept_code_int = visited.concept_code_int
            WHERE m.descendant_concept_code_int IS NOT NULL
        )
        SELECT concept_code_int FROM ancestors
        UNION
        SELECT concept_code_int FROM descendants
    """
    rows = read_query(query, {"target_id": int(outcome)})
    values = pd.to_numeric(rows["concept_code_int"], errors="coerce").dropna()
    return set(values.astype(int)) - {int(outcome)}


@lru_cache(maxsize=8192)
def _code_group_related_ints(
    db_path: str,
    concept_int: int,
    *,
    mapping_table: str = CODE_GROUP_MAPPING_TABLE,
) -> Set[int]:
    with sqlite3.connect(_sqlite_readonly_uri(db_path), uri=True) as conn:
        def read_query(query: str, params: Dict[str, Any]) -> pd.DataFrame:
            return pd.read_sql_query(query, conn, params=params)

        return _read_code_group_target_lineage(read_query, mapping_table, concept_int)


def _valid_code_group_pairs(rel: pd.DataFrame) -> pd.DataFrame:
    required = ["descendant_concept_code_int", "ancestor_concept_code_int"]
    if rel.empty or not all(col in rel.columns for col in required):
        return pd.DataFrame(columns=required)
    out = rel[required].copy()
    for col in required:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=required)
    if out.empty:
        return pd.DataFrame(columns=required)
    for col in required:
        out[col] = out[col].astype(int)
    return out[out["descendant_concept_code_int"] != out["ancestor_concept_code_int"]]


def _read_code_group_ancestors_within(
    read_query: Callable[[str, Dict[str, Any]], pd.DataFrame],
    table: str,
    concept_ids: Set[int],
) -> Set[int]:
    """Return mapped ancestors that are also in the supplied predictor set."""
    table = _validated_sql_columns([table])[0]
    to_exclude: Set[int] = set()
    for descendants in _chunks(sorted(concept_ids), SQLITE_PARAM_LIMIT - 10):
        params = {f"descendant_{index}": value for index, value in enumerate(descendants)}
        marks = ", ".join(f":{parameter}" for parameter in params)
        query = f"""
            SELECT descendant_concept_code_int, ancestor_concept_code_int
            FROM {table}
            WHERE descendant_concept_code_int IN ({marks})
        """
        pairs = _valid_code_group_pairs(read_query(query, params))
        to_exclude.update(set(pairs["ancestor_concept_code_int"]) & concept_ids)
    return to_exclude


def _code_group_ancestors_within(
    db_path: str,
    concept_ids: Set[int],
    *,
    mapping_table: str = CODE_GROUP_MAPPING_TABLE,
) -> Set[int]:
    ids = {int(value) for value in concept_ids if pd.notna(value)}
    if not ids:
        return set()
    with sqlite3.connect(_sqlite_readonly_uri(db_path), uri=True) as conn:
        def read_query(query: str, params: Dict[str, Any]) -> pd.DataFrame:
            return pd.read_sql_query(query, conn, params=params)

        return _read_code_group_ancestors_within(read_query, mapping_table, ids)


def _build_code_group_ancestor_sets(
    db_path: str,
    concept_ids: Optional[Set[int]] = None,
    *,
    mapping_table: str = CODE_GROUP_MAPPING_TABLE,
) -> Dict[int, Set[int]]:
    ancestors: Dict[int, Set[int]] = defaultdict(set)
    with sqlite3.connect(_sqlite_readonly_uri(db_path), uri=True) as conn:
        if concept_ids is None:
            query = f"""
                SELECT descendant_concept_code_int, ancestor_concept_code_int
                FROM {mapping_table}
            """
            rel = pd.read_sql_query(query, conn)
        else:
            ids = sorted({int(x) for x in concept_ids if pd.notna(x)})
            frames = []
            chunk_size = max(1, SQLITE_PARAM_LIMIT - 10)
            for desc_chunk in _chunks(ids, chunk_size):
                marks = ",".join(["?"] * len(desc_chunk))
                query = f"""
                    SELECT descendant_concept_code_int, ancestor_concept_code_int
                    FROM {mapping_table}
                    WHERE descendant_concept_code_int IN ({marks})
                """
                frames.append(pd.read_sql_query(query, conn, params=list(desc_chunk)))
            rel = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if rel.empty:
        return ancestors
    rel = _valid_code_group_pairs(rel)
    if rel.empty:
        return ancestors
    for row in rel.itertuples(index=False):
        ancestors[int(row.descendant_concept_code_int)].add(int(row.ancestor_concept_code_int))
    return ancestors


class SNOMEDHierarchy:
    _IS_A = "116680003"
    _CHAR = {
        "inferred": "900000000000011006",
        "stated":   "900000000000010007",
    }

    def __init__(self, rel_full_path: str, characteristic: str = "inferred") -> None:
        self._path = rel_full_path
        self._char = characteristic
        self._p2c: Dict[str, Set[str]] = defaultdict(set)
        self._c2p: Dict[str, Set[str]] = defaultdict(set)
        self._load()

    def _load(self) -> None:
        if _is_sqlite_db_path(self._path):
            self._load_from_code_group_mapping()
            return
        print(f"[SNOMED] Loading from {self._path} ...")
        cols = [
            "id", "effectiveTime", "active", "moduleId",
            "sourceId", "destinationId", "relationshipGroup",
            "typeId", "characteristicTypeId", "modifierId",
        ]
        df = pd.read_csv(self._path, sep="\t", dtype=str, usecols=cols)
        df = df[
            (df["typeId"] == self._IS_A) &
            (df["characteristicTypeId"] == self._CHAR[self._char])
        ].copy()
        df["_t"] = df["effectiveTime"].astype(int)
        snap = df.loc[df.groupby("id")["_t"].idxmax()]
        snap = snap[snap["active"] == "1"][["sourceId", "destinationId"]]
        for child, parent in zip(snap["sourceId"], snap["destinationId"]):
            self._p2c[parent].add(child)
            self._c2p[child].add(parent)
        n = sum(len(v) for v in self._p2c.values())
        print(f"[SNOMED] Loaded {n:,} IS-A relationships.")

    def _load_from_code_group_mapping(self) -> None:
        print(
            f"[SNOMED] Loading hierarchy from {CODE_GROUP_MAPPING_TABLE} "
            f"in {self._path} ..."
        )
        query = f"""
            SELECT
                d.concept_code AS descendant_code,
                a.concept_code AS ancestor_code
            FROM {CODE_GROUP_MAPPING_TABLE} m
            JOIN {CONCEPT_TABLE} d
              ON d.concept_code_int = m.descendant_concept_code_int
            JOIN {CONCEPT_TABLE} a
              ON a.concept_code_int = m.ancestor_concept_code_int
        """
        with sqlite3.connect(_sqlite_readonly_uri(self._path), uri=True) as conn:
            df = pd.read_sql_query(query, conn)
        if df.empty:
            print("[SNOMED] Loaded 0 code_group_mapping relationships.")
            return
        desc = df["descendant_code"].astype(str)
        anc = df["ancestor_code"].astype(str)
        df = df[desc.str.startswith("dx_SNOMED_") & anc.str.startswith("dx_SNOMED_")]
        for row in df.itertuples(index=False):
            child = _snomed_id_from_concept_code(row.descendant_code)
            parent = _snomed_id_from_concept_code(row.ancestor_code)
            if child and parent and child != parent:
                self._p2c[parent].add(child)
                self._c2p[child].add(parent)
        n = sum(len(v) for v in self._p2c.values())
        print(f"[SNOMED] Loaded {n:,} code_group_mapping relationships.")

    @staticmethod
    def extract_snomed_id(dx_code: str) -> Optional[str]:
        p = "dx_SNOMED_"
        return dx_code[len(p):] if dx_code.startswith(p) else None

    @staticmethod
    def make_dx_snomed(concept_id: str) -> str:
        return f"dx_SNOMED_{concept_id}"

    def find_descendants(self, concept_id: str) -> Set[str]:
        out: Set[str] = set()
        q = deque([concept_id])
        while q:
            cur = q.popleft()
            for kid in self._p2c.get(cur, ()):
                if kid not in out:
                    out.add(kid)
                    q.append(kid)
        return out

    def find_ancestors(self, concept_id: str) -> Set[str]:
        out: Set[str] = set()
        visited = {concept_id}
        q = deque([concept_id])
        while q:
            cur = q.popleft()
            for par in self._c2p.get(cur, ()):
                if par not in visited:
                    visited.add(par)
                    out.add(par)
                    q.append(par)
        return out

    def find_parents(self, concept_id: str) -> Set[str]:
        return set(self._c2p.get(concept_id, ()))

    def find_siblings(self, concept_id: str) -> Set[str]:
        sibs: Set[str] = set()
        for p in self._c2p.get(concept_id, set()):
            sibs |= self._p2c.get(p, set())
        sibs.discard(concept_id)
        return sibs

    def enumerate_subtypes(
        self,
        root_code: str,
        min_children: int = 0,
        max_depth: Optional[int] = None,
    ) -> List[str]:
        root_id = self.extract_snomed_id(root_code)
        if not root_id:
            return [root_code]
        result: List[str] = []
        q: deque = deque([(root_id, 0)])
        visited = {root_id}
        while q:
            cur, depth = q.popleft()
            children = self._p2c.get(cur, set())
            if len(children) >= min_children:
                result.append(self.make_dx_snomed(cur))
            if max_depth is None or depth < max_depth:
                for child in children:
                    if child not in visited:
                        visited.add(child)
                        q.append((child, depth + 1))
        print(f"[SNOMED] enumerate_subtypes({root_code}): {len(result)} found.")
        return result

    def compute_blocklist(
        self,
        target_code: str,
        verbose: bool = False,
    ) -> Tuple[Set[str], Dict[str, Any]]:
        tid = self.extract_snomed_id(target_code)
        if not tid:
            return {target_code}, {"error": "Not a SNOMED concept"}
        parents     = self.find_parents(tid)
        ancestors   = self.find_ancestors(tid)
        descendants = self.find_descendants(tid)
        block_ids   = {tid} | parents | ancestors | descendants
        blocklist   = {self.make_dx_snomed(cid) for cid in block_ids}
        blocklist.add(target_code)
        diag = {
            "target": target_code, "target_id": tid,
            "total_blocked": len(blocklist),
            "breakdown": {
                "self": 1, "parents": len(parents),
                "ancestors": len(ancestors), "descendants": len(descendants),
            },
        }
        if verbose:
            print(f"[BLOCKLIST] {target_code}  total={diag['total_blocked']}")
            for k, v in diag["breakdown"].items():
                print(f"    {k}: {v}")
        return blocklist, diag

    def run_blocklist_diagnostics(
        self,
        targets: List[str],
        save_dir: str = "./diagnostics",
    ) -> pd.DataFrame:
        os.makedirs(save_dir, exist_ok=True)
        print("\n" + "=" * 80)
        print("BLOCKLIST DIAGNOSTIC ANALYSIS")
        print("=" * 80)
        rows = []
        for idx, T in enumerate(targets, 1):
            print(f"[{idx}/{len(targets)}] {T}")
            _, diag = self.compute_blocklist(T, verbose=False)
            if "error" in diag:
                print(f"  ⚠  {diag['error']}"); continue
            bd = diag["breakdown"]
            rows.append({
                "target": T, "snomed_id": diag["target_id"],
                "total_blocked": diag["total_blocked"],
                "parents": bd["parents"],
                "ancestors": bd["ancestors"], "descendants": bd["descendants"],
            })
            print(f"  blocked={diag['total_blocked']}  "
                  f"anc={bd['ancestors']}  desc={bd['descendants']}")
        df = pd.DataFrame(rows)
        csv_path = os.path.join(save_dir, "blocklist_summary.csv")
        df.to_csv(csv_path, index=False)
        print(f"\n[SAVED] {csv_path}")
        if not df.empty:
            print(f"Blocklist size - mean={df['total_blocked'].mean():.1f}  "
                  f"min={df['total_blocked'].min()}  max={df['total_blocked'].max()}")
        return df


# =============================================================================
# Outcome prevalence helper
# =============================================================================

def _compute_outcome_prevalence(
    outcome_rows: pd.DataFrame,
    pref_override: Optional[float] = None,
) -> tuple:
    n_y1 = None
    n_y0 = None

    if len(outcome_rows) > 0:
        d = outcome_rows.copy()
        for col in [
            "n_target", "n_no_target",
            "n_code_target", "n_code_no_target",
            "n_target_no_code", "n_no_code_no_target",
        ]:
            if col in d.columns:
                d[col] = pd.to_numeric(d[col], errors="coerce")

        if "n_target" in d.columns and "n_no_target" in d.columns:
            marg = d[["n_target", "n_no_target"]].dropna().copy()
            if not marg.empty:
                group = (
                    marg.groupby(["n_target", "n_no_target"])
                    .size()
                    .reset_index(name="n_rows")
                )
                group["N_total"] = group["n_target"] + group["n_no_target"]
                group = group.sort_values(
                    ["n_target", "N_total", "n_rows"],
                    ascending=[False, False, False],
                )
                chosen = group.iloc[0]
                n_y1 = float(chosen["n_target"])
                n_y0 = float(chosen["n_no_target"])

        if n_y1 is None or n_y0 is None:
            required = [
                "n_code_target", "n_code_no_target",
                "n_target_no_code", "n_no_code_no_target",
            ]
            if all(c in d.columns for c in required):
                d["y1_cells"] = d["n_code_target"].fillna(0) + d["n_target_no_code"].fillna(0)
                d["y0_cells"] = d["n_code_no_target"].fillna(0) + d["n_no_code_no_target"].fillna(0)
                d["N_total"]  = d["y1_cells"] + d["y0_cells"]
                group = (
                    d.groupby(["y1_cells", "y0_cells", "N_total"])
                    .size()
                    .reset_index(name="n_rows")
                )
                group = group.sort_values(
                    ["y1_cells", "N_total", "n_rows"],
                    ascending=[False, False, False],
                )
                chosen = group.iloc[0]
                n_y1 = float(chosen["y1_cells"])
                n_y0 = float(chosen["y0_cells"])

    if pref_override is not None:
        pref     = float(pref_override)
        n_y1_eff = pref
        n_y0_eff = 1.0 - pref
    elif n_y1 is not None and n_y0 is not None and (n_y1 + n_y0) > 0:
        pref     = n_y1 / (n_y1 + n_y0)
        n_y1_eff = n_y1
        n_y0_eff = n_y0
    else:
        pref     = 0.5
        n_y1_eff = 1.0
        n_y0_eff = 1.0

    prior_odds = n_y1_eff / n_y0_eff if n_y0_eff > 0 else 1.0
    return pref, prior_odds, n_y1, n_y0

# =============================================================================
# SNOMED ancestor helpers
# =============================================================================

def build_snomed_ancestor_sets(
    relationship_path: str,
    concept_ids: Optional[Set[int]] = None,
) -> Dict[int, Set[int]]:
    if _is_sqlite_db_path(relationship_path):
        return _build_code_group_ancestor_sets(relationship_path, concept_ids)

    ISA = 116680003
    rel = pd.read_csv(
        relationship_path,
        sep="\t",
        usecols=["id", "effectiveTime", "active", "typeId", "sourceId", "destinationId"],
        dtype=str,
    )
    rel["_t"] = rel["effectiveTime"].astype(int)
    rel = rel.loc[rel.groupby("id")["_t"].idxmax()].copy()
    rel = rel[(rel["active"] == "1") & (rel["typeId"] == str(ISA))]
    rel["sourceId"]      = rel["sourceId"].astype(int)
    rel["destinationId"] = rel["destinationId"].astype(int)

    if concept_ids is not None:
        seeds: Set[int]        = set(concept_ids)
        frontier: Set[int]     = set(seeds)
        all_relevant: Set[int] = set()
        while frontier:
            parents_of_frontier = set(
                rel.loc[rel["sourceId"].isin(frontier), "destinationId"].unique()
            )
            new_nodes = parents_of_frontier - all_relevant - seeds
            all_relevant.update(frontier)
            frontier = new_nodes
        keep = all_relevant | seeds
        rel  = rel[rel["sourceId"].isin(keep) | rel["destinationId"].isin(keep)]

    parents_map: Dict[int, Set[int]] = defaultdict(set)
    for _, row in rel.iterrows():
        parents_map[int(row["sourceId"])].add(int(row["destinationId"]))

    all_concepts: Set[int] = set(parents_map.keys()) | {
        p for ps in parents_map.values() for p in ps
    }
    ancestors: Dict[int, Set[int]] = {
        c: set(parents_map.get(c, set())) for c in all_concepts
    }
    changed = True
    while changed:
        changed = False
        for c in all_concepts:
            new_anc: Set[int] = set()
            for p in list(ancestors[c]):
                new_anc.update(ancestors.get(p, set()))
            before = len(ancestors[c])
            ancestors[c].update(new_anc)
            if len(ancestors[c]) > before:
                changed = True
    return ancestors


def get_snomed_ancestor_exclusion_mask(
    concept_codes: pd.Series,
    concept_code_strs: Optional[pd.Series],
    relationship_path: str,
) -> pd.Series:
    import warnings
    if concept_code_strs is not None:
        is_snomed = concept_code_strs.str.contains("SNOMED", na=False, regex=False)
    else:
        is_snomed = pd.Series(True, index=concept_codes.index)

    snomed_int_codes: Set[int] = set(
        concept_codes[is_snomed].dropna().astype(int).unique()
    )
    if not snomed_int_codes:
        return pd.Series(False, index=concept_codes.index)

    if _is_sqlite_db_path(relationship_path):
        try:
            to_exclude = _code_group_ancestors_within(relationship_path, snomed_int_codes)
        except Exception as e:
            warnings.warn(
                f"[DEMI] Could not query code_group_mapping hierarchy: {e}. "
                "Falling back to name-pattern rollup filter.",
                RuntimeWarning,
            )
            return pd.Series(False, index=concept_codes.index)
        return concept_codes.isin(to_exclude) & is_snomed

    try:
        ancestors = build_snomed_ancestor_sets(relationship_path, snomed_int_codes)
    except Exception as e:
        warnings.warn(
            f"[DEMI] Could not load SNOMED relationship file: {e}. "
            "Falling back to name-pattern rollup filter.",
            RuntimeWarning,
        )
        return pd.Series(False, index=concept_codes.index)

    to_exclude: Set[int] = set()
    for code_a in snomed_int_codes:
        for code_b in snomed_int_codes:
            if code_a != code_b and code_a in ancestors.get(code_b, set()):
                to_exclude.add(code_a)
                break
    return concept_codes.isin(to_exclude) & is_snomed


def _get_concept_code_str_series(df: pd.DataFrame) -> Optional[pd.Series]:
    for col in ("concept_code", "concept_code_str", "standard_concept_code"):
        if col in df.columns:
            return df[col].astype(str)
    return None


# =============================================================================
# DB helpers
# =============================================================================

def fetch_demi_subgraph_for_events(
    db_path: str,
    events: List[str],
    edge_table: str = EDGE_TABLE,
    concept_table: str = CONCEPT_TABLE,
) -> pd.DataFrame:
    if not events:
        raise ValueError("events list cannot be empty")
    events = sorted(set(str(e) for e in events))
    if len(events) > SQLITE_PARAM_LIMIT // 2:
        raise ValueError(
            f"Too many events for a two-sided subgraph query: "
            f"{len(events)} > {SQLITE_PARAM_LIMIT // 2}. "
            "Use fetch_demi_subgraph_two_sided_chunked(...) or reduce the event set."
        )
    uri = f"file:{db_path}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        ph       = ",".join(["?"] * len(events))
        lookup_q = (
            f"SELECT concept_code, concept_code_int FROM {concept_table} "
            f"WHERE concept_code IN ({ph})"
        )
        lookup = pd.read_sql_query(lookup_q, conn, params=events)
        if lookup.empty:
            raise ValueError(
                f"None of the provided concept codes were found in {concept_table}. "
                f"First few: {events[:5]}"
            )
        found   = set(lookup["concept_code"].astype(str))
        missing = [c for c in events if c not in found]
        if missing:
            print(f"[WARN] {len(missing)} codes not found in {concept_table}; "
                  f"ignoring. Example: {missing[:5]}")
        event_ints = [int(x) for x in lookup["concept_code_int"].dropna().astype(int).tolist()]
    return fetch_demi_subgraph_by_ints(
        db_path, event_ints,
        edge_table=edge_table, concept_table=concept_table,
    )


def fetch_demi_subgraph_by_ints(
    db_path: str,
    event_ints: List[int],
    edge_table: str = EDGE_TABLE,
    concept_table: str = CONCEPT_TABLE,
) -> pd.DataFrame:
    if not event_ints:
        raise ValueError("event_ints cannot be empty.")
    event_ints = sorted(set(int(e) for e in event_ints))
    if len(event_ints) * 2 > SQLITE_PARAM_LIMIT:
        raise ValueError(
            f"Two-sided query needs {len(event_ints) * 2} parameters for "
            f"{len(event_ints)} events, exceeding safe SQLite limit "
            f"({SQLITE_PARAM_LIMIT}). Use _fetch_subgraph_by_targets() instead."
        )
    uri   = f"file:{db_path}?mode=ro"
    ph    = ",".join(["?"] * len(event_ints))
    query = f"""
        SELECT
            e.*,
            tcn.concept_code AS target_concept_code,
            ccn.concept_code AS concept_code_str
        FROM {edge_table} e
        LEFT JOIN {concept_table} tcn
            ON e.target_concept_code_int = tcn.concept_code_int
        LEFT JOIN {concept_table} ccn
            ON e.concept_code_int = ccn.concept_code_int
        WHERE e.target_concept_code_int IN ({ph})
          AND e.concept_code_int         IN ({ph})
    """
    try:
        with sqlite3.connect(uri, uri=True) as conn:
            df = pd.read_sql_query(query, conn, params=event_ints + event_ints)
    except sqlite3.Error as e:
        raise RuntimeError(f"[fetch_demi_subgraph_by_ints] DB error: {e}") from e
    if df.empty:
        raise RuntimeError(
            f"[fetch_demi_subgraph_by_ints] No edges found for "
            f"{len(event_ints)} event IDs."
        )
    print(f"[FETCH] {len(df):,} edges | {len(event_ints)} events | two-sided filter.")
    return df


def fetch_global_temporal_order(
    db_or_conn: Union[str, "sqlite3.Connection"],
    event_ints: Iterable[int],
    *,
    temporal_order_table: str = TEMPORAL_ORDER_TABLE,
    strict: bool = True,
) -> pd.Series:
    """Read indexed, global temporal-order scores for the requested concepts."""
    events = sorted({int(e) for e in event_ints})
    if not events:
        return pd.Series(dtype=float, name="temporal_order")

    table = _validated_sql_columns([temporal_order_table])[0]
    owns_connection = not isinstance(db_or_conn, sqlite3.Connection)
    conn = (
        sqlite3.connect(_sqlite_readonly_uri(str(db_or_conn)), uri=True)
        if owns_connection else db_or_conn
    )
    frames: List[pd.DataFrame] = []
    try:
        for event_chunk in _chunks(events, SQLITE_PARAM_LIMIT):
            marks = ",".join(["?"] * len(event_chunk))
            query = f"""
                SELECT concept_code_int, temporal_order
                FROM {table}
                WHERE concept_code_int IN ({marks})
            """
            frames.append(
                pd.read_sql_query(query, conn, params=list(event_chunk))
            )
    finally:
        if owns_connection:
            conn.close()

    frame = pd.concat(frames, ignore_index=True, copy=False) if frames else pd.DataFrame()
    if frame.empty:
        if strict:
            raise MissingGlobalTemporalOrderError(
                f"No requested concepts were found in {temporal_order_table}."
            )
        return pd.Series(dtype=float, name="temporal_order")

    scores = _coerce_global_temporal_scores(frame)

    missing = sorted(set(events) - set(int(x) for x in scores.index))
    if missing and strict:
        raise MissingGlobalTemporalOrderError(
            f"Global temporal-order table {temporal_order_table} is missing "
            f"{len(missing)} requested concept(s). Examples: {missing[:10]}"
        )
    return scores.astype(float)


def fetch_demi_subgraph_rectangular_chunked(
    conn: "sqlite3.Connection",
    target_ints: Iterable[int],
    concept_ints: Iterable[int],
    *,
    edge_table: str = EDGE_TABLE,
    concept_table: str = CONCEPT_TABLE,
    columns: Optional[Iterable[str]] = None,
    chunk_size: Optional[int] = None,
    include_names: bool = False,
) -> pd.DataFrame:
    """Fetch a rectangular edge subset in disjoint SQLite parameter blocks."""
    targets = sorted({int(e) for e in target_ints})
    concepts = sorted({int(e) for e in concept_ints})
    if not targets or not concepts:
        return pd.DataFrame()
    if chunk_size is None:
        chunk_size = max(1, SQLITE_PARAM_LIMIT // 2)
    chunk_size = max(1, min(int(chunk_size), SQLITE_PARAM_LIMIT // 2))

    if columns is None:
        select_expr = "e.*"
    else:
        selected_columns = _validated_sql_columns(columns)
        required_ids = ["target_concept_code_int", "concept_code_int"]
        for required in reversed(required_ids):
            if required not in selected_columns:
                selected_columns.insert(0, required)
        select_expr = ", ".join(f"e.{column}" for column in selected_columns)

    target_chunks = list(_chunks(targets, chunk_size))
    concept_chunks = list(_chunks(concepts, chunk_size))
    frames: List[pd.DataFrame] = []
    for target_chunk in target_chunks:
        target_marks = ",".join(["?"] * len(target_chunk))
        for concept_chunk in concept_chunks:
            concept_marks = ",".join(["?"] * len(concept_chunk))
            if include_names:
                query = f"""
                    SELECT {select_expr},
                        tcn.concept_code AS target_concept_code,
                        ccn.concept_code AS concept_code_str
                    FROM {edge_table} e
                    LEFT JOIN {concept_table} tcn
                        ON e.target_concept_code_int = tcn.concept_code_int
                    LEFT JOIN {concept_table} ccn
                        ON e.concept_code_int = ccn.concept_code_int
                    WHERE e.target_concept_code_int IN ({target_marks})
                      AND e.concept_code_int IN ({concept_marks})
                """
            else:
                query = f"""
                    SELECT {select_expr}
                    FROM {edge_table} e
                    WHERE e.target_concept_code_int IN ({target_marks})
                      AND e.concept_code_int IN ({concept_marks})
                """
            block = pd.read_sql_query(
                query,
                conn,
                params=list(target_chunk) + list(concept_chunk),
            )
            if not block.empty:
                # Parameter blocks are disjoint, so duplicates cannot occur
                # across blocks. Preserve the legacy exact-row de-duplication
                # within each block without copying the concatenated result.
                frames.append(block.drop_duplicates())

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, copy=False)


def fetch_demi_subgraph_two_sided_chunked(
    conn: "sqlite3.Connection",
    event_ints: List[int],
    edge_table: str = EDGE_TABLE,
    concept_table: str = CONCEPT_TABLE,
    chunk_size: Optional[int] = None,
    include_names: bool = False,
) -> pd.DataFrame:
    return fetch_demi_subgraph_rectangular_chunked(
        conn,
        event_ints,
        event_ints,
        edge_table=edge_table,
        concept_table=concept_table,
        chunk_size=chunk_size,
        include_names=include_names,
    )


# =============================================================================
# Calibration
# =============================================================================

DEMI_V23_CALIBRATION_TABLE_COLUMNS = [
    "target_id", "sample_type", "prior",
    "OR_max", "OR_min", "UCL_prob", "LCL_prob",
    "score_p01", "score_median", "score_p99",
    "n_selected", "n_target", "N_target_total",
]
DEMI_CALIBRATION_TABLE_PATH = os.getenv("DEMI_CALIBRATION_TABLE_PATH", "")
CALIBRATION_TABLE = os.getenv("DEMI_CALIBRATION_TABLE", "demi_calibration_table_optimized")


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        if pd.isna(x):
            return default
        return float(x)
    except Exception:
        return default


def _read_calibration_table_obj(table: Union[str, pd.DataFrame]) -> pd.DataFrame:
    if isinstance(table, pd.DataFrame):
        df = table.copy()
    else:
        path = str(table)
        if path.lower().endswith((".xlsx", ".xls")):
            df = pd.read_excel(path, sheet_name=0)
        else:
            df = pd.read_csv(path)
    if "target_id" not in df.columns and "concept_code_int" in df.columns:
        df = df.rename(columns={"concept_code_int": "target_id"})
    if "N_target_total" not in df.columns and "N_total" in df.columns:
        df = df.rename(columns={"N_total": "N_target_total"})
    if "target_id" in df.columns:
        df = df[df["target_id"].notna()].copy()
        df = df[~df["target_id"].astype(str).str.startswith("Instructions:", na=False)].copy()
    return df


def read_calibration(
    target_id: Any,
    table_path: Optional[Union[str, os.PathLike, pd.DataFrame]] = None,
    *,
    prior_scale: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Read optional score anchors. SQLite v6 stores prior odds."""
    if table_path is None or (isinstance(table_path, str) and not table_path):
        table_path = DEMI_CALIBRATION_TABLE_PATH
    if table_path is None or (isinstance(table_path, str) and not table_path):
        return None
    is_sqlite = False
    if isinstance(table_path, (str, os.PathLike)):
        if not os.path.exists(table_path):
            return None
        is_sqlite = _is_sqlite_db_path(str(table_path))
    scale = prior_scale or ("odds" if is_sqlite else "probability")
    if scale not in {"odds", "probability"}:
        raise ValueError("Calibration prior_scale must be 'odds' or 'probability'.")
    if is_sqlite:
        table = _validated_sql_columns([CALIBRATION_TABLE])[0]
        conn = sqlite3.connect(_sqlite_readonly_uri(str(table_path)), uri=True)
        try:
            frame = pd.read_sql_query(
                f"SELECT * FROM {table} WHERE concept_code_int = ?", conn, params=[target_id],
            )
        finally:
            conn.close()
        tbl = _read_calibration_table_obj(frame)
    else:
        tbl = _read_calibration_table_obj(table_path)
    missing = [c for c in DEMI_V23_CALIBRATION_TABLE_COLUMNS if c not in tbl.columns]
    if missing:
        return None
    target_str = str(target_id)
    row = tbl[tbl["target_id"].astype(str) == target_str]
    if row.empty:
        try:
            target_int  = int(target_id)
            numeric_ids = pd.to_numeric(tbl["target_id"], errors="coerce").astype("Int64")
            row = tbl[numeric_ids == target_int]
        except Exception:
            pass
    if row.empty:
        return None
    out: Dict[str, Any] = {}
    r = row.iloc[0]
    for c in DEMI_V23_CALIBRATION_TABLE_COLUMNS:
        out[c] = r[c]
    out["target_id"]   = str(out["target_id"])
    out["sample_type"] = str(out["sample_type"])
    for c in [
        "prior", "OR_max", "OR_min", "UCL_prob", "LCL_prob",
        "score_p01", "score_median", "score_p99",
    ]:
        out[c] = float(out[c])
    odds_or_probability = out["prior"]
    if not np.isfinite(odds_or_probability) or odds_or_probability < 0.0:
        raise ValueError("Calibration prior must be finite and nonnegative.")
    if scale == "odds":
        out["prior_odds_db"] = odds_or_probability
        out["prior"] = odds_or_probability / (1.0 + odds_or_probability)
    elif odds_or_probability > 1.0:
        raise ValueError("Calibration prior probability exceeds 1.")
    for c in ["n_selected", "n_target", "N_target_total"]:
        out[c] = int(float(out[c]))
    return out


def three_anchor_transform(score: float, cal: Dict[str, Any]) -> float:
    lcl          = float(cal["LCL_prob"])
    ucl          = float(cal["UCL_prob"])
    prior        = float(cal["prior"])
    score_p01    = float(cal["score_p01"])
    score_median = float(cal["score_median"])
    score_p99    = float(cal["score_p99"])
    score = max(score_p01, min(score_p99, float(score)))
    if score <= score_median:
        if score_median == score_p01:
            return prior
        t = (score - score_p01) / (score_median - score_p01)
        return float(lcl + t * (prior - lcl))
    if score_p99 == score_median:
        return prior
    t = (score - score_median) / (score_p99 - score_median)
    return float(prior + t * (ucl - prior))


# =============================================================================
# Shared helpers
# =============================================================================

def _row_to_abcd(row: Union[pd.Series, Dict[str, Any]]) -> Tuple[float, float, float, float]:
    a = _safe_float(row.get("n_code_target", row.get("a", 0.0)))
    b = _safe_float(row.get("n_code_no_target", row.get("b", 0.0)))
    if "n_target_no_code" in row:
        c = _safe_float(row.get("n_target_no_code", 0.0))
    elif "c" in row:
        c = _safe_float(row.get("c", 0.0))
    else:
        c = max(_safe_float(row.get("n_target", 0.0)) - a, 0.0)
    if "n_no_code_no_target" in row:
        d = _safe_float(row.get("n_no_code_no_target", 0.0))
    elif "d" in row:
        d = _safe_float(row.get("d", 0.0))
    else:
        d = max(_safe_float(row.get("n_no_target", 0.0)) - b, 0.0)
    return a, b, c, d


# =============================================================================
# Phi-to-log-OR conversion
# =============================================================================

def _phi_coefficient(a: float, b: float, c: float, d: float) -> float:
    """
    Phi (Matthews) correlation for a 2x2 table.
        phi = (a*d - b*c) / sqrt[(a+b)(c+d)(a+c)(b+d)]
    Returns 0.0 when any marginal is zero. Clipped to [-1, 1].
    """
    denom = _math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if denom == 0.0:
        return 0.0
    return float(np.clip((a * d - b * c) / denom, -1.0, 1.0))


def _phi_to_log_or(phi: float, n1: float, n2: float) -> float:
    """
    Convert a phi coefficient to a log odds ratio using the corrected
    logistic-scale formula that accounts for unequal group sizes.

    Formula:
        h       = n1 / (n1 + n2)          [exposed proportion]
        d       = phi / sqrt[ h*(1-h)*(1-phi^2) ]   [Cohen's d, unequal N]
        log OR  = d * pi/sqrt(3)           [logistic scale, Borenstein 2009]

    Combining:
        log OR = phi * (pi/sqrt(3)) / sqrt[ h*(1-h)*(1-phi^2) ]

    When n1 = n2 (h = 0.5):
        log OR = phi * 2*(pi/sqrt(3)) / sqrt(1 - phi^2)

    Returns 0.0 when h = 0 or h = 1 (degenerate split) or phi^2 >= 1.
    """
    n1 = float(n1)
    n2 = float(n2)
    N  = n1 + n2
    if N <= 0.0:
        return 0.0
    h = n1 / N
    if h <= 0.0 or h >= 1.0:
        return 0.0
    phi = float(np.clip(phi, -0.9999, 0.9999))
    denom = _math.sqrt(h * (1.0 - h) * (1.0 - phi ** 2))
    if denom < 1e-12:
        return 0.0
    return float(phi * _PI_OVER_SQRT3 / denom)


def _phi_from_edge_row(row: Union[pd.Series, Dict[str, Any]]) -> float:
    for column in ("_db_phi",) + DB_PHI_COLUMNS:
        if column in row:
            value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
            if pd.notna(value) and np.isfinite(float(value)) and abs(float(value)) <= 1.0:
                return float(value)
    if DB_EFFECTS_ONLY:
        target_int = row.get("target_concept_code_int", "unknown")
        concept_int = row.get("concept_code_int", "unknown")
        raise ValueError(
            "DB-only effect mode found a pairwise edge without a finite stored "
            f"phi value: target_concept_code_int={target_int}, "
            f"concept_code_int={concept_int}. Count-derived phi is disabled."
        )
    a, b, c, d = _row_to_abcd(row)
    return _phi_coefficient(a, b, c, d)


# =============================================================================
# T(Z=0): total log OR for measured code absence
# =============================================================================

def _compute_T0(a: float, b: float, c: float, d: float) -> float:
    """
    Total log OR for Z=0 (code absent vs prior).

        T(Z=0) = log[ P(Y=1|Z=0) / P(Y=0|Z=0) ] - log[ prior odds ]
               = log[ c/(a+c) / d/(b+d) ]
               = log(c * (b+d)) - log(d * (a+c))

    For a risk factor (T(Z=1) > 0):  T(Z=0) < 0  (absence reduces risk)
    For a protective factor (T(Z=1) < 0): T(Z=0) > 0 (absence increases risk)

    Returns 0.0 when degenerate (c=0, d=0, a+c=0, or b+d=0).
    """
    c = float(c); d = float(d)
    ac = float(a) + c;  bd = float(b) + d
    if c <= 0 or d <= 0 or ac <= 0 or bd <= 0:
        return 0.0
    return float(_math.log(c * bd) - _math.log(d * ac))


# =============================================================================
# OR formula. Large zero-cell edges use phi-based OR. Small zero-cell edges
# retain their source OR/direction for audit; small scoring uses phi votes.
# =============================================================================

def _v23_log_or_value_and_direction(
    a: float,
    b: float,
    c: float,
    d: float,
    *,
    small_threshold: int = SMALL_THRESHOLD,
    sample_type: Optional[str] = None,
) -> Tuple[Optional[float], int]:
    """
    DEMI v23 log-OR formula.

    This is the authoritative internal implementation.  It returns log-OR
    directly so an extreme but finite phi-derived value never needs to pass
    through ``exp(log_or)`` and back through ``log(OR)``.

    Large samples use the phi-based formula whenever any cell is zero:

        log OR = _phi_to_log_or( phi(a,b,c,d), n1=a+b, n2=c+d )

    Small samples use zero-cell edge calculations only to set direction. They
    do not use the edge OR magnitude in count-score calculations.

    Degenerate exclusions:
        a+b = 0  (no exposed patients)
        a+c = 0  (no outcome-positive patients)
        b+d = 0  (no outcome-negative patients)
        c+d = 0  (no unexposed patients)
    Note: d=0 is no longer excluded. Large samples compute its OR via phi;
    small samples retain only its direction.

    All-positive cells use the run-level sample_type when it is provided.
    In DEMI v23 runs, sample_type is based on total target-positive cases,
    not on feature-specific a+b or a+c counts.
    """
    a = int(a); b = int(b); c = int(c); d = int(d)

    # Degenerate marginal exclusions
    if a + b == 0 or a + c == 0 or b + d == 0 or c + d == 0:
        return None, 0

    # Direction
    if a == 0:
        direction = -1
    elif b == 0 or c == 0:
        direction = +1
    else:
        direction = +1 if (a * d) > (b * c) else (-1 if (a * d) < (b * c) else 0)

    if sample_type is None:
        # Backward-compatible direct-call behavior when no run-level sample_type
        # is available. The main DEMI path passes sample_type explicitly below.
        use_small_count_formula = (a + c < small_threshold)
    else:
        use_small_count_formula = (str(sample_type).lower() == "small")

    # Any zero cell is an edge case.
    if a == 0 or b == 0 or c == 0 or d == 0:
        # Small samples use only edge direction, not edge OR magnitude.
        if use_small_count_formula:
            return None, direction
        phi_val = _phi_coefficient(float(a), float(b), float(c), float(d))
        log_or  = _phi_to_log_or(phi_val, n1=float(a + b), n2=float(c + d))
        if not _math.isfinite(log_or):
            return None, 0
        return float(log_or), direction

    # All cells positive.
    if use_small_count_formula:
        raw_or = (a * d) / (b * c)
        or1    = float(a + b) / c
        or2    = float(a + c) / b
        value  = max(or1, or2) if raw_or >= 1.0 else min(or1, or2)
        return float(_math.log(value)), direction
    return float(
        _math.log(float(a)) + _math.log(float(d))
        - _math.log(float(b)) - _math.log(float(c))
    ), direction


def v23_or_value_and_direction(
    a: float,
    b: float,
    c: float,
    d: float,
    *,
    small_threshold: int = SMALL_THRESHOLD,
    sample_type: Optional[str] = None,
) -> Tuple[Optional[float], int]:
    """
    Return the DEMI v23 OR and direction.

    The underlying log-OR is retained without truncation by the internal
    calculation.  Only this OR-scale compatibility value is clipped to the
    largest or smallest positive finite float when exponentiation would
    otherwise overflow or underflow.
    """
    log_or, direction = _v23_log_or_value_and_direction(
        a,
        b,
        c,
        d,
        small_threshold=small_threshold,
        sample_type=sample_type,
    )
    if log_or is None:
        return None, direction
    return _finite_or_from_log_or(log_or), direction


# Public wrappers
def v23_or_large(a: float, b: float, c: float, d: float) -> Tuple[Optional[float], int]:
    return v23_or_value_and_direction(a, b, c, d, sample_type="large")

def v23_or_small(a: float, b: float, c: float, d: float) -> Tuple[Optional[float], int]:
    return v23_or_value_and_direction(a, b, c, d, sample_type="small")

def abs_log_or(v: Optional[float]) -> Optional[float]:
    return abs(_math.log(v)) if (v is not None and v > 0) else None


def compute_or_v23_scalar(
    n_exposed_outcome: float,
    n_exposed_no_outcome: float,
    n_unexposed_outcome: float,
    n_unexposed_no_outcome: float,
    *,
    sample_type: Optional[str] = None,
) -> float:
    value, _ = v23_or_value_and_direction(
        n_exposed_outcome, n_exposed_no_outcome,
        n_unexposed_outcome, n_unexposed_no_outcome,
        sample_type=sample_type,
    )
    return float(value) if value is not None and value > 0 else np.nan


def compute_or_vectorized(
    outcome_edges_df: pd.DataFrame,
    *,
    sample_type: Optional[str] = None,
) -> np.ndarray:
    values: List[float] = []
    for _, row in outcome_edges_df.iterrows():
        a, b, c, d = _row_to_abcd(row)
        values.append(compute_or_v23_scalar(a, b, c, d, sample_type=sample_type))
    return np.asarray(values, dtype=float)


def _first_finite_numeric(
    row: Union[pd.Series, Dict[str, Any]],
    columns: Iterable[str],
) -> Tuple[Optional[float], Optional[str]]:
    """Return the first finite numeric value and its source column."""
    for column in columns:
        if column not in row:
            continue
        value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
        if pd.notna(value) and np.isfinite(float(value)):
            return float(value), str(column)
    return None, None


def _numeric_values_close(left: float, right: float, tolerance: float) -> bool:
    """Scale-aware comparison for redundant stored DB effect fields."""
    a = float(left)
    b = float(right)
    return abs(a - b) <= float(tolerance) * max(1.0, abs(a), abs(b))


def _parse_db_direction(value: Any) -> Optional[int]:
    """Return a valid stored direction encoding, otherwise ``None``."""
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        text = value.strip().casefold()
        if not text:
            return None
        labels = {
            "risk": 1, "positive": 1, "positive_direction": 1, "+": 1, "+1": 1,
            "protective": -1, "negative": -1, "negative_direction": -1, "-": -1, "-1": -1,
            "neutral": 0, "none": 0, "0": 0,
        }
        if text in labels:
            return labels[text]
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    for allowed in (-1, 0, 1):
        if number == float(allowed):
            return int(allowed)
    return None


def _row_sample_type(
    row: Union[pd.Series, Dict[str, Any]],
    sample_type: Optional[str],
) -> str:
    if sample_type is not None:
        normalized = str(sample_type).strip().lower()
        if normalized not in {"small", "large"}:
            raise ValueError(f"Invalid sample_type: {sample_type!r}")
        return normalized
    n_target = pd.to_numeric(pd.Series([row.get("n_target")]), errors="coerce").iloc[0]
    if pd.isna(n_target):
        a, _, c, _ = _row_to_abcd(row)
        n_target = a + c
    return "small" if int(n_target or 0) < SMALL_THRESHOLD else "large"


def prepare_db_direct_effects(
    df_in: pd.DataFrame,
    *,
    sample_type: Optional[str] = None,
    strict: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Resolve every documented DB effect field independently.

    For each of ``total_effects``, ``total_effects_log``,
    ``total_effects_abs``, ``phi``, ``phi_abs``, ``phi_rank``, and
    ``direction``:

    1. retain the finite, valid stored value exactly and label it
       ``db_direct``;
    2. otherwise calculate that value from the row's 2x2 counts and label it
       ``count_fallback``.

    ``phi_rank`` has no single-row 2x2 formula. Its fallback is SQL-RANK-style
    ranking of count-derived ``abs(phi)`` within each target. Redundant stored
    values are audited for disagreement but are not silently overwritten.
    """
    if not isinstance(df_in, pd.DataFrame):
        raise TypeError("prepare_db_direct_effects requires a pandas DataFrame")
    out = df_in.copy()
    if out.empty:
        for column in (
            "_db_total_or", "_db_total_log_or", "_db_total_abs_log",
            "_db_total_or_stored", "_db_total_abs_log_stored",
            "_db_total_effect_raw",
            "_db_total_log_or_unoriented", "_db_total_effect_raw_scale",
            "_db_total_effect_was_reoriented",
            "_db_total_effect_orientation_source",
            "_db_phi", "_db_phi_abs", "_db_phi_rank",
            "_db_phi_abs_stored", "_db_phi_rank_stored", "_db_direction",
            "_db_total_effects_source", "_db_total_effects_log_source",
            "_db_total_effects_abs_source", "_db_phi_source",
            "_db_phi_abs_source", "_db_phi_rank_source",
            "_db_direction_source", "_db_total_effect_source",
            "_db_effect_source", "_db_total_effect_column",
            "_db_phi_column", "_db_phi_abs_column", "_db_phi_rank_column",
            "_db_effect_mode", "_db_direction_disagreement",
            "_db_validation_issue_count", "_db_validation_issues",
        ):
            out[column] = pd.Series(dtype=object)
        return out

    strict = DB_DIRECT_STRICT_EFFECTS if strict is None else bool(strict)
    tolerance = float(DB_DIRECT_VALIDATION_TOLERANCE)
    resolved_rows: List[Dict[str, Any]] = []
    validation_errors: List[str] = []

    for row_index, row in out.iterrows():
        row_type = _row_sample_type(row, sample_type)
        a, b, c, d = _row_to_abcd(row)
        count_total_log_or, count_direction = _v23_log_or_value_and_direction(
            a, b, c, d, sample_type=row_type
        )
        if count_total_log_or is not None and not np.isfinite(count_total_log_or):
            count_total_log_or = None
        count_total_or = (
            _finite_or_from_log_or(count_total_log_or)
            if count_total_log_or is not None else None
        )
        count_total_abs = (
            abs(float(count_total_log_or))
            if count_total_log_or is not None else None
        )
        count_phi = _phi_coefficient(a, b, c, d)
        if not np.isfinite(count_phi):
            count_phi = None
        count_phi_abs = abs(float(count_phi)) if count_phi is not None else None

        db_log_or, db_log_or_column = _first_finite_numeric(
            row, DB_TOTAL_EFFECT_LOG_COLUMNS
        )
        db_or, db_or_column = _first_finite_numeric(
            row, DB_TOTAL_EFFECT_OR_COLUMNS
        )
        db_abs_log_or, db_abs_log_or_column = _first_finite_numeric(
            row, DB_TOTAL_EFFECT_ABS_LOG_COLUMNS
        )
        db_phi, db_phi_column = _first_finite_numeric(row, DB_PHI_COLUMNS)
        db_phi_abs, db_phi_abs_column = _first_finite_numeric(row, DB_PHI_ABS_COLUMNS)
        db_phi_rank, db_phi_rank_column = _first_finite_numeric(row, DB_PHI_RANK_COLUMNS)
        db_direction = next(
            (
                _parse_db_direction(row.get(column))
                for column in DB_DIRECTION_COLUMNS
                if column in row and _parse_db_direction(row.get(column)) is not None
            ),
            None,
        )
        row_issues: List[str] = []
        if db_or is not None and db_or <= 0.0:
            row_issues.append(
                f"stored total_effects={db_or} must be a positive OR"
            )
            db_or = None
        if db_abs_log_or is not None and db_abs_log_or < 0.0:
            row_issues.append(
                f"stored total_effects_abs={db_abs_log_or} must be nonnegative"
            )
            db_abs_log_or = None
        elif db_abs_log_or is not None:
            db_abs_log_or = abs(float(db_abs_log_or))
        if db_phi is not None and abs(db_phi) > 1.0:
            row_issues.append(f"stored phi={db_phi} is outside [-1, 1]")
            db_phi = None
        if db_phi_abs is not None and (
            db_phi_abs < 0.0 or db_phi_abs > 1.0
        ):
            row_issues.append(f"stored phi_abs={db_phi_abs} is outside [0, 1]")
            db_phi_abs = None
        elif db_phi_abs is not None:
            db_phi_abs = abs(float(db_phi_abs))
        if db_phi_rank is not None and db_phi_rank <= 0.0:
            row_issues.append(f"stored phi_rank={db_phi_rank} must be positive")
            db_phi_rank = None

        raw_direction_present = any(
            column in row and row.get(column) is not None and not pd.isna(row.get(column))
            for column in DB_DIRECTION_COLUMNS
        )
        if raw_direction_present and db_direction is None:
            row_issues.append(
                "stored direction is not one of the valid values -1, 0, or 1"
            )

        if db_log_or is not None and db_or is not None:
            log_from_or = float(_math.log(db_or))
            if not _numeric_values_close(db_log_or, log_from_or, tolerance):
                row_issues.append(
                    f"stored total_effects_log={db_log_or} conflicts "
                    f"with log(total_effects)={log_from_or}"
                )
        if db_abs_log_or is not None:
            signed_for_abs = (
                db_log_or
                if db_log_or is not None
                else (float(_math.log(db_or)) if db_or is not None else None)
            )
            if signed_for_abs is not None and not _numeric_values_close(
                db_abs_log_or, abs(float(signed_for_abs)), tolerance
            ):
                row_issues.append(
                    f"stored total_effects_abs={db_abs_log_or} "
                    f"conflicts with abs(stored log OR)={abs(float(signed_for_abs))}"
                )

        stored_log_direction = (
            1 if db_log_or is not None and db_log_or > tolerance
            else -1 if db_log_or is not None and db_log_or < -tolerance
            else 0
        )
        direction_disagreement = bool(
            db_direction is not None
            and db_log_or is not None
            and int(db_direction) != int(stored_log_direction)
        )
        if direction_disagreement:
            row_issues.append(
                f"stored direction={db_direction} conflicts with "
                f"stored total-effect log direction={stored_log_direction}"
            )

        if db_phi_abs is not None and db_phi is not None:
            if not _numeric_values_close(
                float(db_phi_abs), abs(float(db_phi)), tolerance
            ):
                row_issues.append(
                    f"stored phi_abs={db_phi_abs} conflicts with "
                    f"abs(stored phi)={abs(float(db_phi))}"
                )

        total_or_value = float(db_or) if db_or is not None else count_total_or
        total_log_or_value = (
            float(db_log_or) if db_log_or is not None else count_total_log_or
        )
        total_abs_value = (
            float(db_abs_log_or) if db_abs_log_or is not None else count_total_abs
        )
        phi_value = float(db_phi) if db_phi is not None else count_phi
        phi_abs_value = (
            float(db_phi_abs) if db_phi_abs is not None else count_phi_abs
        )
        direction_value = (
            int(db_direction) if db_direction is not None else int(count_direction or 0)
        )

        total_or_source = "db_direct" if db_or is not None else "count_fallback"
        total_log_source = "db_direct" if db_log_or is not None else "count_fallback"
        total_abs_source = "db_direct" if db_abs_log_or is not None else "count_fallback"
        phi_source = "db_direct" if db_phi is not None else "count_fallback"
        phi_abs_source = "db_direct" if db_phi_abs is not None else "count_fallback"
        direction_source = "db_direct" if db_direction is not None else "count_fallback"

        for issue in row_issues:
            validation_errors.append(f"row {row_index}: {issue}")

        resolved_rows.append({
            "_db_total_or": total_or_value,
            "_db_total_log_or": total_log_or_value,
            "_db_total_abs_log": total_abs_value,
            "_db_total_or_stored": db_or,
            "_db_total_abs_log_stored": db_abs_log_or,
            "_db_total_effect_raw": total_log_or_value,
            "_db_total_log_or_unoriented": total_log_or_value,
            "_db_total_effect_raw_scale": (
                "log_or_db" if total_log_source == "db_direct"
                else "log_or_counts_fallback"
            ),
            "_db_total_effect_was_reoriented": False,
            "_db_total_effect_orientation_source": direction_source,
            "_db_phi": phi_value,
            "_db_phi_abs": phi_abs_value,
            "_db_phi_abs_stored": db_phi_abs,
            "_db_phi_rank_stored": db_phi_rank,
            "_db_count_phi_abs": count_phi_abs,
            "_db_direction": int(direction_value),
            "_db_total_effects_source": total_or_source,
            "_db_total_effects_log_source": total_log_source,
            "_db_total_effects_abs_source": total_abs_source,
            "_db_total_effect_source": total_log_source,
            "_db_phi_source": phi_source,
            "_db_phi_abs_source": phi_abs_source,
            "_db_direction_source": direction_source,
            "_db_total_effect_column": db_log_or_column,
            "_db_phi_column": db_phi_column,
            "_db_phi_abs_column": db_phi_abs_column,
            "_db_phi_rank_column": db_phi_rank_column,
            "_db_effect_mode": "db_direct_with_per_value_count_fallback",
            "_db_direction_disagreement": direction_disagreement,
            "_db_validation_issue_count": len(row_issues),
            "_db_validation_issues": "; ".join(row_issues),
        })

    if validation_errors and strict:
        preview = "; ".join(validation_errors[:10])
        suffix = "" if len(validation_errors) <= 10 else f"; plus {len(validation_errors) - 10} more"
        raise ValueError(
            "DB-direct effect validation failed for "
            f"{len(validation_errors)} value(s): {preview}{suffix}"
        )

    resolved = pd.DataFrame(resolved_rows, index=out.index)
    for column in resolved.columns:
        out[column] = resolved[column]

    count_rank_input = pd.to_numeric(out["_db_count_phi_abs"], errors="coerce")
    if "target_concept_code_int" in out.columns:
        count_phi_rank = count_rank_input.groupby(
            out["target_concept_code_int"], dropna=False
        ).rank(method="min", ascending=False)
    else:
        count_phi_rank = count_rank_input.rank(method="min", ascending=False)
    stored_phi_rank = pd.to_numeric(out["_db_phi_rank_stored"], errors="coerce")
    use_stored_rank = stored_phi_rank.notna() & np.isfinite(
        stored_phi_rank.to_numpy(dtype=float)
    ) & stored_phi_rank.gt(0)
    out["_db_phi_rank"] = stored_phi_rank.where(use_stored_rank, count_phi_rank)
    out["_db_phi_rank_source"] = np.where(
        use_stored_rank, "db_direct", "count_fallback"
    )

    source_columns = [
        "_db_total_effects_source", "_db_total_effects_log_source",
        "_db_total_effects_abs_source", "_db_phi_source",
        "_db_phi_abs_source", "_db_phi_rank_source", "_db_direction_source",
    ]
    direct_count = out[source_columns].eq("db_direct").sum(axis=1)
    fallback_count = out[source_columns].eq("count_fallback").sum(axis=1)
    out["_db_effect_source"] = np.where(
        direct_count.eq(len(source_columns)),
        "db_direct",
        np.where(fallback_count.eq(len(source_columns)), "count_fallback", "mixed"),
    )
    return out.drop(columns=["_db_count_phi_abs"])


def build_feature_records(
    ft: pd.DataFrame,
    *,
    sample_type: Optional[str] = None,
) -> pd.DataFrame:
    """Build count-derived records keyed directly by ``predictor_int``."""
    if DB_EFFECTS_ONLY:
        raise RuntimeError(
            "build_feature_records derives effects from 2x2 counts and is "
            "disabled by DEMI_REQUIRE_DB_EFFECTS_ONLY=1"
        )
    records: List[Dict[str, Any]] = []
    if "predictor_int" not in ft.columns:
        raise KeyError("Feature table must contain predictor_int.")
    for _, row in ft.iterrows():
        if not bool(row.get("upstream", True)):
            continue
        a = int(_safe_float(row.get("a", row.get("n_code_target", 0))))
        b = int(_safe_float(row.get("b", row.get("n_code_no_target", 0))))
        c = int(_safe_float(row.get("c", row.get("n_target_no_code", 0))))
        d = int(_safe_float(row.get("d", row.get("n_no_code_no_target", 0))))
        log_or, dr = _v23_log_or_value_and_direction(
            a, b, c, d, sample_type=sample_type
        )
        ov = _finite_or_from_log_or(log_or) if log_or is not None else None
        predictor_int = row["predictor_int"]
        records.append({
            "predictor_int": predictor_int,
            "a": a, "b": b, "c": c, "d": d,
            "or_val":     ov,
            "direction":  dr,
            "abs_log_or": abs(float(log_or)) if log_or is not None else None,
            "is_edge":    not (a > 0 and b > 0 and c > 0 and d > 0),
        })
    result = pd.DataFrame(records)
    return _add_phi_chi_square(result) if not result.empty else result



def _noisy_or_indirect_weight(
    predictor: int,
    downstream_mediators: List[int],
    outcome: int,
    edge_index: pd.DataFrame,
) -> float:
    """
    Noisy-OR indirect effect weight.

    indirect_weight = 1 - product_j(1 - phi_kj^2 * phi_jY^2)

    where phi_kj = phi(Zk, Mj) and phi_jY = phi(Mj, Y).

    Each factor (1 - phi_kj^2 * phi_jY^2) is the probability that mediator j
    does NOT transmit the effect of Zk to Y.  The product is the probability
    that NO mediator fires; 1 minus that is the indirect weight.

    Returns 0.0 when there are no downstream mediators.
    O(m); no matrix operations required.
    """
    if not downstream_mediators:
        return 0.0

    product = 1.0
    for med in downstream_mediators:
        # phi(Zk, Mj): predictor to mediator
        key_km = (int(med), int(predictor))
        if key_km in edge_index.index:
            phi_kj = _phi_from_edge_row(edge_index.loc[key_km])
        else:
            # Missing predictor-before-mediator entry means no transmission.
            # The reverse temporal row is a different relationship.
            phi_kj = 0.0

        # phi(Mj, Y): mediator to outcome
        key_my = (int(outcome), int(med))
        phi_jY = (_phi_from_edge_row(edge_index.loc[key_my])
                  if key_my in edge_index.index else 0.0)

        term    = 1.0 - phi_kj ** 2 * phi_jY ** 2
        product *= max(0.0, min(1.0, term))

    return 1.0 - product


def _run_noisy_or_direct_effects_reference(
    nodes: List[int],
    temporal_order: List[int],
    outcome: int,
    edge_index: pd.DataFrame,
    total_log_or: pd.Series,
    *,
    zero_threshold: float = NOISY_OR_ZERO_THRESHOLD,
) -> Tuple[pd.Series, pd.Series]:
    """
    Compute D(Z=1) and D(Z=0) using the noisy-OR indirect effect.

        indirect_weight_k = 1 - product_j(1 - phi_kj^2 * phi_jY^2)
        I(Z=1)_k          = T(Z=1)_k * indirect_weight_k
        D(Z=1)_k          = T(Z=1)_k - I(Z=1)_k
        D(Z=0)_k          = T(Z=0)_k + I(Z=1)_k

    Returns (direct_log_or_z1, direct_log_or_z0) as pd.Series indexed by node.
    Numerically stable: O(K^2) phi lookups, no matrix inversion.
    """
    selected_set     = set(nodes)
    pos_by_event     = {ev: i for i, ev in enumerate(temporal_order)}
    direct_log_or_z1 = pd.Series(np.nan, index=nodes, dtype=float)
    direct_log_or_z0 = pd.Series(np.nan, index=nodes, dtype=float)

    for predictor in [n for n in temporal_order if n in selected_set]:
        t_k = float(total_log_or.get(predictor, np.nan))

        if not np.isfinite(t_k) or abs(t_k) <= zero_threshold:
            direct_log_or_z1.loc[predictor] = 0.0
            direct_log_or_z0.loc[predictor] = 0.0
            continue

        pos_k      = pos_by_event.get(predictor, -1)
        downstream = [
            int(ev) for ev in temporal_order[pos_k + 1:]
            if int(ev) != int(outcome) and int(ev) in selected_set
        ]

        # Noisy-OR indirect effect
        w  = _noisy_or_indirect_weight(predictor, downstream, outcome, edge_index)
        I1 = t_k * w

        # T(Z=0) from 2x2 table
        key = (int(outcome), int(predictor))
        T0  = _compute_T0(*_row_to_abcd(edge_index.loc[key])) \
              if key in edge_index.index else 0.0

        direct_log_or_z1.loc[predictor] = float(t_k - I1)   # D(Z=1)
        direct_log_or_z0.loc[predictor] = float(T0 + I1)    # D(Z=0)

    return direct_log_or_z1, direct_log_or_z0


def _resolved_phi_array(rows: pd.DataFrame) -> np.ndarray:
    """Vectorized equivalent of ``_phi_from_edge_row`` for edge rows."""
    n_rows = len(rows)
    resolved = np.full(n_rows, np.nan, dtype=float)
    for column in ("_db_phi",) + DB_PHI_COLUMNS:
        if column not in rows.columns:
            continue
        values = pd.to_numeric(rows[column], errors="coerce").to_numpy(dtype=float)
        valid = np.isnan(resolved) & np.isfinite(values) & (np.abs(values) <= 1.0)
        resolved[valid] = values[valid]

    missing = ~np.isfinite(resolved)
    if not missing.any():
        return resolved
    if DB_EFFECTS_ONLY:
        examples = []
        if isinstance(rows.index, pd.MultiIndex):
            examples = [tuple(x) for x in rows.index[missing][:10].tolist()]
        raise ValueError(
            "DB-only effect mode found pairwise edges without finite stored phi. "
            f"Examples: {examples}"
        )

    def _values(primary: str, alias: str) -> np.ndarray:
        if primary in rows.columns:
            series = rows[primary]
        elif alias in rows.columns:
            series = rows[alias]
        else:
            series = pd.Series(0.0, index=rows.index)
        return (
            pd.to_numeric(series, errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
        )

    a = _values("n_code_target", "a")
    b = _values("n_code_no_target", "b")
    if "n_target_no_code" in rows.columns or "c" in rows.columns:
        c = _values("n_target_no_code", "c")
    else:
        n_target = _values("n_target", "n_target")
        c = np.maximum(n_target - a, 0.0)
    if "n_no_code_no_target" in rows.columns or "d" in rows.columns:
        d = _values("n_no_code_no_target", "d")
    else:
        n_no_target = _values("n_no_target", "n_no_target")
        d = np.maximum(n_no_target - b, 0.0)

    denominator = np.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    fallback = np.zeros(n_rows, dtype=float)
    nonzero = denominator != 0.0
    np.divide(a * d - b * c, denominator, out=fallback, where=nonzero)
    fallback = np.clip(fallback, -1.0, 1.0)
    resolved[missing] = fallback[missing]
    return resolved


def _outcome_phi_and_t0_arrays(
    nodes: List[int],
    outcome: int,
    outcome_edge_index: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Resolve phi(M,Y) and T(Z=0) once per selected outcome edge."""
    n_nodes = len(nodes)
    phi_y = np.zeros(n_nodes, dtype=float)
    t0 = np.zeros(n_nodes, dtype=float)
    if n_nodes == 0 or outcome_edge_index.empty:
        return phi_y, t0

    keys = pd.MultiIndex.from_arrays(
        [np.full(n_nodes, int(outcome), dtype=np.int64), np.asarray(nodes, dtype=np.int64)],
        names=["target_concept_code_int", "concept_code_int"],
    )
    present = keys.isin(outcome_edge_index.index)
    if not present.any():
        return phi_y, t0
    present_positions = np.flatnonzero(present)
    present_rows = outcome_edge_index.reindex(keys[present])
    phi_y[present_positions] = _resolved_phi_array(present_rows)

    def _values(primary: str, alias: str) -> np.ndarray:
        if primary in present_rows.columns:
            series = present_rows[primary]
        elif alias in present_rows.columns:
            series = present_rows[alias]
        else:
            series = pd.Series(0.0, index=present_rows.index)
        return (
            pd.to_numeric(series, errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=float)
        )

    a = _values("n_code_target", "a")
    b = _values("n_code_no_target", "b")
    c = _values("n_target_no_code", "c")
    d = _values("n_no_code_no_target", "d")
    ac = a + c
    bd = b + d
    valid = (c > 0.0) & (d > 0.0) & (ac > 0.0) & (bd > 0.0)
    t0_values = np.zeros(len(present_rows), dtype=float)
    t0_values[valid] = (
        np.log(c[valid]) + np.log(bd[valid])
        - np.log(d[valid]) - np.log(ac[valid])
    )
    t0[present_positions] = t0_values
    return phi_y, t0


def _positions_in_selected(ids: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    """Map integer concept IDs to temporal positions; missing IDs map to -1."""
    if len(nodes) == 0:
        return np.full(len(ids), -1, dtype=np.int64)
    sort_order = np.argsort(nodes, kind="mergesort")
    sorted_nodes = nodes[sort_order]
    locations = np.searchsorted(sorted_nodes, ids)
    valid = locations < len(sorted_nodes)
    safe_locations = np.minimum(locations, len(sorted_nodes) - 1)
    valid &= sorted_nodes[safe_locations] == ids
    result = np.full(len(ids), -1, dtype=np.int64)
    result[valid] = sort_order[locations[valid]]
    return result


def _chosen_pairwise_log_terms(
    edge_index: pd.DataFrame,
    node_ids: np.ndarray,
    phi_y: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve only upstream-predictor to downstream-mediator entries."""
    empty_int = np.empty(0, dtype=np.int64)
    empty_float = np.empty(0, dtype=float)
    if edge_index.empty:
        return empty_int, empty_int, empty_float
    if not isinstance(edge_index.index, pd.MultiIndex) or edge_index.index.nlevels < 2:
        raise TypeError("edge_index must use a two-level edge MultiIndex.")

    n_nodes = len(node_ids)
    target_ids = edge_index.index.get_level_values(0).to_numpy(dtype=np.int64)
    concept_ids = edge_index.index.get_level_values(1).to_numpy(dtype=np.int64)
    target_pos = _positions_in_selected(target_ids, node_ids)
    concept_pos = _positions_in_selected(concept_ids, node_ids)
    pair_mask = (
        (target_pos >= 0)
        & (concept_pos >= 0)
        & (target_pos != concept_pos)
    )
    if not pair_mask.any():
        return empty_int, empty_int, empty_float

    row_positions = np.flatnonzero(pair_mask)
    target_pos = target_pos[pair_mask]
    concept_pos = concept_pos[pair_mask]
    upstream = np.minimum(target_pos, concept_pos)
    downstream = np.maximum(target_pos, concept_pos)
    preferred = target_pos > concept_pos
    pair_keys = upstream.astype(np.int64) * np.int64(n_nodes) + downstream

    # Only the predictor-before-mediator orientation is admissible.
    # A reverse-only entry never substitutes for an absent directed row.
    use = preferred

    chosen_rows = row_positions[use]
    chosen_upstream = upstream[use]
    chosen_downstream = downstream[use]
    chosen_keys = pair_keys[use]
    if not len(chosen_rows):
        return empty_int, empty_int, empty_float

    # Stable pair-key ordering reproduces predictor-first, mediator-second
    # traversal and makes both materialized and streamed accumulation
    # deterministic.
    ordering = np.argsort(chosen_keys, kind="mergesort")
    chosen_rows = chosen_rows[ordering]
    chosen_upstream = chosen_upstream[ordering]
    chosen_downstream = chosen_downstream[ordering]
    chosen_keys = chosen_keys[ordering]

    phi_kj = _resolved_phi_array(edge_index.iloc[chosen_rows])
    transmitted = np.clip(
        np.square(phi_kj) * np.square(phi_y[chosen_downstream]),
        0.0,
        1.0,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        log_terms = np.log1p(-transmitted)
    return chosen_keys, chosen_upstream, log_terms


def _run_noisy_or_direct_effects(
    nodes: List[int],
    temporal_order: List[int],
    outcome: int,
    edge_index: pd.DataFrame,
    total_log_or: pd.Series,
    *,
    zero_threshold: float = NOISY_OR_ZERO_THRESHOLD,
    outcome_edge_index: Optional[pd.DataFrame] = None,
) -> Tuple[pd.Series, pd.Series]:
    """Vectorized implementation of the unchanged DEMI v23 noisy-OR formula."""
    requested_nodes = [int(x) for x in nodes]
    selected_set = set(requested_nodes)
    ordered_nodes = [
        int(x) for x in temporal_order
        if int(x) in selected_set and int(x) != int(outcome)
    ]
    node_ids = np.asarray(ordered_nodes, dtype=np.int64)
    n_nodes = len(node_ids)
    result_z1 = np.zeros(n_nodes, dtype=float)
    result_z0 = np.zeros(n_nodes, dtype=float)
    if n_nodes == 0:
        return (
            pd.Series(dtype=float).reindex(requested_nodes),
            pd.Series(dtype=float).reindex(requested_nodes),
        )

    outcome_edges = outcome_edge_index if outcome_edge_index is not None else edge_index
    phi_y, t0 = _outcome_phi_and_t0_arrays(ordered_nodes, outcome, outcome_edges)
    sum_log_no_transmission = np.zeros(n_nodes, dtype=float)

    _, chosen_upstream, log_terms = _chosen_pairwise_log_terms(
        edge_index,
        node_ids,
        phi_y,
    )
    if len(chosen_upstream):
        sum_log_no_transmission = np.bincount(
            chosen_upstream,
            weights=log_terms,
            minlength=n_nodes,
        ).astype(float)

    indirect_weight = -np.expm1(sum_log_no_transmission)
    total = pd.to_numeric(
        total_log_or.reindex(ordered_nodes), errors="coerce"
    ).to_numpy(dtype=float)
    active = np.isfinite(total) & (np.abs(total) > float(zero_threshold))
    indirect = total[active] * indirect_weight[active]
    result_z1[active] = total[active] - indirect
    result_z0[active] = t0[active] + indirect
    return (
        pd.Series(result_z1, index=ordered_nodes, dtype=float).reindex(requested_nodes),
        pd.Series(result_z0, index=ordered_nodes, dtype=float).reindex(requested_nodes),
    )


def _run_noisy_or_direct_effects_streaming(
    db_or_conn: Optional[Union[str, "sqlite3.Connection"]],
    nodes: List[int],
    temporal_order: List[int],
    outcome: int,
    outcome_edge_index: pd.DataFrame,
    total_log_or: pd.Series,
    *,
    edge_table: str = EDGE_TABLE,
    concept_table: str = CONCEPT_TABLE,
    chunk_size: Optional[int] = None,
    zero_threshold: float = NOISY_OR_ZERO_THRESHOLD,
    verbose: bool = False,
    pairwise_block_reader: Optional[Callable[[List[int], List[int]], pd.DataFrame]] = None,
) -> Tuple[pd.Series, pd.Series, Dict[str, Any]]:
    """Compute the exact v23 noisy-OR while retaining only one DB block."""
    requested_nodes = [int(x) for x in nodes]
    selected_set = set(requested_nodes)
    ordered_nodes = [
        int(x) for x in temporal_order
        if int(x) in selected_set and int(x) != int(outcome)
    ]
    node_ids = np.asarray(ordered_nodes, dtype=np.int64)
    n_nodes = len(node_ids)
    max_chunk_size = max(1, SQLITE_PARAM_LIMIT // 2)
    actual_chunk_size = (
        max_chunk_size if chunk_size is None
        else max(1, min(int(chunk_size), max_chunk_size))
    )
    diagnostics: Dict[str, Any] = {
        "pairwise_processing_mode": "streamed_db",
        "pairwise_chunk_size": int(actual_chunk_size),
        "pairwise_chunk_count": 0,
        "pairwise_query_count": 0,
        "pairwise_rows_fetched": 0,
        "pairwise_rows_after_qa": 0,
        "pairwise_directed_edges_indexed": 0,
        "pairwise_pairs_used": 0,
        "pairwise_pairs_without_edge": int(n_nodes * (n_nodes - 1) // 2),
        "pairwise_peak_block_rows": 0,
        "pairwise_degenerate_rows_excluded": 0,
    }
    if n_nodes == 0:
        empty_z1 = pd.Series(dtype=float).reindex(requested_nodes)
        empty_z0 = pd.Series(dtype=float).reindex(requested_nodes)
        return empty_z1, empty_z0, diagnostics

    conn = None
    owns_connection = False
    if pairwise_block_reader is None:
        if db_or_conn is None:
            raise ValueError("Supply a pairwise block reader or SQLite connection.")
        edge_table_name = _validated_sql_columns([edge_table])[0]
        concept_table_name = _validated_sql_columns([concept_table])[0]
        owns_connection = not isinstance(db_or_conn, sqlite3.Connection)
        conn = (
            sqlite3.connect(_sqlite_readonly_uri(str(db_or_conn)), uri=True)
            if owns_connection else db_or_conn
        )

        schema = {row[1] for row in conn.execute(f"PRAGMA table_info({edge_table_name})")}
        pairwise_columns = [
            column for column in NOISY_OR_PAIRWISE_COLUMNS
            if column != "phi" or "phi" in schema
        ]

        def read_sqlite_block(targets: List[int], predictors: List[int]) -> pd.DataFrame:
            return fetch_demi_subgraph_rectangular_chunked(
                conn, targets, predictors, edge_table=edge_table_name,
                concept_table=concept_table_name, columns=pairwise_columns,
                chunk_size=actual_chunk_size, include_names=False,
            )

        pairwise_block_reader = read_sqlite_block

    phi_y, t0 = _outcome_phi_and_t0_arrays(
        ordered_nodes,
        outcome,
        outcome_edge_index,
    )
    sum_log_no_transmission = np.zeros(n_nodes, dtype=float)
    node_chunks = list(_chunks(ordered_nodes, actual_chunk_size))
    diagnostics["pairwise_chunk_count"] = int(len(node_chunks))
    total_queries = len(node_chunks) * (len(node_chunks) + 1) // 2
    progress_interval = max(1, total_queries // 10)

    def _load_contributions(
        target_chunk: List[int],
        concept_chunk: List[int],
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        diagnostics["pairwise_query_count"] += 1
        frame = pairwise_block_reader(target_chunk, concept_chunk)
        n_fetched = int(len(frame))
        diagnostics["pairwise_rows_fetched"] += n_fetched
        diagnostics["pairwise_peak_block_rows"] = max(
            int(diagnostics["pairwise_peak_block_rows"]),
            n_fetched,
        )
        if verbose and (
            diagnostics["pairwise_query_count"] == 1
            or diagnostics["pairwise_query_count"] == total_queries
            or diagnostics["pairwise_query_count"] % progress_interval == 0
        ):
            print(
                "[DEMI v23 STREAM] "
                f"DB block {diagnostics['pairwise_query_count']:,}/"
                f"{total_queries:,} | rows read so far="
                f"{diagnostics['pairwise_rows_fetched']:,}"
            )
        if frame.empty:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=float),
            )

        prepared, preparation_counts = _prepare_demi_dataframe_v23(
            frame,
            report_degenerate=False,
        )
        diagnostics["pairwise_degenerate_rows_excluded"] += int(
            preparation_counts.get("n_degenerate_marginal", 0)
        )
        diagnostics["pairwise_rows_after_qa"] += int(len(prepared))
        if prepared.empty:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=float),
            )
        edge_index = _build_edge_index(prepared)
        diagnostics["pairwise_directed_edges_indexed"] += int(len(edge_index))
        return _chosen_pairwise_log_terms(edge_index, node_ids, phi_y)

    try:
        for upstream_block_index, upstream_chunk in enumerate(node_chunks):
            for downstream_block_index in range(
                upstream_block_index,
                len(node_chunks),
            ):
                downstream_chunk = node_chunks[downstream_block_index]
                # Query only the directed rectangle. A missing edge contributes zero.
                pair_keys, upstream_positions, log_terms = _load_contributions(
                    downstream_chunk, upstream_chunk,
                )

                if len(upstream_positions):
                    # ``add.at`` applies repeated positions in input order. The
                    # ordered chunks and stable pair sort therefore preserve the
                    # reference predictor-first, mediator-second accumulation.
                    np.add.at(
                        sum_log_no_transmission,
                        upstream_positions,
                        log_terms,
                    )
                    diagnostics["pairwise_pairs_used"] += int(len(pair_keys))
    finally:
        if owns_connection and conn is not None:
            conn.close()

    diagnostics["pairwise_pairs_without_edge"] = max(
        int(n_nodes * (n_nodes - 1) // 2)
        - int(diagnostics["pairwise_pairs_used"]),
        0,
    )
    indirect_weight = -np.expm1(sum_log_no_transmission)
    total = pd.to_numeric(
        total_log_or.reindex(ordered_nodes), errors="coerce"
    ).to_numpy(dtype=float)
    result_z1 = np.zeros(n_nodes, dtype=float)
    result_z0 = np.zeros(n_nodes, dtype=float)
    active = np.isfinite(total) & (np.abs(total) > float(zero_threshold))
    indirect = total[active] * indirect_weight[active]
    result_z1[active] = total[active] - indirect
    result_z0[active] = t0[active] + indirect
    return (
        pd.Series(result_z1, index=ordered_nodes, dtype=float).reindex(requested_nodes),
        pd.Series(result_z0, index=ordered_nodes, dtype=float).reindex(requested_nodes),
        diagnostics,
    )


# =============================================================================
# Feature selection
# =============================================================================


def _small_sample_edge_mask(selected_df: pd.DataFrame) -> np.ndarray:
    """Identify zero-cell 2x2 rows using counts before any stored OR value."""
    n = len(selected_df)
    count_column_sets = (
        ("a", "b", "c", "d"),
        (
            "n_code_target",
            "n_code_no_target",
            "n_target_no_code",
            "n_no_code_no_target",
        ),
    )
    for columns in count_column_sets:
        if all(column in selected_df.columns for column in columns):
            cells = [
                pd.to_numeric(selected_df[column], errors="coerce")
                .fillna(0.0)
                .to_numpy(dtype=float)
                for column in columns
            ]
            return np.logical_or.reduce([cell == 0.0 for cell in cells])
    if "is_edge" in selected_df.columns:
        return selected_df["is_edge"].fillna(False).astype(bool).to_numpy()
    return np.zeros(n, dtype=bool)


def _add_phi_chi_square(frame: pd.DataFrame) -> pd.DataFrame:
    """Resolve phi and N*phi^2 without using stored OR magnitudes or direction."""
    out = frame.copy()
    out["phi"] = _resolved_phi_array(out)
    cells = []
    for primary, alias in (("n_code_target", "a"), ("n_code_no_target", "b"),
                           ("n_target_no_code", "c"), ("n_no_code_no_target", "d")):
        column = primary if primary in out.columns else alias
        if column not in out.columns:
            raise KeyError("Phi chi-square scoring requires all four count cells.")
        cells.append(pd.to_numeric(out[column], errors="coerce").to_numpy(dtype=float))
    n_total = np.sum(cells, axis=0)
    out["chi_square"] = np.where(n_total > 0, n_total * out["phi"].to_numpy() ** 2, np.nan)
    return out

def _net_count_weights(
    phi_values: Any,
    chi_square_values: Any,
    *,
    chi_square_critical: float = CHI_SQUARE_CRITICAL_DEFAULT,
) -> np.ndarray:
    """Return +1 / -1 / 0 votes: sign(phi) when chi-square is significant.

    A predictor in the dead zone (chi-square <= critical value) gets 0.
    The sign of phi equals the sign of ad - bc, so zero-cell tables need no
    special rule: a = 0 votes protective only when the expected count makes
    the absence surprising.
    """
    phi_arr = pd.to_numeric(pd.Series(phi_values), errors="coerce").to_numpy(
        dtype=float
    )
    chi_arr = pd.to_numeric(pd.Series(chi_square_values), errors="coerce").to_numpy(
        dtype=float
    )
    significant = (
        np.isfinite(phi_arr)
        & np.isfinite(chi_arr)
        & (chi_arr > float(chi_square_critical))
    )
    weights = np.zeros(len(phi_arr), dtype=float)
    weights[significant] = np.sign(phi_arr[significant])
    return weights


def _small_sample_present_score_weights(selected_df: pd.DataFrame) -> np.ndarray:
    """Return v23 phi chi-square votes; use exported weights when supplied."""
    if "net_count_weight" in selected_df.columns:
        return pd.to_numeric(selected_df["net_count_weight"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    resolved = _add_phi_chi_square(selected_df)
    critical = (float(selected_df["chi_square_critical"].iloc[0])
                if len(selected_df) and "chi_square_critical" in selected_df.columns else CHI_SQUARE_CRITICAL)
    return _net_count_weights(resolved["phi"], resolved["chi_square"], chi_square_critical=critical)


def _canonical_predictor_int_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a predictor table using the required ``predictor_int`` key."""
    if "predictor_int" not in frame.columns:
        raise KeyError("Predictor table must contain predictor_int.")
    return frame.copy()


def select_features(
    frecs: pd.DataFrame,
    n_target_kb: int,
    *,
    sample_type: Optional[str] = None,
    verbose: bool = True,
    chi_square_critical: float = CHI_SQUARE_CRITICAL,
    large_phi_filter: bool = LARGE_PHI_FILTER,
) -> pd.DataFrame:
    """
    DEMI v23 eligibility and phi filtering.
    Small targets retain eligible rows with explicit phi-based votes. Large
    targets additionally exclude below-threshold phi rows when enabled.
    """
    empty_cols = [
        "predictor_int", "a", "b", "c", "d", "or_val",
        "direction", "abs_log_or", "is_edge",
    ]
    if frecs is None or frecs.empty:
        return pd.DataFrame(columns=empty_cols)

    n_target_kb = int(n_target_kb or 0)
    if sample_type is None:
        sample_type = "small" if n_target_kb < SMALL_THRESHOLD else "large"
    sample_type = str(sample_type).lower()

    elig = _canonical_predictor_int_frame(frecs)
    if all(col in elig.columns for col in ("a", "b", "c", "d")):
        a_s = elig["a"].fillna(0).astype(float)
        b_s = elig["b"].fillna(0).astype(float)
        c_s = elig["c"].fillna(0).astype(float)
        d_s = elig["d"].fillna(0).astype(float)
        deg_mask = (
            (a_s + b_s == 0) |
            (a_s + c_s == 0) |
            (b_s + d_s == 0) |
            (c_s + d_s == 0)
        )
        n_deg = int(deg_mask.sum())
        if n_deg > 0:
            print(f"[V23 SELECT] Dropping {n_deg} candidate(s) with degenerate marginals.")
            elig = elig[~deg_mask]

    # Small samples retain every eligible row. The phi chi-square rule assigns
    # +1, -1, or 0; zero-weight rows remain in the model/effect table so the
    # saved table represents the complete eligible feature set.
    valid_direction = elig["direction"] != 0
    if sample_type != "small":
        elig = elig[
            valid_direction
            & elig["abs_log_or"].notna()
            & np.isfinite(elig["abs_log_or"].astype(float))
        ].copy()

    if not elig.empty:
        elig = _add_phi_chi_square(elig)
        if sample_type == "small":
            elig["net_count_weight"] = _net_count_weights(
                elig["phi"], elig["chi_square"], chi_square_critical=chi_square_critical)
            elig["chi_square_critical"] = float(chi_square_critical)
        elif large_phi_filter:
            chi = pd.to_numeric(elig["chi_square"], errors="coerce")
            elig = elig[np.isfinite(chi) & chi.gt(float(chi_square_critical))].copy()

    if elig.empty:
        if verbose:
            print(f"[V23 SELECT] sample_type={sample_type} total=0")
        return elig.reset_index(drop=True)

    if sample_type == "small":
        # Sorting is deterministic only; it does not remove neutral rows.
        result = elig.sort_values(
            ["abs_log_or", "predictor_int"],
            ascending=[False, True],
            na_position="last",
        ).reset_index(drop=True)
    else:
        # Preserve the prior non-edge-then-edge ranking without truncating it.
        non_edge = elig[~elig["is_edge"].astype(bool)].sort_values(
            ["abs_log_or", "predictor_int"], ascending=[False, True]
        )
        edge = elig[elig["is_edge"].astype(bool)].sort_values(
            ["abs_log_or", "predictor_int"], ascending=[False, True]
        )
        result = pd.concat([non_edge, edge], axis=0).reset_index(drop=True)
    n_non_edge = int((~result["is_edge"].astype(bool)).sum()) if not result.empty else 0
    n_edge     = int(( result["is_edge"].astype(bool)).sum()) if not result.empty else 0
    if verbose:
        if sample_type == "small":
            result_weight = _small_sample_present_score_weights(result)
            n_pos = int((result_weight > 0).sum()) if not result.empty else 0
            n_neg = int((result_weight < 0).sum()) if not result.empty else 0
            n_zero = int((result_weight == 0).sum()) if not result.empty else 0
        else:
            n_pos = int((result["direction"] == +1).sum()) if not result.empty else 0
            n_neg = int((result["direction"] == -1).sum()) if not result.empty else 0
            n_zero = 0
        print(
            f"[V23 SELECT] sample_type={sample_type} "
            f"risk+={n_pos} risk-={n_neg} zero_weight={n_zero} "
            f"non_edge={n_non_edge} edge={n_edge} total={len(result)}"
        )
    return result


# =============================================================================
# Scoring and prediction
# =============================================================================

def _predictor_column_for_int(
    patient_df: pd.DataFrame,
    predictor_int: Any,
) -> Optional[Any]:
    """Find a patient-data column for one integer DEMI predictor."""
    candidates = [predictor_int, str(predictor_int)]
    try:
        candidates.append(int(predictor_int))
    except Exception:
        pass
    seen = set()
    for c in candidates:
        key = (type(c).__name__, str(c))
        if key in seen:
            continue
        seen.add(key)
        if c in patient_df.columns:
            return c
    return None


def _predictor_int_column(frame: pd.DataFrame) -> str:
    """Return the required DEMI predictor identifier column."""
    if "predictor_int" not in frame.columns:
        raise KeyError("Selected predictor table must contain predictor_int.")
    return "predictor_int"


def _get_score_weights(selected_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return per-feature score weights for Z=1 (present) and Z=0 (measured absent).

    Return a tuple (weights_z1, weights_z0).

    Large sample (sample_type == "large", n_target >= 386):
        weights_z1 = direct_log_or_z1   [D(Z=1) = T1 - I1]
        weights_z0 = direct_log_or_z0   [D(Z=0) = T0 + I1]
        Both present and measured-absent features are informative.

    Small sample (sample_type == "small", n_target <= 385):
        weights_z1 = sign(phi) if N*phi^2 > chi_square_critical, otherwise 0
        weights_z0 = 0          (absent features contribute 0)

    D(Z=missing) = 0 for all sample sizes.
    """
    if "net_count_weight" in selected_df.columns:
        return _small_sample_present_score_weights(selected_df), np.zeros(len(selected_df), dtype=float)
    is_large = (
        "sample_type" in selected_df.columns
        and len(selected_df) > 0
        and str(selected_df["sample_type"].iloc[0]).lower() == "large"
    )
    n = len(selected_df)
    if is_large:
        required = {"direct_log_or_z1", "direct_log_or_z0"}
        missing = required - set(selected_df.columns)
        if missing:
            raise KeyError(
                "Large-sample scoring requires DEMI direct-effect columns: "
                f"{sorted(missing)}"
            )
        w1 = selected_df["direct_log_or_z1"].to_numpy(dtype=float)
        w0 = selected_df["direct_log_or_z0"].to_numpy(dtype=float)
    else:
        # Small sample: thresholded count score only; absent/unmeasured = 0.
        w1 = _small_sample_present_score_weights(selected_df)
        w0 = np.zeros(n, dtype=float)
    return w1, w0


def _score_one_patient_from_mapping(
    selected_df: pd.DataFrame,
    patient_features: Union[Dict[Any, Any], pd.Series],
    measured_features: Optional[Union[Set[Any], Dict[Any, Any]]] = None,
) -> Optional[float]:
    """
    Score one patient from a dict/Series.

    measured_features: set of integer predictor codes that were measured.
        None -> all absent features treated as measured-negative (Z=0).
        set  -> only features in set contribute D(Z=0); others contribute 0.
    """
    weights_z1, weights_z0 = _get_score_weights(selected_df)
    predictor_column = _predictor_int_column(selected_df)
    total   = 0.0
    touched = False
    for i, (_, row) in enumerate(selected_df.iterrows()):
        predictor_int = row[predictor_column]
        val = patient_features.get(predictor_int, None)
        if val is None:
            val = patient_features.get(str(predictor_int), None)
        if val is None:
            continue   # not in record -> missing -> contribute 0
        try:
            present = float(val) != 0.0 and not pd.isna(val)
        except Exception:
            present = bool(val)
        if present:
            w1_i = float(weights_z1[i])
            total += w1_i
            if w1_i != 0.0:
                touched = True
        else:
            w0_i = float(weights_z0[i])
            if measured_features is None:
                total  += w0_i
                if w0_i != 0.0:
                    touched = True
            elif (
                predictor_int in measured_features
                or str(predictor_int) in measured_features
            ):
                total  += w0_i
                if w0_i != 0.0:
                    touched = True
    if not touched:
        return None
    return float(total)


def predict_score_only(
    selected_df: pd.DataFrame,
    patient_features: Union[Dict[Any, Any], pd.Series, pd.DataFrame,
                            np.ndarray, List[Any]],
    measured_features: Optional[Union[Set[Any], pd.DataFrame,
                                      np.ndarray]] = None,
) -> Union[Optional[float], np.ndarray]:
    """
    Return the DEMI v23 score for one or many patients.

    Three-state scoring:
        Z=1 (present):          contributes D(Z=1) = direct_log_or_z1
        Z=0 (measured absent):  contributes D(Z=0) = direct_log_or_z0
        Z=missing:              contributes 0

    measured_features: controls which absent codes are Z=0 vs Z=missing.
        None         -> all absent treated as measured-negative (Z=0).
                        Use when all scored patients were fully measured.
        set/frozenset-> integer predictor codes measured (dict/Series input).
        pd.DataFrame -> boolean DataFrame, same columns as patient_features.
        np.ndarray   -> boolean array, shape (N_patients, N_features).
    """
    if selected_df is None or selected_df.empty:
        return None

    weights_z1, weights_z0 = _get_score_weights(selected_df)

    if isinstance(patient_features, pd.DataFrame):
        predictor_column = _predictor_int_column(selected_df)
        N       = len(patient_features)
        scores  = np.zeros(N, dtype=float)
        touched = np.zeros(N, dtype=bool)
        for i, (_, row) in enumerate(selected_df.iterrows()):
            predictor_int = row[predictor_column]
            col = _predictor_column_for_int(patient_features, predictor_int)
            if col is None:
                continue
            vals    = patient_features[col].fillna(0).astype(float).to_numpy()
            present = vals != 0.0
            w1_i = float(weights_z1[i])
            scores += present.astype(float) * w1_i
            if w1_i != 0.0:
                touched |= present
            w0_i = float(weights_z0[i])
            if measured_features is None:
                scores  += (~present).astype(float) * w0_i
                if w0_i != 0.0:
                    touched |= np.ones(N, dtype=bool)
            elif isinstance(measured_features, pd.DataFrame):
                m_col = _predictor_column_for_int(
                    measured_features, predictor_int
                )
                meas  = measured_features[m_col].astype(bool).to_numpy() if m_col is not None else np.zeros(N, dtype=bool)
                scores  += ((~present) & meas).astype(float) * w0_i
                if w0_i != 0.0:
                    touched |= meas
            elif isinstance(measured_features, np.ndarray):
                meas    = measured_features[:, i].astype(bool)
                scores  += ((~present) & meas).astype(float) * w0_i
                if w0_i != 0.0:
                    touched |= meas
            else:
                is_meas = predictor_int in measured_features
                if is_meas:
                    scores  += (~present).astype(float) * w0_i
                    if w0_i != 0.0:
                        touched |= ~present
        scores[~touched] = np.nan
        return scores

    if isinstance(patient_features, (dict, pd.Series)):
        mf = measured_features if isinstance(measured_features, (set, frozenset, type(None))) else None
        return _score_one_patient_from_mapping(selected_df, patient_features, mf)

    arr = np.asarray(patient_features, dtype=float)
    if arr.ndim == 1:
        if len(arr) != len(weights_z1):
            raise ValueError("For array input, length must match selected predictors.")
        present = arr != 0.0
        absent_meas = (~present & measured_features.astype(bool)) if isinstance(measured_features, np.ndarray) else ~present
        active = (
            (present & (weights_z1 != 0.0))
            | (absent_meas & (weights_z0 != 0.0))
        )
        if not np.any(active):
            return None
        return float(np.dot(present.astype(float), weights_z1) +
                     np.dot(absent_meas.astype(float), weights_z0))

    if arr.ndim == 2:
        if arr.shape[1] != len(weights_z1):
            raise ValueError("For 2D array input, columns must match selected predictors.")
        present     = arr != 0.0
        absent_meas = (~present & measured_features.astype(bool)) if isinstance(measured_features, np.ndarray) else ~present
        scores      = (present.astype(float) @ weights_z1 +
                       absent_meas.astype(float) @ weights_z0)
        touched = (
            (present & (weights_z1 != 0.0))
            | (absent_meas & (weights_z0 != 0.0))
        ).any(axis=1)
        scores[~touched] = np.nan
        return scores.astype(float)

    raise ValueError("patient_features must be dict, Series, DataFrame, 1D/2D array.")


# =============================================================================
# Small-sample pooled-Poisson probability model (experimental, opt-in)
# =============================================================================

def _probability_prior(value: Any) -> float:
    value = float(value)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("prior_probability must be finite and strictly between 0 and 1.")
    return value


def _poisson_vote_log_lr(k: Any, case_rate: Any, noncase_rate: Any) -> np.ndarray:
    k, l1, l0 = np.broadcast_arrays(
        np.asarray(k, dtype=float), np.asarray(case_rate, dtype=float),
        np.asarray(noncase_rate, dtype=float))
    if (not all(np.isfinite(x).all() for x in (k, l1, l0))
            or np.any(k < 0) or np.any(k != np.floor(k))
            or np.any(l1 < 0) or np.any(l0 < 0)):
        raise ValueError("Votes must be nonnegative integers; Poisson rates must be finite and nonnegative.")
    if np.any((l1 == 0) & (l0 == 0) & (k > 0)):
        raise ValueError("Positive votes have zero probability in both classes; check counts or use a prespecified smoothing procedure.")
    # Delta is a DIFFERENCE, lambda_case - lambda_noncase.
    out = -(l1 - l0)
    positive = k > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        log_ratio = np.log(l1) - np.log(l0)
        out = np.where(positive, out + k * log_ratio, out)
    return out


def poisson_count_probability(
    k_positive: Any, k_protective: Any, *,
    lambda_case_positive: Any, lambda_noncase_positive: Any,
    lambda_case_protective: Any = 0.0, lambda_noncase_protective: Any = 0.0,
    prior_probability: float,
    return_details: bool = False,
) -> Any:
    """Equations 13–14 with Delta = lambda_case - lambda_noncase.

    This is a model-based posterior, not a guarantee of empirical calibration.
    A 1:4 case-control sample uses prior_probability=0.2 (prior odds=0.25).
    No smoothing or fitted calibration slope is silently applied. Zero rates
    use exact limits; incompatible evidence excluding both classes returns NaN.
    Use the returned log odds, rather than saturated probabilities, for AUROC.
    """
    prior = _probability_prior(prior_probability)
    lp = _poisson_vote_log_lr(k_positive, lambda_case_positive, lambda_noncase_positive)
    lm = _poisson_vote_log_lr(k_protective, lambda_case_protective, lambda_noncase_protective)
    with np.errstate(invalid="ignore"):
        log_lr = lp + lm
        log_odds = np.log(prior) - np.log1p(-prior) + log_lr
        probability = np.exp(-np.logaddexp(0.0, -log_odds))
    def scalarize(value):
        arr = np.asarray(value)
        return float(arr) if arr.ndim == 0 else arr
    if return_details:
        return {"probability": scalarize(probability), "log_odds": scalarize(log_odds),
                "log_likelihood_ratio": scalarize(log_lr), "prior_probability": prior}
    return scalarize(probability)


class SmallSampleProbabilityInputError(ValueError):
    """Probability-only input failure; primary DEMI scores remain usable."""

    def __init__(self, message, *, code="invalid_probability_input", details=None):
        super().__init__(message)
        self.code = code
        self.details = details or {}



class SmallSampleProbabilityDataError(SmallSampleProbabilityInputError):
    """A required probability decision cannot be supported by training data."""

    def __init__(self, reason: str, message: str, details=None):
        super().__init__(message, code=reason, details=details)
        self.reason = reason


def _unavailable_probability_model(selected, error, prior=None, observable=None, threshold=0.2):
    order = [int(p) for p in selected["predictor_int"]]
    return {
        "method": "small_sample_pooled_poisson_v1", "experimental": True,
        "status": "unavailable",
        "failure_reason": getattr(error, "code", "invalid_probability_input"),
        "failure_message": str(error), "data_issues": getattr(error, "details", {}),
        "calibration_status": "unavailable_training_data", "prior_probability": prior,
        "predictor_order": order,
        "observable_predictors": order if observable is None else sorted(set(order) & set(observable)),
        "cluster_phi_threshold": threshold,
        "clustering_rule": "greedy_head_directed_missing_zero_v3",
    }


def attach_small_sample_probability(
    result: Dict[str, Any], *, pairwise_df=None, prior_probability=None,
    cluster_phi_threshold=0.2, observable_predictors=None,
    allow_mixed_denominators=True, input_error=None,
) -> Dict[str, Any]:
    """Attach probabilities independently of an already-valid signed-count model.

    Retains the current public API, diagnostics, and prior provenance. Expected
    input limitations produce a frozen unavailable record, never a probability
    fallback. The explicit builder remains strict unless otherwise requested.
    """
    if result["sample_type"] != "small":
        return result
    selected = result["selected_features"]
    explicit_prior = prior_probability is not None
    observable = None if observable_predictors is None else sorted({int(p) for p in observable_predictors})
    try:
        if input_error is not None:
            raise input_error
        model = build_small_sample_probability_model(
            selected, pairwise_df=pairwise_df,
            prior_probability=(prior_probability if explicit_prior else result["baseline_probability"]),
            cluster_phi_threshold=cluster_phi_threshold, observable_predictors=observable,
            allow_mixed_denominators=allow_mixed_denominators,
            data_error_policy="unavailable", fallback_prior_probability=result["baseline_probability"],
        )
    except (ValueError, KeyError, TypeError, OverflowError) as error:
        model = _unavailable_probability_model(
            selected, error, result["baseline_probability"], observable, cluster_phi_threshold
        )

    def predict_proba(patient_events, measured_features=None, *, prior_probability=None):
        return predict_patient(
            selected, patient_events, result["calibration"], measured_features,
            probability_model=model, prior_probability=prior_probability,
            scoring_rule=result["scoring_rule"],
        )[0]

    available = model.get("status", "available") == "available"
    result.update(
        probability_requested=True, probability_status="available" if available else "unavailable",
        probability_model=model, probability_method=model["method"] if available else "unavailable",
        probability_failure_reason=model.get("failure_reason"),
        probability_error_code=model.get("failure_reason"),
        probability_error=model.get("failure_message"),
        probability_diagnostics=model.get("data_issues", {}),
        calibration_status=("pooled_poisson_experimental_not_externally_validated" if available
                            else "pooled_poisson_unavailable"),
        prior_log_odds_applied=available, predict_proba=predict_proba,
    )
    if available:
        prior = model["prior_probability"]
        result.update(
            baseline_probability=prior, prior_odds=prior / (1.0-prior),
            prior_log_odds=float(np.log(prior)-np.log1p(-prior)),
            prior_source=("pref_override" if explicit_prior else "target_counts"),
        )
    return result


def build_small_sample_probability_model(
    selected_df: pd.DataFrame, *, pairwise_df: Optional[pd.DataFrame] = None,
    prior_probability: Optional[float] = None,
    cluster_phi_threshold: Optional[float] = 0.2,
    observable_predictors: Optional[Iterable[int]] = None,
    allow_mixed_denominators: bool = True,
    data_error_policy: str = "raise",
    fallback_prior_probability: Optional[float] = None,
) -> Dict[str, Any]:
    """Build a frozen Poisson model, or explicitly record unavailable estimates.

    Standalone calls raise on insufficient training data by default. Analysis
    and runners use data_error_policy='unavailable' so the primary signed-count
    model is retained. Counts are never rewritten. Absent directed rows in a
    supplied pair source have phi=0 under the approved missing-row convention.
    An unavailable record never falls back to a calibration-table probability.
    """
    if data_error_policy not in {"raise", "unavailable"}:
        raise ValueError("data_error_policy must be 'raise' or 'unavailable'.")
    observable = None if observable_predictors is None else sorted({int(p) for p in observable_predictors})
    if prior_probability is None and fallback_prior_probability is not None:
        prior_probability = _probability_prior(fallback_prior_probability)
    try:
        return _build_small_sample_probability_model_strict(
            selected_df, pairwise_df=pairwise_df, prior_probability=prior_probability,
            cluster_phi_threshold=cluster_phi_threshold,
            observable_predictors=observable,
            allow_mixed_denominators=allow_mixed_denominators,
        )
    except SmallSampleProbabilityDataError as error:
        if data_error_policy == "raise":
            raise
        prior = prior_probability if prior_probability is not None else fallback_prior_probability
        if prior is not None:
            prior = _probability_prior(prior)
        return _unavailable_probability_model(selected_df, error, prior, observable, cluster_phi_threshold)


def _unavailable_small_sample_prediction(model, patient_features, return_details=False):
    """Preserve scalar/batch shape without inventing probabilities or rates."""
    if isinstance(patient_features, (dict, pd.Series)):
        n = None
    elif isinstance(patient_features, pd.DataFrame):
        n = len(patient_features)
    else:
        values = np.asarray(patient_features)
        if values.ndim not in (1, 2) or values.shape[-1] != len(model["predictor_order"]):
            raise ValueError("Array columns must follow probability_model['predictor_order'].")
        n = None if values.ndim == 1 else values.shape[0]
    missing = float("nan") if n is None else np.full(n, np.nan, dtype=float)
    if not return_details:
        return missing
    fields = ["probability", "log_odds", "log_likelihood_ratio", "k_positive", "k_protective"]
    fields += ["lambda_" + c + "_" + sign for c in ("case", "noncase") for sign in ("positive", "protective")]
    return {
        **{field: missing for field in fields},
        "prior_probability": model.get("prior_probability"),
        "probability_status": "unavailable",
        "probability_failure_reason": model.get("failure_reason"),
    }


def _build_small_sample_probability_model_strict(
    selected_df: pd.DataFrame, *, pairwise_df: Optional[pd.DataFrame] = None,
    prior_probability: Optional[float] = None,
    cluster_phi_threshold: Optional[float] = 0.2,
    observable_predictors: Optional[Iterable[int]] = None,
    allow_mixed_denominators: bool = True,
) -> Dict[str, Any]:
    """Freeze the approved predictor-specific, directed pooled-Poisson model.

    Predictors are ranked by outcome chi-square. For each head H and same-sign
    candidate P, only target=H/predictor=P is used, representing P before H
    under the database's directed counting convention. The reverse row is
    never a substitute. An absent row in supplied pair data has phi=0.
    None means no data source was supplied, not a confirmed empty query.

    Class rates use each predictor's own a+c and b+d; each cluster uses the
    maximum member proportion separately in cases and noncases. The prior is
    independent of those rates. A standalone mixed-population model requires
    an explicit prior; core/runners supply their designated target prior.
    Existing invalid rows and conflicting same-direction duplicate decisions
    remain input errors. No contingency counts or hierarchy rules are changed.
    """
    if selected_df is None or "predictor_int" not in selected_df:
        raise KeyError("selected_df must contain predictor_int and four count cells.")
    frame = selected_df.copy()
    order_raw = pd.to_numeric(frame.predictor_int, errors="raise").to_numpy(dtype=float)
    if not np.isfinite(order_raw).all() or np.any(order_raw != np.floor(order_raw)):
        raise ValueError("predictor_int values must be finite integers.")
    order = [int(x) for x in order_raw]
    if len(set(order)) != len(order):
        raise ValueError("Duplicate predictor_int rows cannot be used for probabilities.")
    if "sample_type" in frame and frame.sample_type.astype(str).str.lower().eq("large").any():
        raise ValueError("The pooled-Poisson extension is limited to small-sample models.")
    weights = _small_sample_present_score_weights(frame)
    if not np.isin(weights, [-1, 0, 1]).all():
        raise ValueError("Small-sample probability models require weights in {-1, 0, +1}.")
    columns = []
    for alias, primary in zip("abcd", ("n_code_target", "n_code_no_target", "n_target_no_code", "n_no_code_no_target")):
        name = alias if alias in frame else primary
        if name not in frame:
            raise KeyError("All four original count cells are required for probabilities.")
        columns.append(pd.to_numeric(frame[name], errors="raise").to_numpy(dtype=float))
    cells = np.column_stack(columns)
    if not np.isfinite(cells).all() or np.any(cells < 0) or np.any(cells != np.floor(cells)):
        raise ValueError("Probability training cells must be finite nonnegative integer counts.")
    active = weights != 0
    used = cells[active]
    if len(used) and (np.any(used[:, 0] + used[:, 2] <= 0) or np.any(used[:, 1] + used[:, 3] <= 0)):
        raise SmallSampleProbabilityDataError("invalid_class_denominators", "Both class denominators must be positive.")
    margins = sorted({(float(a+c), float(b+d)) for a,b,c,d in used})
    if any(n1 >= SMALL_THRESHOLD for n1,n0 in margins):
        raise SmallSampleProbabilityDataError("inconsistent_small_target_counts", f"The pooled-Poisson extension is limited to targets with fewer than {SMALL_THRESHOLD} cases.")
    mixed = len(margins) > 1
    if mixed and not allow_mixed_denominators:
        raise SmallSampleProbabilityDataError(
            "mixed_class_denominators",
            "Predictor-specific denominators are disabled by allow_mixed_denominators=False. "
            "Use the approved default True and supply a separate target prior.",
            {"n_distinct_class_denominators": len(margins),
             "class_denominator_examples": [list(x) for x in margins[:5]],
             "predictor_denominator_examples": [
                 {"predictor_int": order[i], "n_cases": int(cells[i,0]+cells[i,2]),
                  "n_noncases": int(cells[i,1]+cells[i,3])}
                 for i in np.flatnonzero(active)[:5]
             ]},
        )
    if prior_probability is None:
        if len(margins) != 1:
            raise SmallSampleProbabilityDataError("no_unique_training_prior", "Supply a separate prior_probability (or fallback_prior_probability); it cannot be inferred uniquely from predictor-specific populations.")
        prior_probability = margins[0][0] / sum(margins[0])
    prior = _probability_prior(prior_probability)
    if "chi_square" in frame:
        chi = pd.to_numeric(frame.chi_square, errors="coerce").to_numpy(dtype=float)
    else:
        chi = pd.to_numeric(_add_phi_chi_square(frame).chi_square, errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(chi[active]).all():
        raise ValueError("Finite chi_square values are required to rank active predictors.")
    stats = []
    for i in np.flatnonzero(active):
        a,b,c,d = cells[i]
        stats.append({"predictor_int": order[i], "weight": int(weights[i]),
                      "chi_square": float(chi[i]), "case_proportion": float(a/(a+c)),
                      "noncase_proportion": float(b/(b+d))})
    ranking = sorted(stats, key=lambda x: (-x["chi_square"], x["predictor_int"]))
    phi_pairs = {}
    conflicting_pairs = set()
    disagreeing_pairs = set()
    required_pairs = set()
    if cluster_phi_threshold is not None:
        threshold = float(cluster_phi_threshold)
        if not np.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("cluster_phi_threshold must be in [0, 1], or None for no clustering.")
        # Ordered key: target/column=head; predictor/row=candidate.
        required_pairs = {(x["predictor_int"], y["predictor_int"])
                          for i,x in enumerate(ranking) for y in ranking[i+1:]
                          if x["weight"] == y["weight"]}
        if pairwise_df is None and required_pairs:
            raise SmallSampleProbabilityDataError(
                "pairwise_data_not_supplied",
                "Supply directed pairwise data, including an empty DataFrame for a confirmed empty query. A missing data source is not evidence that all rows are absent.")
        if pairwise_df is not None and required_pairs:
            if {"target_concept_code_int", "concept_code_int"}.issubset(pairwise_df.columns):
                left, right = "target_concept_code_int", "concept_code_int"
            elif {"head_predictor_int", "candidate_predictor_int"}.issubset(pairwise_df.columns):
                left, right = "head_predictor_int", "candidate_predictor_int"
            elif {"predictor_int", "other_predictor_int"}.issubset(pairwise_df.columns):
                left, right = "predictor_int", "other_predictor_int"
            else:
                raise KeyError("pairwise_df needs directed target/head and predictor/candidate identifiers.")
            if "phi" not in pairwise_df:
                raise KeyError("pairwise_df must include phi; absent rows imply zero, invalid stored values do not.")
            for a,b,p in pairwise_df[[left,right,"phi"]].itertuples(index=False, name=None):
                ai, bi = int(a), int(b)
                if float(a) != ai or float(b) != bi:
                    raise ValueError("Pairwise predictor identifiers must be integers.")
                key = (ai, bi)
                if key not in required_pairs:
                    continue
                value = float(p)
                if not np.isfinite(value) or abs(value) > 1:
                    raise SmallSampleProbabilityDataError(
                        "invalid_pairwise_phi", "An existing directed row has invalid phi.",
                        {"directed_pair": [ai, bi]})
                if key in phi_pairs:
                    previous = phi_pairs[key]
                    if not np.isclose(previous, value, atol=1e-10, rtol=0):
                        disagreeing_pairs.add(key)
                    if (abs(previous) > threshold) != (abs(value) > threshold):
                        conflicting_pairs.add(key)
                    value = max(previous, value, key=lambda x: (abs(x), x))
                phi_pairs[key] = value
    clusters = []
    decisions_used = set()
    assumed_zero = set()
    unassigned = {x["predictor_int"] for x in ranking}
    for head in ranking:
        h = head["predictor_int"]
        if h not in unassigned:
            continue
        members = [h]
        if cluster_phi_threshold is not None:
            candidates = [x["predictor_int"] for x in ranking
                          if x["predictor_int"] in unassigned
                          and x["predictor_int"] != h and x["weight"] == head["weight"]]
            decisions = {(h, p) for p in candidates}
            conflicting = decisions & conflicting_pairs
            if conflicting:
                raise SmallSampleProbabilityDataError(
                    "conflicting_pairwise_phi",
                    "Duplicate rows in the same directed orientation disagree on the clustering threshold.",
                    {"n_conflicting_decisions": len(conflicting),
                     "conflicting_pair_examples": [list(x) for x in sorted(conflicting)[:5]]})
            assumed_zero.update(decisions - phi_pairs.keys())
            decisions_used.update(decisions)
            members += [p for p in candidates if abs(phi_pairs.get((h,p), 0.0)) > threshold]
        unassigned.difference_update(members)
        clusters.append({"head": h, "weight": head["weight"], "members": members})
    model = {"method": "small_sample_pooled_poisson_v1", "experimental": True,
             "status": "available", "failure_reason": None,
             "clustering_rule": "greedy_head_directed_missing_zero_v3",
             "pairwise_data_summary": {
                 "n_candidate_pairs": len(required_pairs),
                 "n_available_pairs": len(phi_pairs),
                 "n_decisions_used": len(decisions_used),
                 "n_value_disagreements": len(disagreeing_pairs),
                 "n_missing_decisions_assumed_zero": len(assumed_zero),
                 "missing_directed_pair_examples": [list(x) for x in sorted(assumed_zero)[:5]],
                 "n_unused_missing_pairs": len((required_pairs - phi_pairs.keys()) - decisions_used),
                 "n_unused_threshold_conflicts": len(conflicting_pairs - decisions_used),
             },
             "calibration_status": "not_externally_validated", "prior_probability": prior,
             "predictor_order": order, "feature_statistics": stats, "training_clusters": clusters,
             "cluster_phi_threshold": cluster_phi_threshold,
             "cluster_probability_method": "maximum_member_lower_bound",
             "training_class_denominators": [list(x) for x in margins],
             "mixed_denominators": mixed, "smoothing": "none",
             "pairwise_policy_version": PAIRWISE_POLICY_VERSION,
             "pairwise_orientation": "target=head,predictor=candidate",
             "missing_pairwise_policy": "zero_for_absent_directed_row",
             "reverse_pairwise_fallback": False,
             "class_rate_population_policy": "each_predictor_own_class_denominators"}
    return restrict_small_sample_probability_model(model, observable_predictors)


def restrict_small_sample_probability_model(
    model: Dict[str, Any], observable_predictors: Optional[Iterable[int]],
) -> Dict[str, Any]:
    """Restrict frozen clusters to recordable concepts; recompute both rates.

    The original training partition is retained, even if a cluster head is
    unavailable. No MIMIC labels or feature associations are used.
    """
    if model.get("method") != "small_sample_pooled_poisson_v1":
        raise ValueError("Unrecognized small-sample probability model.")
    if model.get("status") == "unavailable":
        available = set(model["predictor_order"]) if observable_predictors is None else {int(p) for p in observable_predictors}
        return {**model, "observable_predictors": sorted(available & set(model["predictor_order"]))}
    stats = {int(x["predictor_int"]): x for x in model["feature_statistics"]}
    available = set(stats) if observable_predictors is None else {int(x) for x in observable_predictors}
    available &= set(stats)
    clusters = []
    for cluster in model["training_clusters"]:
        members = [int(x) for x in cluster["members"] if int(x) in available]
        if members:
            clusters.append({**cluster, "members": members,
                "case_rate": max(stats[x]["case_proportion"] for x in members),
                "noncase_rate": max(stats[x]["noncase_proportion"] for x in members)})
    result = {**model, "clusters": clusters, "observable_predictors": sorted(available),
              "n_clusters": len(clusters)}
    for sign,label in ((1,"positive"),(-1,"protective")):
        for class_name in ("case","noncase"):
            result[f"lambda_{class_name}_{label}"] = float(sum(
                c[f"{class_name}_rate"] for c in clusters if c["weight"] == sign))
    return result


def predict_small_sample_probability(
    model: Dict[str, Any], patient_features: Any,
    measured_features: Optional[Any] = None, *,
    prior_probability: Optional[float] = None, return_details: bool = False,
) -> Any:
    """Predict with frozen cluster votes and a setting-specific prior.

    DataFrame missing columns/NaN and omitted dict keys are unknown, not
    negative. Explicit zeros are observed absence. A measured-feature set can
    declare omitted dict keys observed absent. Present values are always known.
    Arrays follow model['predictor_order']; NaN means unknown. Binary input is
    required. Unknown/unrecordable members are excluded from both vote counts
    and expected rates. All unknown => prior; known zero votes => absence term.
    """
    if model.get("method") != "small_sample_pooled_poisson_v1":
        raise ValueError("Unrecognized small-sample probability model.")
    if model.get("status") == "unavailable":
        if prior_probability is not None:
            model = {**model, "prior_probability": _probability_prior(prior_probability)}
        return _unavailable_small_sample_prediction(model, patient_features, return_details)
    order = [int(x) for x in model["predictor_order"]]
    scalar = isinstance(patient_features, (dict, pd.Series))
    if scalar:
        record = dict(patient_features)
        if isinstance(measured_features, (set, frozenset)):
            for p in order:
                if (p in measured_features or str(p) in measured_features) and p not in record and str(p) not in record:
                    record[p] = 0
        patient_features = pd.DataFrame([record])
    if isinstance(patient_features, pd.DataFrame):
        if patient_features.columns.duplicated().any():
            raise ValueError("Duplicate patient columns are ambiguous.")
        values = np.full((len(patient_features), len(order)), np.nan)
        for j,p in enumerate(order):
            if p in patient_features.columns and str(p) in patient_features.columns:
                raise ValueError("Both integer and string columns supplied for one predictor.")
            col = _predictor_column_for_int(patient_features, p)
            if col is not None:
                values[:,j] = pd.to_numeric(patient_features[col], errors="raise").to_numpy(dtype=float)
    else:
        values = np.asarray(patient_features, dtype=float)
        scalar = values.ndim == 1
        if scalar:values = values[None,:]
        if values.ndim != 2 or values.shape[1] != len(order):
            raise ValueError("Array columns must follow probability_model['predictor_order'].")
    if np.isinf(values).any() or not np.isin(values[np.isfinite(values)], [0,1]).all():
        raise ValueError("Patient values must be binary 0/1 or NaN (unknown).")
    present = values == 1
    known = np.isfinite(values)
    if measured_features is not None:
        if isinstance(measured_features, (set, frozenset)):
            measured = np.broadcast_to([p in measured_features or str(p) in measured_features for p in order], values.shape)
        elif isinstance(measured_features, pd.DataFrame):
            if not isinstance(patient_features, pd.DataFrame) or not measured_features.index.equals(patient_features.index):
                raise ValueError("Measurement DataFrame must align with patient rows.")
            measured = np.zeros(values.shape, dtype=bool)
            for j,p in enumerate(order):
                col = _predictor_column_for_int(measured_features, p)
                if col is not None:
                    v = measured_features[col].to_numpy()
                    if not np.isin(v, [0,1,False,True]).all():
                        raise ValueError("Measurement masks must be boolean and nonmissing.")
                    measured[:,j] = v.astype(bool)
        else:
            measured = np.asarray(measured_features)
            if scalar and measured.ndim == 1:measured = measured[None,:]
            if measured.shape != values.shape or not np.isin(measured, [0,1,False,True]).all():
                raise ValueError("Measurement mask must be boolean, nonmissing, and match patient shape.")
            measured = measured.astype(bool)
        known = present | (known & measured)
    available = set(model["observable_predictors"])
    known &= np.asarray([p in available for p in order])[None,:]
    n = len(values)
    rates = {f"lambda_{c}_{s}": np.zeros(n) for c in ("case","noncase") for s in ("positive","protective")}
    counts = {"positive": np.zeros(n, dtype=int), "protective": np.zeros(n, dtype=int)}
    stats = {int(x["predictor_int"]): x for x in model["feature_statistics"]}
    positions = {p:j for j,p in enumerate(order)}
    for cluster in model["clusters"]:
        members = cluster["members"]
        indices = [positions[p] for p in members]
        mask = known[:,indices]
        sign = "positive" if cluster["weight"] == 1 else "protective"
        counts[sign] += (present[:,indices] & mask).any(axis=1)
        for label in ("case","noncase"):
            proportions = np.asarray([stats[p][label+"_proportion"] for p in members])
            rates[f"lambda_{label}_{sign}"] += np.where(mask, proportions[None,:], 0).max(axis=1)
    prior = model["prior_probability"] if prior_probability is None else prior_probability
    details = poisson_count_probability(counts["positive"], counts["protective"],
                **rates, prior_probability=prior, return_details=True)
    details.update({"k_positive": counts["positive"], "k_protective": counts["protective"], **rates})
    if scalar:
        details = {k: float(v[0]) if isinstance(v,np.ndarray) else v for k,v in details.items()}
    return details if return_details else details["probability"]


def predict_patient(
    selected_df: pd.DataFrame,
    patient_features: Union[Dict[Any, Any], pd.Series, pd.DataFrame,
                            np.ndarray, List[Any]],
    cal: Optional[Dict[str, Any]],
    measured_features: Optional[Union[Set[Any], pd.DataFrame, np.ndarray]] = None,
    *,
    probability_model: Optional[Dict[str, Any]] = None,
    prior_probability: Optional[float] = None,
    prior_log_odds: Optional[float] = None,
    scoring_rule: Optional[str] = None,
) -> Tuple[Union[Optional[float], np.ndarray], Union[Optional[float], np.ndarray]]:
    """Return probability and unchanged raw score.

    Weighted large targets require prior_log_odds and use the stable sigmoid
    of prior_log_odds + score. Missing evidence adds zero. Net-count targets
    use three-anchor calibration, or an explicit small probability_model.
    Standalone weighted callers must supply prior_log_odds; run_demi binds it.
    """
    is_net_count = (
        selected_df is not None and (
            "net_count_weight" in selected_df.columns
            or (not selected_df.empty and "sample_type" in selected_df.columns
                and str(selected_df["sample_type"].iloc[0]).lower() == "small")
        )
    )
    inferred_rule = None
    if selected_df is not None and not selected_df.empty:
        if "scoring_rule" in selected_df.columns:
            inferred_rule = str(selected_df["scoring_rule"].iloc[0])
        elif "sample_type" in selected_df.columns:
            inferred_rule = (SCORING_RULE_NET_COUNT if is_net_count else SCORING_RULE_DIRECT_EFFECTS)
    rule = scoring_rule or (SCORING_RULE_NET_COUNT if is_net_count else inferred_rule)
    if rule is None:
        raise ValueError("Supply scoring_rule when selected_df has no scoring metadata.")
    if rule not in {SCORING_RULE_DIRECT_EFFECTS, SCORING_RULE_NET_COUNT}:
        raise ValueError("Unsupported DEMI scoring_rule: %r" % rule)
    if rule == SCORING_RULE_DIRECT_EFFECTS and is_net_count:
        raise ValueError("Net-count scores cannot use the weighted logistic conversion.")
    if probability_model is not None and rule != SCORING_RULE_NET_COUNT:
        raise ValueError("The small-sample probability model cannot score weighted large targets.")
    if probability_model is not None:
        expected_order = [int(x) for x in selected_df["predictor_int"]]
        if expected_order != probability_model["predictor_order"]:
            raise ValueError("Probability model predictor order differs from selected_df.")
        pred = predict_small_sample_probability(
            probability_model, patient_features, measured_features,
            prior_probability=prior_probability)
        score = predict_score_only(selected_df, patient_features, measured_features)
        return pred, score
    if prior_probability is not None:
        raise ValueError("A prior override requires an explicit small-sample probability_model.")
    score = predict_score_only(selected_df, patient_features, measured_features)
    if rule == SCORING_RULE_DIRECT_EFFECTS:
        if prior_log_odds is None or not np.isfinite(prior_log_odds):
            raise ValueError("Weighted prediction requires finite prior_log_odds.")
        if isinstance(score, np.ndarray):
            evidence_score = np.where(np.isnan(score), 0.0, score)
        elif score is None:
            if isinstance(patient_features, pd.DataFrame):
                evidence_score = np.zeros(len(patient_features), dtype=float)
            else:
                values = np.asarray(patient_features)
                evidence_score = np.zeros(values.shape[0], dtype=float) if values.ndim == 2 else 0.0
        else:
            evidence_score = float(score)
        log_odds = float(prior_log_odds) + evidence_score
        probability = np.exp(-np.logaddexp(0.0, -log_odds))
        return (probability if isinstance(probability, np.ndarray) else float(probability)), score
    if score is None:
        return None, None
    if cal is None:
        if isinstance(score, np.ndarray):
            return np.full(score.shape, np.nan, dtype=float), score
        return None, score
    if isinstance(score, np.ndarray):
        pred = np.array([
            np.nan if np.isnan(s) else three_anchor_transform(float(s), cal)
            for s in score
        ], dtype=float)
        return pred, score
    return three_anchor_transform(float(score), cal), score



# =============================================================================
# Pipeline helpers
# =============================================================================

def _prepare_demi_dataframe_v23(
    df_in: Union[str, pd.DataFrame],
    *,
    report_degenerate: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    # A shallow frame copy is sufficient because every converted column is
    # assigned a new array below. This avoids duplicating a large pairwise
    # subgraph before validation begins.
    df = pd.read_csv(df_in) if isinstance(df_in, str) else df_in.copy(deep=False)

    for col in ["target_concept_code_int", "concept_code_int"]:
        if col not in df.columns:
            raise KeyError(f"Missing required column: '{col}'")
        if not pd.api.types.is_integer_dtype(df[col].dtype) or df[col].isna().any():
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")

    for col in [
        "n_code_target", "n_code", "n_target", "n_no_target",
        "n_code_before_target", "n_target_before_code",
        "n_code_no_target", "n_target_no_code", "n_no_code_no_target",
    ]:
        if col in df.columns:
            if not pd.api.types.is_numeric_dtype(df[col].dtype):
                df[col] = pd.to_numeric(df[col], errors="coerce")

    cell_map   = {
        "n_code_target": "a", "n_code_no_target": "b",
        "n_target_no_code": "c", "n_no_code_no_target": "d",
    }
    have_cells   = all(col in df.columns for col in cell_map)
    n_degenerate = 0
    if have_cells:
        a = df["n_code_target"].fillna(0)
        b = df["n_code_no_target"].fillna(0)
        c = df["n_target_no_code"].fillna(0)
        d = df["n_no_code_no_target"].fillna(0)
        degenerate_mask = (
            (a + b == 0) |
            (a + c == 0) |
            (c + d == 0) |
            (b + d == 0)
        )
        n_degenerate = int(degenerate_mask.sum())
        if n_degenerate > 0:
            if report_degenerate:
                print(
                    f"[DEMI v23] Removing {n_degenerate} row(s) with degenerate 2x2 "
                    f"marginals (a+b=0: {int((a+b==0).sum())}, "
                    f"a+c=0: {int((a+c==0).sum())}, "
                    f"c+d=0: {int((c+d==0).sum())}, "
                    f"b+d=0: {int((b+d==0).sum())})."
                )
            df = df[~degenerate_mask].copy()

    return df, {
        "n_qa_excluded":        0,
        "n_rollup_snomed":      0,
        "n_rollup_pattern":     0,
        "n_rollup_excluded":    0,
        "n_degenerate_marginal": n_degenerate,
    }


def _resolve_target_code_str(
    df: pd.DataFrame,
    *,
    outcome: int,
    target_code: Optional[Any] = None,
) -> Optional[str]:
    if target_code is not None:
        s = str(target_code)
        if s.startswith("dx_SNOMED_"):
            return s
    for col in (
        "target_concept_code",
        "target_concept_code_str",
        "target_standard_concept_code",
        "standard_target_concept_code",
    ):
        if col in df.columns:
            vals = df.loc[df["target_concept_code_int"] == int(outcome), col].dropna().astype(str)
            for v in vals.unique():
                if v.startswith("dx_SNOMED_"):
                    return v
                if v.isdigit():
                    return f"dx_SNOMED_{v}"
    code_str_col = _get_concept_code_str_series(df)
    if code_str_col is not None:
        vals = code_str_col[df["concept_code_int"] == int(outcome)].dropna().astype(str)
        for v in vals.unique():
            if v.startswith("dx_SNOMED_"):
                return v
            if v.isdigit():
                return f"dx_SNOMED_{v}"
    return None


def _retained_group_member_mask(frame: pd.DataFrame) -> pd.Series:
    if "_demi_target_group_member" in frame.columns:
        return frame["_demi_target_group_member"].fillna(False).astype(bool)
    return pd.Series(False, index=frame.index)


@lru_cache(maxsize=1024)
def _v6_group_members(
    db_path: str, outcome: int, target_code: str,
) -> Set[int]:
    mapping = _validated_sql_columns([CODE_GROUP_MAPPING_TABLE])[0]
    concepts = _validated_sql_columns([CONCEPT_TABLE])[0]
    conn = sqlite3.connect(_sqlite_readonly_uri(db_path), uri=True)
    try:
        if target_code not in V6_GROUP_MEMBER_TARGETS:
            concept_table = next(
                (name for name in (concepts, "concept_names") if conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?",
                    (name,),
                ).fetchone()),
                None,
            )
            if concept_table is None:
                return set()
            row = conn.execute(
                f"SELECT concept_code FROM {concept_table} WHERE concept_code_int=?",
                (int(outcome),),
            ).fetchone()
            if row is None or row[0] not in V6_GROUP_MEMBER_TARGETS:
                return set()
        rows = conn.execute(
            f"SELECT descendant_concept_code_int FROM {mapping} WHERE ancestor_concept_code_int=?",
            (int(outcome),),
        )
        return {int(row[0]) for row in rows if row[0] is not None} - {int(outcome)}
    finally:
        conn.close()


def _apply_large_target_lineage_blocklist(
    df: pd.DataFrame,
    *,
    outcome: int,
    snomed_relationship_path: Optional[str],
    target_code: Optional[Any] = None,
) -> Tuple[pd.DataFrame, int]:
    if not snomed_relationship_path:
        return df, 0
    if _is_sqlite_db_path(snomed_relationship_path):
        try:
            block_ints = _code_group_related_ints(snomed_relationship_path, int(outcome))
        except Exception as exc:
            raise RuntimeError(
                f"Cannot verify target lineage for integer target {outcome} "
                f"from {snomed_relationship_path}: {exc}"
            ) from exc
        if not block_ints:
            return df, 0
        mask = (
            df["concept_code_int"].isin(block_ints)
            & (df["concept_code_int"] != int(outcome))
            & ~_retained_group_member_mask(df)
        )
        return df[~mask].copy(), int(mask.sum())

    target_code_str = _resolve_target_code_str(df, outcome=outcome, target_code=target_code)
    if not target_code_str:
        return df, 0
    try:
        hierarchy = SNOMEDHierarchy(snomed_relationship_path)
        blocklist, _ = hierarchy.compute_blocklist(target_code_str, verbose=False)
    except Exception as exc:
        raise RuntimeError(
            f"Cannot verify target lineage for {target_code_str} "
            f"from {snomed_relationship_path}: {exc}"
        ) from exc
    code_str_col = _get_concept_code_str_series(df)
    if code_str_col is None:
        return df, 0
    mask = code_str_col.astype(str).isin(blocklist) & (df["concept_code_int"] != int(outcome))
    return df[~mask].copy(), int(mask.sum())


def _feature_name_exclusion_mask(
    df: pd.DataFrame, *, outcome: int, snomed_hierarchy: bool,
) -> pd.Series:
    """Apply the large-target name rules after hierarchy filtering."""
    name_col = next(
        (column for column in ("concept_name", "standard_concept_name") if column in df),
        None,
    )
    if name_col is None:
        return pd.Series(False, index=df.index)
    name = df[name_col].fillna("")
    broad_pattern = (
        r"\bfinding\b|\bfindings\b|\bdisorder\b|\bdisorder of\b|^disorder of\b"
        r"|\bdisease\b|^disease$|\bcondition\b|\bstructure\b|\bobservation\b"
    )
    rule1_mask = name.str.contains(broad_pattern, case=False, regex=True, na=False)
    generic_ending = (
        r"\bdisorder\b|\bdisease\b|\bsyndrome\b"
        r"|\bcondition\b|\bproblem\b|\bsymptom\b|\bfinding\b"
    )
    has_generic = name.str.contains(generic_ending, case=False, regex=True, na=False)
    if "n_target_no_code" in df.columns and "n_code_target" in df.columns:
        ac_col     = df["n_code_target"].fillna(0) + df["n_target_no_code"].fillna(0)
        c_rate     = df["n_target_no_code"].fillna(0) / ac_col.replace(0, np.nan)
        rule2_mask = has_generic & (c_rate < 0.03)
    else:
        rule2_mask = pd.Series(False, index=df.index)
    rollup_mask  = (rule1_mask | rule2_mask) & (df["concept_code_int"] != int(outcome))
    code_str_col = _get_concept_code_str_series(df)
    if snomed_hierarchy and code_str_col is not None:
        already_handled = code_str_col.str.contains("SNOMED", na=False, regex=False)
        rollup_mask = rollup_mask & ~already_handled
    rollup_mask &= ~_retained_group_member_mask(df)
    return rollup_mask


def _apply_v6_feature_exclusion(
    df: pd.DataFrame,
    *,
    outcome: int,
    sample_type: str,
    target_lineage: Set[int],
    find_ancestors: Callable[[Set[int]], Set[int]],
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Keep every predictor eligible under the standalone v6 feature rules."""
    def excluded(ids: Set[int]) -> pd.Series:
        return (
            df["concept_code_int"].isin(ids)
            & df["concept_code_int"].ne(outcome)
            & ~_retained_group_member_mask(df)
        )

    lineage_mask = excluded(target_lineage)
    df = df[~lineage_mask].copy()
    candidates = df["concept_code_int"]
    codes = _get_concept_code_str_series(df)
    if sample_type == "large" and codes is not None:
        candidates = candidates[codes.str.contains("SNOMED", na=False, regex=False)]
    ids = set(candidates.dropna().astype(int))
    # The standalone large branch includes the outcome in its SNOMED lookup
    # when an outcome row is present. The net-count branch uses predictors only.
    if sample_type == "small":
        ids.discard(outcome)
    ancestors = find_ancestors(ids) if ids else set()
    ancestor_mask = excluded(ancestors)
    if sample_type == "large" and codes is not None:
        ancestor_mask &= codes.str.contains("SNOMED", na=False, regex=False)
    df = df[~ancestor_mask].copy()
    name_mask = (
        _feature_name_exclusion_mask(df, outcome=outcome, snomed_hierarchy=True)
        if sample_type == "large"
        else pd.Series(False, index=df.index)
    )
    diagnostics = {
        "n_qa_excluded": 0,
        "n_target_lineage_excluded": int(lineage_mask.sum()),
        "n_rollup_snomed": int(ancestor_mask.sum()),
        "n_rollup_pattern": int(name_mask.sum()),
        "n_rollup_excluded": int(ancestor_mask.sum() + name_mask.sum()),
    }
    return df[~name_mask].copy(), diagnostics


def _screen_sqlite_features(
    df: pd.DataFrame, *, outcome: int, db_path: str, sample_type: str,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    return _apply_v6_feature_exclusion(
        df, outcome=outcome, sample_type=sample_type,
        target_lineage=_code_group_related_ints(db_path, outcome),
        find_ancestors=lambda ids: _code_group_ancestors_within(db_path, ids),
    )


def _apply_large_rollup_exclusion(
    df: pd.DataFrame,
    *,
    outcome: int,
    snomed_relationship_path: Optional[str] = None,
    target_code: Optional[Any] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    if snomed_relationship_path and _is_sqlite_db_path(snomed_relationship_path):
        return _screen_sqlite_features(
            df, outcome=outcome, db_path=snomed_relationship_path, sample_type="large",
        )
    df, n_lineage = _apply_large_target_lineage_blocklist(
        df, outcome=outcome, snomed_relationship_path=snomed_relationship_path,
        target_code=target_code,
    )
    n_rollup_snomed = 0
    if snomed_relationship_path is not None:
        snomed_mask = get_snomed_ancestor_exclusion_mask(
            df["concept_code_int"], _get_concept_code_str_series(df), snomed_relationship_path,
        )
        snomed_mask &= df["concept_code_int"].ne(outcome) & ~_retained_group_member_mask(df)
        n_rollup_snomed = int(snomed_mask.sum())
        df = df[~snomed_mask].copy()
    name_mask = _feature_name_exclusion_mask(
        df, outcome=outcome, snomed_hierarchy=snomed_relationship_path is not None,
    )
    n_rollup_pattern = int(name_mask.sum())
    return df[~name_mask].copy(), {
        "n_qa_excluded": 0,
        "n_target_lineage_excluded": n_lineage,
        "n_rollup_snomed": n_rollup_snomed,
        "n_rollup_pattern": n_rollup_pattern,
        "n_rollup_excluded": n_rollup_snomed + n_rollup_pattern,
    }


def _apply_net_count_hierarchy_exclusion(
    df: pd.DataFrame, *, outcome: int, snomed_relationship_path: Optional[str] = None,
    target_code: Optional[Any] = None,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Remove target lineage and predictor ancestors for net-count models."""
    if snomed_relationship_path and _is_sqlite_db_path(snomed_relationship_path):
        return _screen_sqlite_features(
            df, outcome=outcome, db_path=snomed_relationship_path, sample_type="small",
        )
    out, n_lineage = _apply_large_target_lineage_blocklist(
        df, outcome=outcome, snomed_relationship_path=snomed_relationship_path, target_code=target_code,
    )
    n_ancestor = 0
    if snomed_relationship_path:
        mask = get_snomed_ancestor_exclusion_mask(
            out["concept_code_int"], _get_concept_code_str_series(out), snomed_relationship_path,
        )
        mask &= out["concept_code_int"].ne(outcome) & ~_retained_group_member_mask(out)
        n_ancestor = int(mask.sum())
        out = out[~mask].copy()
    return out, {
        "n_qa_excluded": 0, "n_target_lineage_excluded": n_lineage,
        "n_rollup_snomed": n_ancestor, "n_rollup_pattern": 0, "n_rollup_excluded": n_ancestor,
    }


def _build_edge_index(df: pd.DataFrame) -> pd.DataFrame:
    key_columns = ["target_concept_code_int", "concept_code_int"]
    edge_cols = [
        "n_target_before_code", "n_code_before_target",
        "n_code_target", "n_code", "n_target", "n_no_target",
        "n_code_no_target", "n_target_no_code", "n_no_code_no_target",
    ]
    present = [c for c in edge_cols if c in df.columns]
    effect_cols = [
        c for c in (
            "_db_total_or", "_db_total_log_or", "_db_total_abs_log",
            "_db_total_or_stored", "_db_total_abs_log_stored",
            "_db_phi", "_db_phi_abs", "_db_phi_rank",
            "_db_total_effect_raw", "_db_total_log_or_unoriented",
            "_db_total_effect_raw_scale", "_db_total_effect_was_reoriented",
            "_db_total_effect_orientation_source",
            "_db_direction", "_db_total_effects_source",
            "_db_total_effects_log_source", "_db_total_effects_abs_source",
            "_db_total_effect_source", "_db_phi_source",
            "_db_phi_abs_source", "_db_phi_rank_source",
            "_db_direction_source", "_db_effect_source",
            "_db_phi_abs_stored", "_db_phi_rank_stored",
            "_db_total_effect_column", "_db_phi_column",
            "_db_phi_abs_column", "_db_phi_rank_column", "_db_effect_mode",
            "_db_direction_disagreement", "_db_validation_issue_count",
            "_db_validation_issues",
            # Keep raw DB-direct fields on pairwise mediator edges.  Only
            # outcome edges need the fully oriented ``_db_*`` preparation;
            # _phi_from_edge_row() can read raw phi here and fall back to
            # counts when it is missing.
            "total_effects", "total_effects_log", "total_effects_abs",
            "total_log_or", "phi", "phi_abs", "phi_rank", "direction",
        ) if c in df.columns
    ]
    aggregation: Dict[str, Any] = {column: "sum" for column in present}
    aggregation.update({column: "first" for column in effect_cols})

    # ``demi_counts_optimized`` is keyed by this concept pair, so production
    # extracts normally contain one row per edge. Avoid a full groupby over a
    # multi-million-row subgraph in that common case. If a historical fixture
    # or alternate table contains duplicate keys, retain the original sum/first
    # aggregation exactly.
    if not df.duplicated(key_columns).any():
        indexed = df.copy(deep=False)
        keep_columns = set(key_columns + present + effect_cols)
        unused_columns = [c for c in indexed.columns if c not in keep_columns]
        if unused_columns:
            indexed = indexed.drop(columns=unused_columns)
        return indexed.set_index(key_columns)

    return df.groupby(
        key_columns, as_index=True, sort=False
    ).agg(aggregation)


def _coerce_global_temporal_scores(
    global_temporal_order: Union[pd.Series, pd.DataFrame, Dict[int, Any]],
) -> pd.Series:
    """Normalize supported global temporal-order inputs to an indexed Series."""
    if isinstance(global_temporal_order, pd.Series):
        scores = global_temporal_order.copy()
    elif isinstance(global_temporal_order, pd.DataFrame):
        required = {"concept_code_int", "temporal_order"}
        missing = required - set(global_temporal_order.columns)
        if missing:
            raise KeyError(
                "Global temporal-order DataFrame is missing columns: "
                f"{sorted(missing)}"
            )
        frame = global_temporal_order[
            ["concept_code_int", "temporal_order"]
        ].drop_duplicates("concept_code_int", keep="first")
        scores = frame.set_index("concept_code_int")["temporal_order"]
    elif isinstance(global_temporal_order, dict):
        scores = pd.Series(global_temporal_order, dtype=float)
    else:
        raise TypeError(
            "global_temporal_order must be a Series, DataFrame, or dictionary."
        )

    numeric_index = pd.to_numeric(pd.Series(scores.index), errors="coerce")
    numeric_values = pd.to_numeric(pd.Series(scores.to_numpy()), errors="coerce")
    frame = pd.DataFrame({
        "concept_code_int": numeric_index.to_numpy(),
        "temporal_order": numeric_values.to_numpy(),
    }).dropna()
    frame = frame[np.isfinite(frame["concept_code_int"]) & np.isfinite(frame["temporal_order"])]
    frame["concept_code_int"] = frame["concept_code_int"].astype(int)
    frame = frame.drop_duplicates("concept_code_int", keep="first")
    result = frame.set_index("concept_code_int")["temporal_order"].astype(float)
    result.name = "temporal_order"
    return result


class MissingGlobalTemporalOrderError(ValueError):
    """A selected predictor has no required global temporal score."""


def _compute_global_temporal_order(
    event_ints: Iterable[int],
    outcome: int,
    global_temporal_order: Union[pd.Series, pd.DataFrame, Dict[int, Any]],
    *,
    strict: bool = True,
) -> Tuple[pd.Series, List[int], int]:
    """Order selected concepts by the database's global temporal score."""
    events = sorted({int(x) for x in event_ints} | {int(outcome)})
    source = _coerce_global_temporal_scores(global_temporal_order)
    scores = source.reindex(events)
    # The outcome is forced to the final position, so its stored score is not
    # required. Every predictor must have a global score.
    missing_ids = [
        int(x) for x in scores.index[scores.isna()].tolist()
        if int(x) != int(outcome)
    ]
    if missing_ids and strict:
        raise MissingGlobalTemporalOrderError(
            "Global temporal order is missing "
            f"{len(missing_ids)} selected concept(s). Examples: {missing_ids[:10]}"
        )
    scores = scores.fillna(0.0).astype(float)

    # The database score is descending: larger positive values occur earlier.
    # concept_code_int provides a deterministic tie break. The outcome is
    # always placed last, preserving the DEMI causal-sequence contract.
    order_frame = pd.DataFrame({
        "concept_code_int": scores.index.astype(int),
        "temporal_order": scores.to_numpy(dtype=float),
    }).sort_values(
        ["temporal_order", "concept_code_int"],
        ascending=[False, True],
        kind="mergesort",
    )
    temporal_order = [
        int(x) for x in order_frame["concept_code_int"].tolist()
        if int(x) != int(outcome)
    ] + [int(outcome)]
    sorted_scores = scores.reindex(temporal_order)
    return sorted_scores, temporal_order, int(len(missing_ids))


def _build_outcome_feature_records(
    nodes: List[int],
    outcome: int,
    edge_index: pd.DataFrame,
    debug_total_effect: bool = False,
    sample_type: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    records: List[Dict[str, Any]] = []
    total_or       = pd.Series(np.nan, index=nodes, dtype=float)
    total_log_or   = pd.Series(np.nan, index=nodes, dtype=float)
    is_edge_series = pd.Series(False, index=nodes, dtype=bool)

    for temporal_rank, predictor in enumerate(nodes):
        key = (int(outcome), int(predictor))
        if key not in edge_index.index:
            continue
        row        = edge_index.loc[key]
        a, b, c, d = _row_to_abcd(row)
        count_log_or, count_direction = _v23_log_or_value_and_direction(
            a, b, c, d, sample_type=sample_type
        )
        stored_log_or = pd.to_numeric(
            pd.Series([row.get("_db_total_log_or")]), errors="coerce"
        ).iloc[0]
        if pd.notna(stored_log_or) and np.isfinite(float(stored_log_or)):
            resolved_log_or = float(stored_log_or)
        elif count_log_or is not None and np.isfinite(float(count_log_or)):
            resolved_log_or = float(count_log_or)
        else:
            resolved_log_or = np.nan

        stored_direction = _parse_db_direction(row.get("_db_direction"))
        dr = int(stored_direction) if stored_direction is not None else int(count_direction)

        resolved_total_or = pd.to_numeric(
            pd.Series([row.get("_db_total_or")]), errors="coerce"
        ).iloc[0]
        resolved_abs_log_or = pd.to_numeric(
            pd.Series([row.get("_db_total_abs_log")]), errors="coerce"
        ).iloc[0]
        if (
            pd.notna(resolved_total_or)
            and np.isfinite(float(resolved_total_or))
            and float(resolved_total_or) > 0.0
        ):
            ov = float(resolved_total_or)
        else:
            ov = (
                _finite_or_from_log_or(float(resolved_log_or))
                if np.isfinite(resolved_log_or)
                else None
            )
        phi_value = pd.to_numeric(
            pd.Series([row.get("_db_phi")]), errors="coerce"
        ).iloc[0]
        phi_abs_value = pd.to_numeric(
            pd.Series([row.get("_db_phi_abs")]), errors="coerce"
        ).iloc[0]
        phi_rank_value = pd.to_numeric(
            pd.Series([row.get("_db_phi_rank")]), errors="coerce"
        ).iloc[0]
        phi_abs_stored = pd.to_numeric(
            pd.Series([row.get("_db_phi_abs_stored")]), errors="coerce"
        ).iloc[0]
        phi_rank_stored = pd.to_numeric(
            pd.Series([row.get("_db_phi_rank_stored")]), errors="coerce"
        ).iloc[0]
        is_edge = not (a > 0 and b > 0 and c > 0 and d > 0)
        is_edge_series.loc[predictor] = bool(is_edge)

        if ov is not None and ov > 0:
            total_or.loc[predictor] = float(ov)
        if np.isfinite(resolved_log_or):
            total_log_or.loc[predictor] = float(resolved_log_or)

        scoring_or = (
            np.nan
            if str(sample_type).lower() == "small" and is_edge
            else float(ov) if ov is not None else np.nan
        )
        records.append({
            "predictor_int": int(predictor),
            "a": int(a), "b": int(b), "c": int(c), "d": int(d),
            # Keep total_or/total_log_or separately for DB-source audit. The
            # scoring OR is intentionally missing for a small zero-cell edge,
            # because net-count scoring uses phi rather than OR magnitude.
            "or_val":       scoring_or,
            "direction":    int(dr),
            "abs_log_or":   (
                float(resolved_abs_log_or)
                if pd.notna(resolved_abs_log_or)
                and np.isfinite(float(resolved_abs_log_or))
                else abs(float(resolved_log_or))
                if np.isfinite(resolved_log_or)
                else None
            ),
            "is_edge":      bool(is_edge),
            "temporal_rank": int(temporal_rank),
            "total_log_or": float(resolved_log_or) if np.isfinite(resolved_log_or) else np.nan,
            "phi": float(phi_value) if pd.notna(phi_value) and np.isfinite(float(phi_value)) else np.nan,
            "phi_abs": float(phi_abs_value) if pd.notna(phi_abs_value) and np.isfinite(float(phi_abs_value)) else np.nan,
            "phi_rank": float(phi_rank_value) if pd.notna(phi_rank_value) and np.isfinite(float(phi_rank_value)) else np.nan,
            "phi_abs_stored": float(phi_abs_stored) if pd.notna(phi_abs_stored) and np.isfinite(float(phi_abs_stored)) else np.nan,
            "phi_rank_stored": float(phi_rank_stored) if pd.notna(phi_rank_stored) and np.isfinite(float(phi_rank_stored)) else np.nan,
            "total_effect_raw": row.get("_db_total_effect_raw"),
            "total_or_stored": row.get("_db_total_or_stored"),
            "total_effect_abs_stored": row.get("_db_total_abs_log_stored"),
            "total_effect_raw_scale": row.get("_db_total_effect_raw_scale"),
            "total_log_or_unoriented": row.get("_db_total_log_or_unoriented"),
            "total_effect_was_reoriented": bool(
                row.get("_db_total_effect_was_reoriented", False)
            ),
            "total_effect_orientation_source": row.get(
                "_db_total_effect_orientation_source", "count_fallback"
            ),
            "total_effects_source": row.get(
                "_db_total_effects_source", "count_fallback"
            ),
            "total_effects_log_source": row.get(
                "_db_total_effects_log_source", "count_fallback"
            ),
            "total_effects_abs_source": row.get(
                "_db_total_effects_abs_source", "count_fallback"
            ),
            "total_effect_source": row.get("_db_total_effect_source", "count_fallback"),
            "phi_source": row.get("_db_phi_source", "count_fallback"),
            "phi_abs_source": row.get("_db_phi_abs_source", "count_fallback"),
            "phi_rank_source": row.get("_db_phi_rank_source", "count_fallback"),
            "direction_source": row.get("_db_direction_source", "count_fallback"),
            "effect_source": row.get("_db_effect_source", "count_fallback"),
            "effect_mode": row.get("_db_effect_mode"),
            "direction_disagreement": bool(
                row.get("_db_direction_disagreement", False)
            ),
            "db_validation_issue_count": int(
                row.get("_db_validation_issue_count", 0) or 0
            ),
            "db_validation_issues": row.get("_db_validation_issues", ""),
        })

        if debug_total_effect:
            print(f"\n--- DEBUG V23 total effect predictor={predictor} ---")
            print(f"a={a:.0f} b={b:.0f} c={c:.0f} d={d:.0f} "
                  f"OR={ov} direction={dr} edge={is_edge}")

    record_frame = pd.DataFrame(records)
    if not record_frame.empty:
        record_frame = _add_phi_chi_square(record_frame)
    return record_frame, total_or, total_log_or, is_edge_series


# =============================================================================
# Main analysis entry point
# =============================================================================

def analyze_causal_sequence_py(
    df_in: Union[str, pd.DataFrame],
    *,
    force_outcome: int,
    snomed_relationship_path: Optional[str] = None,
    calibration_table: Optional[Union[str, os.PathLike, pd.DataFrame]] = None,
    calibration_prior_scale: Optional[str] = None,
    target_id: Optional[Any] = None,
    pref_override: Optional[float] = None,
    debug_total_effect: bool = False,
    noisy_or_zero_threshold: float = NOISY_OR_ZERO_THRESHOLD,
    global_temporal_order: Optional[
        Union[pd.Series, pd.DataFrame, Dict[int, Any]]
    ] = None,
    global_temporal_order_source: Optional[str] = None,
    temporal_order_db_path: Optional[str] = None,
    temporal_order_table: str = TEMPORAL_ORDER_TABLE,
    require_global_temporal_order: bool = True,
    pairwise_stream_db: Optional[Union[str, "sqlite3.Connection"]] = None,
    pairwise_block_reader: Optional[Callable[[List[int], List[int]], pd.DataFrame]] = None,
    outcome_prior_counts: Optional[Tuple[float, float]] = None,
    pairwise_stream_edge_table: str = EDGE_TABLE,
    pairwise_stream_concept_table: str = CONCEPT_TABLE,
    pairwise_stream_chunk_size: Optional[int] = None,
    pairwise_stream_verbose: bool = False,
    outcome_rows: Optional[pd.DataFrame] = None,
    outcome_rows_prepared: bool = False,
    preprocessed: bool = False,
    preprocessed_exclusion_counts: Optional[Dict[str, int]] = None,
    chi_square_critical: float = CHI_SQUARE_CRITICAL,
    net_count_all_targets: bool = NET_COUNT_ALL_TARGETS,
    large_phi_filter: bool = LARGE_PHI_FILTER,
    net_count_hierarchy_filter: bool = NET_COUNT_HIERARCHY_FILTER,
    small_sample_probability: bool = False,
    probability_pairwise_df: Optional[pd.DataFrame] = None,
    probability_cluster_phi_threshold: Optional[float] = 0.2,
    probability_observable_predictors: Optional[Iterable[int]] = None,
    probability_allow_mixed_denominators: bool = True,
) -> Dict[str, Any]:
    """
    DEMI v24 analysis.

    Large targets use noisy-OR for indirect effects.
    Small targets use phi chi-square net counts, including zero-cell rows.
    Large targets remove below-threshold phi predictors before noisy-OR.
    Net-count scores need neither pairwise data nor temporal order. The
    experimental opt-in probability model additionally needs pairwise phi for
    every head-to-candidate clustering decision. Temporal order is not required.
    Unsupported probability estimates are recorded as unavailable without
    discarding the signed-count model.

    The DB v6 order table supplies precomputed Bradley–Terry scores. Callers
    can also supply previously fitted scores for frozen validation.
    ``pairwise_stream_db`` processes large-target
    predictor pairs one database block at a time. ``outcome_rows`` and
    ``preprocessed`` support this narrow pairwise-data path; these options
    change data movement only, not DEMI selection, effects, or scoring.
    Alternatively supply a directed pairwise block reader. Explicit outcome
    prior counts determine the scoring branch and prior for an edge subset.
    An empty temporal_order_db_path disables SQLite temporal-order discovery.

    copula_ridge, copula_schur_threshold, and phi_matrix_df are intentionally
    absent because noisy-OR does not invert a mediator matrix.
    """
    outcome    = int(force_outcome)
    target_key = str(target_id if target_id is not None else outcome)
    if outcome_rows is not None and not preprocessed:
        raise ValueError(
            "Separate outcome_rows require preprocessed=True so predictor "
            "eligibility and hierarchy exclusions are not applied inconsistently."
        )
    if pairwise_stream_db is not None and pairwise_block_reader is not None:
        raise ValueError("Supply one pairwise streaming source.")
    if pairwise_stream_db is not None and (outcome_rows is None or not preprocessed):
        raise ValueError(
            "pairwise_stream_db requires separate outcome_rows and "
            "preprocessed=True."
        )

    df, preparation_counts = _prepare_demi_dataframe_v23(
        df_in,
    )

    if outcome_rows is None:
        raw_outcome_rows = df[df["target_concept_code_int"] == outcome].copy()
    else:
        raw_outcome_rows = outcome_rows.copy(deep=False)
        for column in ("target_concept_code_int", "concept_code_int"):
            if column not in raw_outcome_rows.columns:
                raise KeyError(f"outcome_rows is missing required column: {column!r}")
    if outcome_prior_counts is None:
        outcome_prevalence, _, n_outcome_positive, n_outcome_negative = (
            _compute_outcome_prevalence(raw_outcome_rows, pref_override=pref_override)
        )
    else:
        counts = np.asarray(outcome_prior_counts, dtype=float)
        if (counts.shape != (2,) or not np.isfinite(counts).all()
                or (counts < 0).any() or (counts != np.floor(counts)).any()
                or counts.sum() <= 0):
            raise ValueError("Invalid paired target counts.")
        n_outcome_positive, n_outcome_negative = map(float, counts)
        outcome_prevalence = (
            float(pref_override) if pref_override is not None
            else n_outcome_positive / (n_outcome_positive + n_outcome_negative)
        )

    n_cases_for_selection = int(n_outcome_positive) if n_outcome_positive is not None else 0
    N_target_total = (
        int(n_outcome_positive + n_outcome_negative)
        if n_outcome_positive is not None and n_outcome_negative is not None
        else 0
    )
    sample_type = "small" if n_cases_for_selection < SMALL_THRESHOLD else "large"
    use_net_count = sample_type == "small" or bool(net_count_all_targets)
    if not np.isfinite(chi_square_critical) or chi_square_critical < 0:
        raise ValueError("chi_square_critical must be finite and nonnegative.")

    if not preprocessed and snomed_relationship_path and _is_sqlite_db_path(snomed_relationship_path):
        members = _v6_group_members(str(snomed_relationship_path), outcome, target_key)
        if members:
            df = df.assign(_demi_target_group_member=df["concept_code_int"].isin(members))

    if preprocessed:
        exclusion_counts = {
            "n_qa_excluded":             0,
            "n_target_lineage_excluded": 0,
            "n_rollup_snomed":           0,
            "n_rollup_pattern":          0,
            "n_rollup_excluded":         0,
            "n_degenerate_marginal": preparation_counts.get("n_degenerate_marginal", 0),
        }
        if preprocessed_exclusion_counts:
            for key, value in preprocessed_exclusion_counts.items():
                if key not in exclusion_counts:
                    continue
                if key == "n_degenerate_marginal":
                    exclusion_counts[key] += int(value or 0)
                else:
                    exclusion_counts[key] = int(value or 0)
    elif sample_type == "large":
        df, exclusion_counts = _apply_large_rollup_exclusion(
            df,
            outcome=outcome,
            snomed_relationship_path=snomed_relationship_path,
            target_code=target_key,
        )
        exclusion_counts["n_degenerate_marginal"] = preparation_counts.get(
            "n_degenerate_marginal", 0
        )
    elif use_net_count and net_count_hierarchy_filter:
        df, exclusion_counts = _apply_net_count_hierarchy_exclusion(
            df, outcome=outcome, snomed_relationship_path=snomed_relationship_path, target_code=target_key)
        exclusion_counts["n_degenerate_marginal"] = preparation_counts.get("n_degenerate_marginal", 0)
    else:
        exclusion_counts = {
            "n_qa_excluded":             0,
            "n_target_lineage_excluded": 0,
            "n_rollup_snomed":           0,
            "n_rollup_pattern":          0,
            "n_rollup_excluded":         0,
            "n_degenerate_marginal": preparation_counts.get("n_degenerate_marginal", 0),
        }

    # Total-effect orientation and effect-source auditing are outcome-edge
    # operations.  Preparing every mediator-to-mediator row is redundant and
    # becomes prohibitive for large targets (tens of millions of
    # pairwise rows). Pairwise noisy-OR calculations resolve stored raw phi in
    # vector form, with the same row-level count fallback when phi is missing.
    if outcome_rows is None:
        raw_outcome_rows = df[df["target_concept_code_int"] == outcome].copy()
    if outcome_rows_prepared:
        required_prepared = {
            "_db_total_or", "_db_total_log_or", "_db_total_abs_log",
            "_db_phi", "_db_phi_abs", "_db_phi_rank", "_db_direction",
            "_db_effect_source",
        }
        missing_prepared = required_prepared - set(raw_outcome_rows.columns)
        if missing_prepared:
            raise KeyError(
                "outcome_rows_prepared=True but prepared columns are missing: "
                f"{sorted(missing_prepared)}"
            )
        prepared_outcome_rows = raw_outcome_rows.copy(deep=False)
    else:
        prepared_outcome_rows = prepare_db_direct_effects(
            raw_outcome_rows,
            sample_type=sample_type,
        )
    outcome_effect_rows = prepared_outcome_rows[
        prepared_outcome_rows["concept_code_int"] != outcome
    ].copy()
    effect_source_counts = (
        outcome_effect_rows["_db_effect_source"].value_counts(dropna=False).to_dict()
        if "_db_effect_source" in outcome_effect_rows.columns else {}
    )
    total_effect_source_counts = (
        outcome_effect_rows["_db_total_effect_source"].value_counts(dropna=False).to_dict()
        if "_db_total_effect_source" in outcome_effect_rows.columns else {}
    )
    phi_source_counts = (
        outcome_effect_rows["_db_phi_source"].value_counts(dropna=False).to_dict()
        if "_db_phi_source" in outcome_effect_rows.columns else {}
    )
    value_source_columns = {
        "total_effects": "_db_total_effects_source",
        "total_effects_log": "_db_total_effects_log_source",
        "total_effects_abs": "_db_total_effects_abs_source",
        "phi": "_db_phi_source",
        "phi_abs": "_db_phi_abs_source",
        "phi_rank": "_db_phi_rank_source",
        "direction": "_db_direction_source",
    }
    value_source_counts = {
        value_name: (
            outcome_effect_rows[source_column]
            .value_counts(dropna=False)
            .to_dict()
            if source_column in outcome_effect_rows.columns else {}
        )
        for value_name, source_column in value_source_columns.items()
    }
    direction_disagreement_count = int(
        outcome_effect_rows.get(
            "_db_direction_disagreement",
            pd.Series(False, index=outcome_effect_rows.index),
        ).fillna(False).astype(bool).sum()
    )
    total_effect_orientation_counts = (
        outcome_effect_rows["_db_total_effect_orientation_source"]
        .value_counts(dropna=False)
        .to_dict()
        if "_db_total_effect_orientation_source" in outcome_effect_rows.columns
        else {}
    )
    n_total_effects_reoriented = int(
        outcome_effect_rows.get(
            "_db_total_effect_was_reoriented",
            pd.Series(False, index=outcome_effect_rows.index),
        )
        .fillna(False)
        .astype(bool)
        .sum()
    )

    edge_index           = _build_edge_index(df)
    outcome_effect_index = _build_edge_index(prepared_outcome_rows)

    candidate_ids = sorted(set(int(x) for x in prepared_outcome_rows["concept_code_int"].dropna()) - {outcome})
    feature_records, total_or, total_log_or, is_edge_series = _build_outcome_feature_records(
        candidate_ids, outcome, outcome_effect_index,
        debug_total_effect=debug_total_effect, sample_type=sample_type)
    selected_features = select_features(
        feature_records, n_cases_for_selection,
        sample_type="small" if use_net_count else sample_type, verbose=False,
        chi_square_critical=chi_square_critical, large_phi_filter=False)
    n_dead_zone_removed = 0
    if not use_net_count and large_phi_filter and not selected_features.empty:
        chi = pd.to_numeric(selected_features["chi_square"], errors="coerce").to_numpy(dtype=float)
        passes = np.isfinite(chi) & (chi > float(chi_square_critical))
        n_dead_zone_removed = int((~passes).sum())
        selected_features = selected_features[passes].reset_index(drop=True)
    if use_net_count and not selected_features.empty:
        selected_features["net_count_weight"] = _net_count_weights(
            selected_features["phi"], selected_features["chi_square"], chi_square_critical=chi_square_critical)
        selected_features["chi_square_critical"] = float(chi_square_critical)
    selected_set = set(int(x) for x in selected_features["predictor_int"]) if not selected_features.empty else set()
    event_ids = selected_set | {outcome}
    if use_net_count or not selected_set:
        temporal_order = sorted(selected_set) + [outcome]
        sorted_scores = pd.Series(dtype=float)
        n_temporal_order_missing = 0
        temporal_order_source = "not_required_net_count" if use_net_count else "no_selected_predictors"
    else:
        temporal_order_source = str(global_temporal_order_source or "provided_global_table_values")
        if global_temporal_order is None and temporal_order_db_path != "":
            order_db = temporal_order_db_path or pairwise_stream_db or DEMI_DB_PATH
            if order_db is not None:
                try:
                    global_temporal_order = fetch_global_temporal_order(
                        order_db, sorted(selected_set),
                        temporal_order_table=temporal_order_table,
                        strict=require_global_temporal_order,
                    )
                except (sqlite3.Error, pd.errors.DatabaseError) as error:
                    raise MissingGlobalTemporalOrderError(
                        f"Cannot read stored temporal scores from {temporal_order_table}."
                    ) from error
                temporal_order_source = f"sqlite:{temporal_order_table}"
        if global_temporal_order is None or len(global_temporal_order) == 0:
            raise MissingGlobalTemporalOrderError(
                "Supply precomputed global_temporal_order or a configured "
                "SQLite database with stored temporal scores."
            )
        sorted_scores, temporal_order, n_temporal_order_missing = _compute_global_temporal_order(
            event_ids, outcome, global_temporal_order, strict=require_global_temporal_order,
        )
    all_nodes = temporal_order[:-1]
    nodes = all_nodes

    selected_features = (
        selected_features.set_index("predictor_int", drop=False)
        .reindex(nodes)
        .dropna(subset=["predictor_int"])
        .reset_index(drop=True)
        if not selected_features.empty
        else selected_features
    )

    if use_net_count and not selected_features.empty:
        selected_direction = dict(
            zip(
                selected_features["predictor_int"].astype(int),
                _small_sample_present_score_weights(selected_features).astype(int),
            )
        )
    else:
        selected_direction = (
            selected_features.set_index("predictor_int")["direction"].astype(int).to_dict()
            if not selected_features.empty else {}
        )
    positive_predictors  = [int(p) for p in nodes if selected_direction.get(int(p), 0) == +1]
    protective_predictors = [int(p) for p in nodes if selected_direction.get(int(p), 0) == -1]

    pairwise_diagnostics: Dict[str, Any] = {
        "pairwise_processing_mode": "not_required_net_count",
        "pairwise_chunk_size": None,
        "pairwise_chunk_count": 0,
        "pairwise_query_count": 0,
        "pairwise_rows_fetched": 0,
        "pairwise_rows_after_qa": 0,
        "pairwise_directed_edges_indexed": 0,
        "pairwise_pairs_used": 0,
        "pairwise_pairs_without_edge": 0,
        "pairwise_peak_block_rows": 0,
        "pairwise_degenerate_rows_excluded": 0,
    }
    if not use_net_count:
        # Large targets use noisy-OR indirect effect instead of Gaussian copula.
        if pairwise_stream_db is not None or pairwise_block_reader is not None:
            (
                direct_log_or_z1,
                direct_log_or_z0,
                pairwise_diagnostics,
            ) = _run_noisy_or_direct_effects_streaming(
                pairwise_stream_db,
                nodes,
                temporal_order,
                outcome,
                outcome_effect_index,
                total_log_or,
                edge_table=pairwise_stream_edge_table,
                concept_table=pairwise_stream_concept_table,
                chunk_size=pairwise_stream_chunk_size,
                zero_threshold=noisy_or_zero_threshold,
                verbose=pairwise_stream_verbose,
                pairwise_block_reader=pairwise_block_reader,
            )
            exclusion_counts["n_degenerate_marginal"] = int(
                exclusion_counts.get("n_degenerate_marginal", 0)
            ) + int(
                pairwise_diagnostics.get(
                    "pairwise_degenerate_rows_excluded",
                    0,
                )
            )
        else:
            direct_log_or_z1, direct_log_or_z0 = _run_noisy_or_direct_effects(
                nodes, temporal_order, outcome, edge_index, total_log_or,
                zero_threshold=noisy_or_zero_threshold,
                outcome_edge_index=outcome_effect_index,
            )
            pairwise_diagnostics = {
                "pairwise_processing_mode": "materialized_dataframe",
                "pairwise_chunk_size": None,
                "pairwise_chunk_count": 1 if len(df) else 0,
                "pairwise_query_count": None,
                "pairwise_rows_fetched": int(
                    len(df) + preparation_counts.get("n_degenerate_marginal", 0)
                ),
                "pairwise_rows_after_qa": int(len(df)),
                "pairwise_directed_edges_indexed": int(len(edge_index)),
                "pairwise_pairs_used": None,
                "pairwise_pairs_without_edge": None,
                "pairwise_peak_block_rows": int(len(df)),
                "pairwise_degenerate_rows_excluded": int(
                    preparation_counts.get("n_degenerate_marginal", 0)
                ),
            }
        direct_effect_method = SCORING_RULE_DIRECT_EFFECTS
    else:
        direct_log_or_z1     = pd.Series(np.nan, index=nodes, dtype=float)
        direct_log_or_z0     = pd.Series(np.nan, index=nodes, dtype=float)
        direct_effect_method = SCORING_RULE_NET_COUNT

    if not selected_features.empty:
        selected_features["direct_log_or_z1"] = (
            selected_features["predictor_int"].map(direct_log_or_z1.to_dict()).astype(float)
        )
        selected_features["direct_log_or_z0"] = (
            selected_features["predictor_int"].map(direct_log_or_z0.to_dict()).astype(float)
        )
        selected_features["direct_log_or_delta"] = (
            selected_features["direct_log_or_z1"]
            - selected_features["direct_log_or_z0"]
        )
        selected_features["direct_or_z1"] = _finite_or_array_from_log_or(
            selected_features["direct_log_or_z1"]
        )
        selected_features["sample_type"]    = sample_type

    p_marginal = (
        float(n_outcome_positive) / float(n_outcome_positive + n_outcome_negative)
        if (
            n_outcome_positive is not None
            and n_outcome_negative is not None
            and n_outcome_positive + n_outcome_negative > 0
        )
        else 0.5
    )
    p_marginal   = float(pref_override) if pref_override is not None else p_marginal
    p_marginal   = min(max(p_marginal, 1e-12), 1.0 - 1e-12)
    prior_odds     = p_marginal / (1.0 - p_marginal)
    prior_log_odds = float(np.log(prior_odds))

    calibration_status = "missing" if use_net_count else "not_used_weighted_logistic"
    calibration = (
        read_calibration(
            int(outcome) if isinstance(calibration_table, (str, os.PathLike))
            and _is_sqlite_db_path(str(calibration_table)) else target_key,
            calibration_table, prior_scale=calibration_prior_scale,
        )
        if use_net_count and calibration_table is not None else None
    )
    if calibration is not None:
        calibration_status = "read_from_table"

    probability_model = None

    # DEMI direct-effect change when a measured predictor changes from Z=0 to
    # Z=1. This is an effect contrast, not a fitted regression coefficient.
    direct_log_or_delta_series = direct_log_or_z1 - direct_log_or_z0

    effect_df = pd.DataFrame({
        "predictor_int": [int(p) for p in nodes],
        "direction": [
            +1 if p in positive_predictors else -1 if p in protective_predictors else 0
            for p in nodes
        ],
        "total_or": total_or.reindex(nodes).values,
        "total_log_or": total_log_or.reindex(nodes).values,
        "direct_log_or_z1": direct_log_or_z1.reindex(nodes).values,
        "direct_log_or_z0": direct_log_or_z0.reindex(nodes).values,
        "direct_log_or_delta": direct_log_or_delta_series.reindex(nodes).values,
        "direct_or_z1": _finite_or_array_from_log_or(
            direct_log_or_z1.reindex(nodes).values
        ),
        "is_edge": is_edge_series.reindex(nodes).fillna(False).values,
        "group": [
            "K+" if p in positive_predictors
            else "K-" if p in protective_predictors
            else "neutral"
            for p in nodes
        ],
    })

    if not effect_df.empty:
        sf_index = selected_features.set_index("predictor_int")
        for column in ("phi", "chi_square", "net_count_weight"):
            if column in sf_index.columns:
                effect_df[column] = effect_df["predictor_int"].map(sf_index[column])
    effect_df["scoring_rule"] = direct_effect_method
    effect_df["chi_square_critical"] = float(chi_square_critical)
    effect_df["large_phi_filter"] = bool(large_phi_filter and not use_net_count)
    effect_df["net_count_hierarchy_filter"] = bool(net_count_hierarchy_filter)

    def predict_score(patient_events, measured_features=None):
        return predict_score_only(selected_features, patient_events, measured_features)

    def predict_proba(patient_events, measured_features=None, *, prior_probability=None):
        pred, _ = predict_patient(
            selected_features, patient_events, calibration, measured_features,
            probability_model=probability_model, prior_probability=prior_probability,
            prior_log_odds=prior_log_odds, scoring_rule=direct_effect_method)
        return pred

    k_to_total = pd.DataFrame({
        "target_concept_code_int": outcome,
        "concept_code_int": [int(p) for p in nodes],
        "total": total_or.reindex(nodes).values,
        "total_log_or": total_log_or.reindex(nodes).values,
        "direct_log_or_z1": direct_log_or_z1.reindex(nodes).values,
        "direct_log_or_z0": direct_log_or_z0.reindex(nodes).values,
        "direct_log_or_delta": direct_log_or_delta_series.reindex(nodes).values,
        "direction": [
            +1 if p in positive_predictors else -1 if p in protective_predictors else 0
            for p in nodes
        ],
        "is_edge": is_edge_series.reindex(nodes).fillna(False).values,
        "group": [
            "K+" if p in positive_predictors
            else "K-" if p in protective_predictors
            else "neutral"
            for p in nodes
        ],
    })

    result = {
        "version":               "DEMI_v24",
        "updated_date": "2026-12-12",
        "pairwise_policy_version": PAIRWISE_POLICY_VERSION,
        "sample_type":           sample_type,
        "small_threshold":       SMALL_THRESHOLD,
        "noisy_or_applied":      bool(not use_net_count),
        "scoring_rule":          direct_effect_method,
        "chi_square_critical": float(chi_square_critical),
        "large_phi_filter": bool(large_phi_filter and not use_net_count),
        "net_count_hierarchy_filter": bool(net_count_hierarchy_filter),
        "n_dead_zone_removed": n_dead_zone_removed,
        "n_net_count_votes": int((selected_features.get("net_count_weight", pd.Series(dtype=float)) != 0).sum()) if use_net_count else None,
        "direct_effect_method":  direct_effect_method,
        **pairwise_diagnostics,
        "temporal_order_source": temporal_order_source,
        "temporal_order_table":  temporal_order_table,
        "n_temporal_order_missing": int(n_temporal_order_missing),
        "effect_source":         "db_direct_with_per_value_count_fallback",
        "effect_source_counts":  effect_source_counts,
        "total_effect_source_counts": total_effect_source_counts,
        "value_source_counts":   value_source_counts,
        "total_effects_source_counts": value_source_counts["total_effects"],
        "total_effects_log_source_counts": value_source_counts["total_effects_log"],
        "total_effects_abs_source_counts": value_source_counts["total_effects_abs"],
        "phi_abs_source_counts": value_source_counts["phi_abs"],
        "phi_rank_source_counts": value_source_counts["phi_rank"],
        "direction_source_counts": value_source_counts["direction"],
        "direction_disagreement_count": direction_disagreement_count,
        "total_effect_orientation_counts": total_effect_orientation_counts,
        "n_total_effects_reoriented": n_total_effects_reoriented,
        "phi_source":            "db_direct_with_per_value_count_fallback",
        "phi_source_counts":     phi_source_counts,
        "db_direct_strict_effects": DB_DIRECT_STRICT_EFFECTS,
        "db_effects_only":       False,
        "per_value_source_labels": True,
        "sorted_scores":         sorted_scores,
        "temporal_order":        temporal_order,
        "feature_records":       feature_records,
        "selected_features":     selected_features,
        "positive_predictors":   positive_predictors,
        "protective_predictors": protective_predictors,
        "total_or":              total_or,
        "total_log_or":          total_log_or,
        "effect_schema":         "demi_native_v1",
        "direct_log_or_z1":      direct_log_or_z1,
        "direct_log_or_z0":      direct_log_or_z0,
        "direct_or_z1": pd.Series(_finite_or_array_from_log_or(direct_log_or_z1), index=direct_log_or_z1.index),
        "direct_log_or_delta":   direct_log_or_delta_series.reindex(nodes),
        "effect_df":             effect_df,
        "prior_log_odds":        prior_log_odds,
        "prior_odds":            prior_odds,
        "baseline_probability":  p_marginal,
        "calibration":           calibration,
        "calibration_status":    calibration_status,
        "probability_model":     probability_model,
        "probability_requested": bool(small_sample_probability and sample_type == "small"),
        "probability_error_code": None,
        "probability_error": None,
        "probability_diagnostics": {},
        "probability_status": (
            probability_model.get("status", "available") if probability_model is not None
            else "available" if not use_net_count or calibration is not None else "not_requested"
        ),
        "probability_failure_reason": (
            probability_model.get("failure_reason") if probability_model is not None
            else None
        ),
        "probability_method": (
            probability_model["method"] if probability_model
            else "legacy_three_anchor" if use_net_count else "prior_log_odds_plus_score"
        ),
        "prior_log_odds_applied": not use_net_count,
        "prior_source": "pref_override" if pref_override is not None else "target_counts",
        "calibration_prior": float(calibration["prior"]) if calibration is not None else None,
        "calibration_table_columns": DEMI_V23_CALIBRATION_TABLE_COLUMNS,
        "n_factors_or_gt1":      int(len(positive_predictors)),
        "n_factors_or_lt1":      int(len(protective_predictors)),
        "outcome_prevalence":    outcome_prevalence,
        "n_outcome_positive":    n_outcome_positive,
        "n_outcome_negative":    n_outcome_negative,
        "n_qa_excluded":         exclusion_counts["n_qa_excluded"],
        "n_target_lineage_excluded": exclusion_counts.get("n_target_lineage_excluded", 0),
        "n_rollup_excluded":     exclusion_counts["n_rollup_excluded"],
        "n_rollup_snomed":       exclusion_counts["n_rollup_snomed"],
        "n_rollup_pattern":      exclusion_counts["n_rollup_pattern"],
        "n_degenerate_marginal": exclusion_counts.get("n_degenerate_marginal", 0),
        "score_predictors": nodes,
        "predict_score":    predict_score,
        "predict_proba":    predict_proba,
        "k_to_total":       k_to_total,
    }
    if small_sample_probability and sample_type == "small":
        attach_small_sample_probability(
            result, pairwise_df=probability_pairwise_df, prior_probability=pref_override,
            cluster_phi_threshold=probability_cluster_phi_threshold,
            observable_predictors=probability_observable_predictors,
            allow_mixed_denominators=probability_allow_mixed_denominators,
        )
    return result


# STANDALONE ANALYSIS PATH: supply count relationships and use the stored v6 order.
def run_demi(
    df_in: Union[str, pd.DataFrame],
    *,
    force_outcome: int,
    snomed_relationship_path: Optional[str] = None,
    calibration_table: Optional[Union[str, os.PathLike, pd.DataFrame]] = None,
    calibration_prior_scale: Optional[str] = None,
    target_id: Optional[Any] = None,
    pref_override: Optional[float] = None,
    debug_total_effect: bool = False,
    noisy_or_zero_threshold: float = NOISY_OR_ZERO_THRESHOLD,
    global_temporal_order: Optional[
        Union[pd.Series, pd.DataFrame, Dict[int, Any]]
    ] = None,
    global_temporal_order_source: Optional[str] = None,
    temporal_order_db_path: Optional[str] = None,
    temporal_order_table: str = TEMPORAL_ORDER_TABLE,
    require_global_temporal_order: bool = True,
    pairwise_stream_db: Optional[Union[str, "sqlite3.Connection"]] = None,
    pairwise_block_reader: Optional[Callable[[List[int], List[int]], pd.DataFrame]] = None,
    outcome_prior_counts: Optional[Tuple[float, float]] = None,
    pairwise_stream_edge_table: str = EDGE_TABLE,
    pairwise_stream_concept_table: str = CONCEPT_TABLE,
    pairwise_stream_chunk_size: Optional[int] = None,
    pairwise_stream_verbose: bool = False,
    outcome_rows: Optional[pd.DataFrame] = None,
    outcome_rows_prepared: bool = False,
    preprocessed: bool = False,
    preprocessed_exclusion_counts: Optional[Dict[str, int]] = None,
    chi_square_critical: float = CHI_SQUARE_CRITICAL,
    net_count_all_targets: bool = NET_COUNT_ALL_TARGETS,
    large_phi_filter: bool = LARGE_PHI_FILTER,
    net_count_hierarchy_filter: bool = NET_COUNT_HIERARCHY_FILTER,
    small_sample_probability: bool = False,
    probability_pairwise_df: Optional[pd.DataFrame] = None,
    probability_cluster_phi_threshold: Optional[float] = 0.2,
    probability_observable_predictors: Optional[Iterable[int]] = None,
    probability_allow_mixed_denominators: bool = True,
) -> Dict[str, Any]:
    """
    Convenience wrapper for DEMI v24.

    Noisy-OR does not use copula_ridge, copula_schur_threshold, or phi_matrix_df.
    """
    return analyze_causal_sequence_py(
        df_in,
        force_outcome=force_outcome,
        snomed_relationship_path=snomed_relationship_path,
        calibration_table=calibration_table,
        calibration_prior_scale=calibration_prior_scale,
        target_id=target_id,
        pref_override=pref_override,
        debug_total_effect=debug_total_effect,
        noisy_or_zero_threshold=noisy_or_zero_threshold,
        global_temporal_order=global_temporal_order,
        global_temporal_order_source=global_temporal_order_source,
        temporal_order_db_path=temporal_order_db_path,
        temporal_order_table=temporal_order_table,
        require_global_temporal_order=require_global_temporal_order,
        pairwise_stream_db=pairwise_stream_db,
        pairwise_block_reader=pairwise_block_reader,
        outcome_prior_counts=outcome_prior_counts,
        pairwise_stream_edge_table=pairwise_stream_edge_table,
        pairwise_stream_concept_table=pairwise_stream_concept_table,
        pairwise_stream_chunk_size=pairwise_stream_chunk_size,
        pairwise_stream_verbose=pairwise_stream_verbose,
        outcome_rows=outcome_rows,
        outcome_rows_prepared=outcome_rows_prepared,
        preprocessed=preprocessed,
        preprocessed_exclusion_counts=preprocessed_exclusion_counts,
        chi_square_critical=chi_square_critical,
        net_count_all_targets=net_count_all_targets,
        large_phi_filter=large_phi_filter,
        net_count_hierarchy_filter=net_count_hierarchy_filter,
        small_sample_probability=small_sample_probability,
        probability_pairwise_df=probability_pairwise_df,
        probability_cluster_phi_threshold=probability_cluster_phi_threshold,
        probability_observable_predictors=probability_observable_predictors,
        probability_allow_mixed_denominators=probability_allow_mixed_denominators,
    )


# =============================================================================
# Public API
# =============================================================================
__all__ = [
    "SNOMEDHierarchy",
    "SMALL_THRESHOLD",
    "CHI_SQUARE_CRITICAL_DEFAULT", "CHI_SQUARE_CRITICAL",
    "NET_COUNT_ALL_TARGETS", "NET_COUNT_HIERARCHY_FILTER", "LARGE_PHI_FILTER",
    "SCORING_RULE_NET_COUNT", "SCORING_RULE_DIRECT_EFFECTS",
    "DB_DIRECT_STRICT_EFFECTS",
    "DB_EFFECTS_ONLY",
    "TEMPORAL_ORDER_TABLE",
    "NOISY_OR_PAIRWISE_COLUMNS",
    "NOISY_OR_ZERO_THRESHOLD",
    "DEMI_V23_CALIBRATION_TABLE_COLUMNS",
    # OR formula
    "v23_or_value_and_direction",
    "v23_or_large",
    "v23_or_small",
    "compute_or_v23_scalar",
    "compute_or_vectorized",
    "prepare_db_direct_effects",
    "build_feature_records",
    # Feature selection
    "select_features",
    # Calibration
    "read_calibration",
    "three_anchor_transform",
    # Scoring
    "predict_score_only",
    "predict_patient",
    "poisson_count_probability",
    "build_small_sample_probability_model",
    "SmallSampleProbabilityDataError",
    "SmallSampleProbabilityInputError",
    "attach_small_sample_probability",
    "restrict_small_sample_probability_model",
    "predict_small_sample_probability",
    # Pipeline
    "analyze_causal_sequence_py",
    "run_demi",
    # DB helpers
    "fetch_demi_subgraph_for_events",
    "fetch_demi_subgraph_by_ints",
    "fetch_demi_subgraph_two_sided_chunked",
    "fetch_demi_subgraph_rectangular_chunked",
    "fetch_global_temporal_order",
    # Internal (exported for testing)
    "_phi_coefficient",
    "_phi_to_log_or",
    "_compute_T0",
    "_get_score_weights",
    "_noisy_or_indirect_weight",
    "_run_noisy_or_direct_effects",
    "_run_noisy_or_direct_effects_streaming",
    "_run_noisy_or_direct_effects_reference",
]
