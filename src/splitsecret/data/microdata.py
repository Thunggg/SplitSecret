"""Real population microdata loaders for IPUMS Vietnam 2019 and ACS PUMS California 2024.

File paths and column names match ``data_raw/DATA_MANIFEST.md``:
- IPUMS Vietnam 2019: ``data_raw/ipums_vn/ipumsi_00001.csv.gz`` + ``ipumsi_00001.xml`` (DDI) / ``ipumsi_00001.cbk``
- ACS PUMS California 2024: ``data_raw/pums/psam_p06.csv``
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from splitsecret.data.schemas import Cell, Population
from splitsecret.data.taxonomy import (
    CANONICAL_QI_ATTRS,
    UNKNOWN_VALUE,
    coarsen,
    make_hierarchy_token,
    map_ipums_educvn_to_standard,
    map_ipums_empstat,
    map_ipums_marst_to_levels,
    map_pums_esr_to_empstat,
    map_pums_indp_to_indgen,
    map_pums_mar_to_levels,
    map_pums_occp_to_isco,
    map_pums_schl_to_standard,
    vn_geo1_macro_region,
)

DEFAULT_DATA_RAW = Path(__file__).resolve().parents[3] / "data_raw"

IPUMS_DDI_NS = {"ddi": "ddi:codebook:2_5"}

IPUMS_REQUIRED_COLS: tuple[str, ...] = (
    "URBAN",
    "GEO1_VN",
    "GEO2_VN",
    "PERWT",
    "AGE",
    "SEX",
    "MARST",
    "ETHNICVN",
    "EDATTAIN",
    "EDUCVN",
    "EMPSTAT",
    "OCCISCO",
    "OCC",
    "INDGEN",
)

PUMS_REQUIRED_COLS: tuple[str, ...] = (
    "PUMA",
    "STATE",
    "PWGTP",
    "AGEP",
    "SEX",
    "MAR",
    "SCHL",
    "OCCP",
    "INDP",
    "ESR",
)


@dataclass
class IPUMSCodebook:
    """Decoded variable-value label mapping parsed from IPUMS DDI XML or CBK."""

    categories: dict[str, dict[int, str]]
    var_labels: dict[str, str]

    @classmethod
    def from_xml(cls, xml_path: Path) -> IPUMSCodebook:
        """Parse variable categories from an IPUMS DDI 2.5 XML file."""
        tree = ET.parse(xml_path)
        root = tree.getroot()
        categories: dict[str, dict[int, str]] = {}
        var_labels: dict[str, str] = {}
        for var in root.findall(".//ddi:var", IPUMS_DDI_NS):
            name = var.attrib.get("name", "").strip()
            if not name:
                continue
            var_labels[name] = var.findtext("ddi:labl", default="", namespaces=IPUMS_DDI_NS).strip()
            cat_map: dict[int, str] = {}
            for cat in var.findall("ddi:catgry", IPUMS_DDI_NS):
                raw_val = cat.findtext("ddi:catValu", default="", namespaces=IPUMS_DDI_NS).strip()
                lbl = cat.findtext("ddi:labl", default="", namespaces=IPUMS_DDI_NS).strip()
                if not raw_val:
                    continue
                try:
                    cat_map[int(raw_val)] = lbl
                except ValueError:
                    continue
            categories[name] = cat_map
        return cls(categories=categories, var_labels=var_labels)

    @classmethod
    def from_cbk(cls, cbk_path: Path) -> IPUMSCodebook:
        """Fallback parser for IPUMS ``.cbk`` text codebook files."""
        categories: dict[str, dict[int, str]] = {}
        var_labels: dict[str, str] = {}
        current_var: str | None = None
        var_header_re = re.compile(r"^([A-Z0-9_]{2,15})\s{2,}(.+)$")
        cat_line_re = re.compile(r"^(\d{1,12})\s{2,}(.+)$")
        for line in cbk_path.read_text(encoding="utf-8", errors="replace").splitlines():
            m_var = var_header_re.match(line)
            if m_var and not line[0].isdigit():
                name = m_var.group(1).strip()
                if name not in ("RECTYPE", "Variable"):
                    current_var = name
                    var_labels[name] = m_var.group(2).strip()
                    categories.setdefault(name, {})
                    continue
            if current_var:
                m_cat = cat_line_re.match(line)
                if m_cat:
                    categories[current_var][int(m_cat.group(1))] = m_cat.group(2).strip()
        return cls(categories=categories, var_labels=var_labels)

    @classmethod
    def load(cls, ipums_dir: Path) -> IPUMSCodebook:
        """Load DDI XML if available, otherwise fall back to ``.cbk``."""
        xml_files = sorted(ipums_dir.glob("*.xml"))
        if xml_files:
            return cls.from_xml(xml_files[0])
        cbk_files = sorted(ipums_dir.glob("*.cbk"))
        if cbk_files:
            return cls.from_cbk(cbk_files[0])
        raise FileNotFoundError(f"No IPUMS DDI .xml or .cbk metadata file found in {ipums_dir}")

    def decode(self, var_name: str, code: Any, default: str = UNKNOWN_VALUE) -> str:
        """Decode an integer/float category code to its codebook label."""
        if code is None or (isinstance(code, float) and np.isnan(code)):
            return default
        try:
            key = int(code)
        except (TypeError, ValueError):
            return default
        return self.categories.get(var_name, {}).get(key, default)


@dataclass
class JointMicrodataTable:
    """Weighted microdata table supporting fast joint support and sampling queries."""

    df: pd.DataFrame
    weight_col: str = "weight"
    qi_columns: tuple[str, ...] = CANONICAL_QI_ATTRS
    source: str = "unknown"

    def __post_init__(self) -> None:
        if self.weight_col not in self.df.columns:
            raise ValueError(f"Missing weight column {self.weight_col!r}")
        if (self.df[self.weight_col] < 0).any():
            raise ValueError("Microdata weights must be non-negative")

    def __len__(self) -> int:
        return len(self.df)

    def total_weight(self) -> float:
        """Return total weighted population size."""
        return float(self.df[self.weight_col].sum())

    def _mask(self, predicates: Mapping[str, Any]) -> pd.Series:
        mask = pd.Series(True, index=self.df.index)
        for col, val in predicates.items():
            if col not in self.df.columns:
                raise KeyError(f"Column {col!r} not in microdata table")
            mask &= self.df[col] == val
        return mask

    def query_weight(self, predicates: Mapping[str, Any]) -> float:
        """Compute weighted count ``n_P(G)`` matching all ``predicates``."""
        if not predicates:
            return self.total_weight()
        mask = self._mask(predicates)
        return float(self.df.loc[mask, self.weight_col].sum())

    def query_probability(self, predicates: Mapping[str, Any]) -> float:
        """Compute weighted probability ``P(G)`` matching ``predicates``."""
        total = self.total_weight()
        if total <= 0:
            return 0.0
        return self.query_weight(predicates) / total

    def joint_distribution(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """Aggregate weighted counts and probabilities across ``columns``."""
        cols = list(columns or [c for c in self.qi_columns if c in self.df.columns])
        grouped = (
            self.df.groupby(cols, dropna=False, sort=False)[self.weight_col]
            .sum()
            .reset_index()
            .rename(columns={self.weight_col: "weight"})
        )
        total = float(grouped["weight"].sum())
        grouped["probability"] = grouped["weight"] / total if total > 0 else 0.0
        return grouped

    def marginal_distribution(self, column: str) -> dict[str, float]:
        """Return normalized marginal probability dictionary for ``column``."""
        if column not in self.df.columns:
            raise KeyError(f"Column {column!r} not in microdata table")
        grouped = self.df.groupby(column, dropna=False)[self.weight_col].sum()
        total = float(grouped.sum())
        if total <= 0:
            return {}
        return {str(k): float(v / total) for k, v in grouped.items()}

    def coarsen(self, levels: Mapping[str, int]) -> JointMicrodataTable:
        """Return a new table with specified QI columns coarsened to target levels."""
        new_df = self.df.copy()
        for col, lvl in levels.items():
            if col in new_df.columns:
                unique_vals = new_df[col].unique()
                val_map = {v: coarsen(col, v, lvl) for v in unique_vals}
                new_df[col] = new_df[col].map(val_map)
        return JointMicrodataTable(
            df=new_df,
            weight_col=self.weight_col,
            qi_columns=self.qi_columns,
            source=self.source,
        )

    def sample(
        self,
        n: int,
        seed: int = 42,
        weighted: bool = True,
        replace: bool | None = None,
    ) -> pd.DataFrame:
        """Draw ``n`` records from the microdata table (weighted by ``PERWT``/``PWGTP``)."""
        if n <= 0 or len(self.df) == 0:
            return self.df.iloc[:0].copy()
        use_replace = (True if weighted else n > len(self.df)) if replace is None else replace
        weights = self.df[self.weight_col] if weighted else None
        return self.df.sample(n=n, replace=use_replace, weights=weights, random_state=seed).reset_index(drop=True)

    def to_population(
        self,
        columns: Sequence[str] | None = None,
        *,
        name: str | None = None,
        seed: int | None = None,
    ) -> Population:
        """Convert grouped integer-rounded cells into :class:`splitsecret.data.schemas.Population`."""
        cols = list(columns or [c for c in self.qi_columns if c in self.df.columns])
        dist = self.joint_distribution(cols)
        code_maps: list[dict[Any, int]] = []
        for col in cols:
            uniq = sorted(dist[col].astype(str).unique().tolist())
            code_maps.append({val: idx for idx, val in enumerate(uniq)})
        domain_sizes = tuple(len(m) for m in code_maps)
        cells: list[Cell] = []
        for _, row in dist.iterrows():
            cnt = max(0, int(round(float(row["weight"]))))
            if cnt == 0:
                continue
            vals = tuple(code_maps[i][str(row[c])] for i, c in enumerate(cols))
            cells.append(Cell(values=vals, count=cnt))
        return Population(
            cells=tuple(cells),
            domain_sizes=domain_sizes,
            seed=seed,
            name=name or self.source,
        )


def _apply_coarsen_levels(df: pd.DataFrame, levels: Mapping[str, int] | None) -> pd.DataFrame:
    if not levels:
        return df
    for col, lvl in levels.items():
        if col in df.columns:
            uniq = df[col].unique()
            mapping = {v: coarsen(col, v, lvl) for v in uniq}
            df[col] = df[col].map(mapping)
    return df


def load_ipums_vietnam(
    data_dir: Path | None = None,
    *,
    nrows: int | None = None,
    stride: int = 1,
    levels: Mapping[str, int] | None = None,
    include_decoded_raw: bool = True,
) -> JointMicrodataTable:
    """Load IPUMS International Vietnam 2019 microdata with DDI codebook decoding.

    Maps ``URBAN``, ``GEO1_VN``, ``GEO2_VN``, ``AGE``, ``SEX``, ``MARST``, ``ETHNICVN``,
    ``EDATTAIN``, ``EDUCVN``, ``EMPSTAT``, ``OCCISCO``, ``OCC``, and ``INDGEN`` into
    human-readable labels and the 6-group Canonical Schema (plus ``ethnicity``), weighted
    by ``PERWT``. Use ``stride > 1`` (with ``nrows=None``) to sample uniformly across all
    39 province clusters.
    """
    ipums_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_RAW / "ipums_vn"
    csv_path = ipums_dir / "ipumsi_00001.csv.gz"
    if not csv_path.exists():
        candidates = sorted(ipums_dir.glob("*.csv.gz")) + sorted(ipums_dir.glob("*.csv"))
        if not candidates:
            raise FileNotFoundError(f"IPUMS Vietnam CSV not found in {ipums_dir}")
        csv_path = candidates[0]

    codebook = IPUMSCodebook.load(ipums_dir)
    if stride > 1 and nrows is None:
        reader = pd.read_csv(csv_path, usecols=list(IPUMS_REQUIRED_COLS), chunksize=50_000)
        chunks = [ch.iloc[::stride] for ch in reader]
        raw = pd.concat(chunks, ignore_index=True)
    else:
        raw = pd.read_csv(csv_path, usecols=list(IPUMS_REQUIRED_COLS), nrows=nrows)

    # Filter invalid/negative weights
    raw["PERWT"] = pd.to_numeric(raw["PERWT"], errors="coerce").fillna(0.0)
    raw = raw[raw["PERWT"] > 0].copy()

    # Decode raw codes using codebook
    def _map_col(col: str, default: str = UNKNOWN_VALUE) -> pd.Series:
        cat_map = codebook.categories.get(col, {})
        vals = pd.to_numeric(raw[col], errors="coerce").fillna(-1).astype(int)
        return vals.map(cat_map).fillna(default)

    sex_raw = pd.to_numeric(raw["SEX"], errors="coerce").fillna(9).astype(int)
    sex_canon = sex_raw.map({1: "male", 2: "female"}).fillna(UNKNOWN_VALUE)

    age_num = pd.to_numeric(raw["AGE"], errors="coerce").fillna(-1).astype(int)
    age_canon = age_num.map(lambda a: str(a) if 0 <= a <= 120 else UNKNOWN_VALUE)

    mar_codes = pd.to_numeric(raw["MARST"], errors="coerce").fillna(9).astype(int)
    mar_map = {code: make_hierarchy_token(*map_ipums_marst_to_levels(code)) for code in mar_codes.unique()}
    mar_canon = mar_codes.map(mar_map)

    geo2_labels = _map_col("GEO2_VN")
    geo1_labels = _map_col("GEO1_VN")
    geo1_codes = pd.to_numeric(raw["GEO1_VN"], errors="coerce").fillna(-1).astype(int)
    urban_codes = pd.to_numeric(raw["URBAN"], errors="coerce").fillna(9).astype(int)
    macro_labels = pd.Series(
        [vn_geo1_macro_region(int(g), int(u)) for g, u in zip(geo1_codes, urban_codes, strict=False)],
        index=raw.index,
    )
    region_canon = pd.Series(
        [make_hierarchy_token(g2, g1, m) for g2, g1, m in zip(geo2_labels, geo1_labels, macro_labels, strict=False)],
        index=raw.index,
    )

    educvn_labels = _map_col("EDUCVN")
    educvn_codes = pd.to_numeric(raw["EDUCVN"], errors="coerce").fillna(800).astype(int)
    edattain_codes = pd.to_numeric(raw["EDATTAIN"], errors="coerce").fillna(9).astype(int)
    edu_std = pd.Series(
        [map_ipums_educvn_to_standard(int(ev), int(ea)) for ev, ea in zip(educvn_codes, edattain_codes, strict=False)],
        index=raw.index,
    )
    edu_bin = edu_std.map(
        {
            "less_than_primary": "below_secondary",
            "primary": "below_secondary",
            "secondary": "secondary_or_higher",
            "university_or_higher": "secondary_or_higher",
        }
    ).fillna(UNKNOWN_VALUE)
    edu_canon = pd.Series(
        [make_hierarchy_token(d, s, b) for d, s, b in zip(educvn_labels, edu_std, edu_bin, strict=False)],
        index=raw.index,
    )

    occ_codes = pd.to_numeric(raw["OCC"], errors="coerce").fillna(-1).astype(int)
    occ_labels = occ_codes.map(lambda c: f"occ:{c}" if c >= 0 and c != 99 else UNKNOWN_VALUE)
    isco_labels = _map_col("OCCISCO")
    ind_labels = _map_col("INDGEN")
    emp_codes = pd.to_numeric(raw["EMPSTAT"], errors="coerce").fillna(9).astype(int)
    emp_labels = emp_codes.map({c: map_ipums_empstat(int(c)) for c in emp_codes.unique()}).fillna(UNKNOWN_VALUE)
    occ_canon = pd.Series(
        [
            make_hierarchy_token(o, isco, ind, emp)
            for o, isco, ind, emp in zip(occ_labels, isco_labels, ind_labels, emp_labels, strict=False)
        ],
        index=raw.index,
    )

    eth_labels = _map_col("ETHNICVN")
    eth_canon = pd.Series(
        [
            make_hierarchy_token(
                e,
                UNKNOWN_VALUE if e == UNKNOWN_VALUE else ("majority" if e == "Kinh" else "minority"),
            )
            for e in eth_labels
        ],
        index=raw.index,
    )

    out = pd.DataFrame(
        {
            "age_band": age_canon,
            "sex": sex_canon,
            "marital_status": mar_canon,
            "region": region_canon,
            "education": edu_canon,
            "occupation_industry": occ_canon,
            "ethnicity": eth_canon,
            "weight": raw["PERWT"].astype(float),
        },
        index=raw.index,
    )

    if include_decoded_raw:
        out["urban_label"] = _map_col("URBAN")
        out["geo1_label"] = geo1_labels
        out["geo2_label"] = geo2_labels
        out["sex_label"] = _map_col("SEX")
        out["marst_label"] = _map_col("MARST")
        out["edattain_label"] = _map_col("EDATTAIN")
        out["educvn_label"] = educvn_labels
        out["empstat_label"] = _map_col("EMPSTAT")
        out["occisco_label"] = isco_labels
        out["occ_code"] = occ_codes
        out["indgen_label"] = ind_labels
        out["ethnic_label"] = eth_labels

    out = _apply_coarsen_levels(out, levels).reset_index(drop=True)
    return JointMicrodataTable(
        df=out,
        weight_col="weight",
        qi_columns=(*CANONICAL_QI_ATTRS, "ethnicity"),
        source="ipums_vietnam_2019",
    )


def load_acs_pums_ca(
    data_dir: Path | None = None,
    *,
    nrows: int | None = None,
    stride: int = 1,
    levels: Mapping[str, int] | None = None,
    include_raw_codes: bool = True,
) -> JointMicrodataTable:
    """Load US Census ACS PUMS California 2024 microdata into the Canonical Schema.

    Reads ``data_raw/pums/psam_p06.csv`` using ``PWGTP`` person weights and maps
    ``AGEP``, ``SEX``, ``MAR``, ``PUMA``, ``STATE``, ``SCHL``, ``OCCP``, ``INDP``, and
    ``ESR`` to the unified 6-group QI hierarchy.
    """
    pums_dir = Path(data_dir) if data_dir is not None else DEFAULT_DATA_RAW / "pums"
    csv_path = pums_dir / "psam_p06.csv"
    if not csv_path.exists():
        candidates = sorted(pums_dir.glob("*.csv"))
        if not candidates:
            raise FileNotFoundError(f"ACS PUMS CSV not found in {pums_dir}")
        csv_path = candidates[0]

    if stride > 1 and nrows is None:
        chunks = [ch.iloc[::stride] for ch in pd.read_csv(csv_path, usecols=list(PUMS_REQUIRED_COLS), chunksize=50_000)]
        raw = pd.concat(chunks, ignore_index=True)
    else:
        raw = pd.read_csv(csv_path, usecols=list(PUMS_REQUIRED_COLS), nrows=nrows)
    raw["PWGTP"] = pd.to_numeric(raw["PWGTP"], errors="coerce").fillna(0.0)
    raw = raw[raw["PWGTP"] > 0].copy()

    age_num = pd.to_numeric(raw["AGEP"], errors="coerce").fillna(-1).astype(int)
    age_canon = age_num.map(lambda a: str(a) if 0 <= a <= 120 else UNKNOWN_VALUE)

    sex_num = pd.to_numeric(raw["SEX"], errors="coerce").fillna(-1).astype(int)
    sex_canon = sex_num.map({1: "male", 2: "female"}).fillna(UNKNOWN_VALUE)

    mar_num = pd.to_numeric(raw["MAR"], errors="coerce").fillna(-1).astype(int)
    mar_map = {code: make_hierarchy_token(*map_pums_mar_to_levels(code)) for code in mar_num.unique()}
    mar_canon = mar_num.map(mar_map)

    puma_vals = pd.to_numeric(raw["PUMA"], errors="coerce").fillna(-1).astype(int)
    state_vals = pd.to_numeric(raw["STATE"], errors="coerce").fillna(6).astype(int)
    region_canon = pd.Series(
        [
            make_hierarchy_token(
                f"CA-PUMA-{p:05d}" if p >= 0 else UNKNOWN_VALUE,
                "California" if s == 6 else f"US-State-{s:02d}",
                "North America",
            )
            for p, s in zip(puma_vals, state_vals, strict=False)
        ],
        index=raw.index,
    )

    schl_vals = raw["SCHL"].unique()
    schl_cache: dict[Any, str] = {}
    for sv in schl_vals:
        lbl, std = map_pums_schl_to_standard(None if pd.isna(sv) else int(sv))
        bin_lbl = (
            "below_secondary"
            if std in ("less_than_primary", "primary")
            else ("secondary_or_higher" if std in ("secondary", "university_or_higher") else UNKNOWN_VALUE)
        )
        schl_cache[sv] = make_hierarchy_token(lbl, std, bin_lbl)
    edu_canon = raw["SCHL"].map(schl_cache).fillna(make_hierarchy_token(UNKNOWN_VALUE, UNKNOWN_VALUE, UNKNOWN_VALUE))

    occ_canon = pd.Series(
        [
            make_hierarchy_token(
                f"OCCP-{int(o):04d}" if pd.notna(o) else UNKNOWN_VALUE,
                map_pums_occp_to_isco(None if pd.isna(o) else int(o), None if pd.isna(e) else int(e)),
                map_pums_indp_to_indgen(None if pd.isna(i) else int(i), None if pd.isna(e) else int(e)),
                map_pums_esr_to_empstat(None if pd.isna(e) else int(e)),
            )
            for o, i, e in zip(raw["OCCP"], raw["INDP"], raw["ESR"], strict=False)
        ],
        index=raw.index,
    )

    out = pd.DataFrame(
        {
            "age_band": age_canon,
            "sex": sex_canon,
            "marital_status": mar_canon,
            "region": region_canon,
            "education": edu_canon,
            "occupation_industry": occ_canon,
            "weight": raw["PWGTP"].astype(float),
        },
        index=raw.index,
    )
    if include_raw_codes:
        out["puma"] = puma_vals
        out["state"] = state_vals
        out["schl"] = raw["SCHL"]
        out["occp"] = raw["OCCP"]
        out["indp"] = raw["INDP"]
        out["esr"] = raw["ESR"]

    out = _apply_coarsen_levels(out, levels).reset_index(drop=True)
    return JointMicrodataTable(
        df=out,
        weight_col="weight",
        qi_columns=CANONICAL_QI_ATTRS,
        source="acs_pums_ca_2024",
    )


def inject_distribution_shift(
    table: JointMicrodataTable,
    noise_level: float,
    *,
    seed: int = 42,
) -> JointMicrodataTable:
    """Perturb microdata cell weights for robustness ablations.

    ``noise_level`` in ``[0.0, 1.0]`` (e.g. ``{0.0, 0.10, 0.25, 0.50}``) mixes the
    observed weights with a Dirichlet perturbation while preserving total weight.
    """
    if not 0.0 <= noise_level <= 1.0:
        raise ValueError(f"noise_level must be in [0, 1], got {noise_level}")
    new_df = table.df.copy()
    if noise_level == 0.0 or len(new_df) == 0:
        return JointMicrodataTable(
            df=new_df,
            weight_col=table.weight_col,
            qi_columns=table.qi_columns,
            source=table.source,
        )
    rng = np.random.default_rng(seed)
    w = new_df[table.weight_col].to_numpy(dtype=float)
    total = float(w.sum())
    if total > 0:
        noise = rng.dirichlet(np.ones(len(w), dtype=float)) * total
        perturbed = (1.0 - noise_level) * w + noise_level * noise
        new_df[table.weight_col] = perturbed
    return JointMicrodataTable(
        df=new_df,
        weight_col=table.weight_col,
        qi_columns=table.qi_columns,
        source=f"{table.source}_shift_{noise_level:.2f}",
    )


def apply_defender_paux_shift(
    table: JointMicrodataTable,
    mode: str,
    *,
    lang: str = "en",
    seed: int = 42,
    noise_level: float = 0.70,
    domain_factor: float = 5.0,
) -> JointMicrodataTable:
    """Create a shifted defender auxiliary table while keeping positive support intact.

    Supported ``mode`` values:
    - ``"none"``: return an unmodified copy of ``table``.
    - ``"dirichlet_drift"``: blend weights with Dirichlet noise (default ``noise_level=0.70``).
    - ``"domain_skew"``: upweight Urban (VI) or upper-half PUMA (EN) strata by ``domain_factor``.
    """
    if mode == "none":
        return JointMicrodataTable(
            df=table.df.copy(),
            weight_col=table.weight_col,
            qi_columns=table.qi_columns,
            source=table.source,
        )
    if mode == "dirichlet_drift":
        return inject_distribution_shift(table, noise_level=noise_level, seed=seed)
    if mode == "domain_skew":
        new_df = table.df.copy()
        w = new_df[table.weight_col].to_numpy(dtype=np.float64)
        if lang == "vi" and "urban_label" in new_df.columns:
            mask = new_df["urban_label"].astype(str).str.lower() == "urban"
        elif lang == "en" and "puma" in new_df.columns:
            med_puma = float(new_df["puma"].median())
            mask = new_df["puma"].to_numpy(dtype=np.float64) >= med_puma
        elif "region" in new_df.columns:
            # Deterministic fallback for synthetic microdata tables without raw columns
            reg_vals = new_df["region"].astype(str)
            mask = reg_vals.map(lambda s: sum(ord(ch) for ch in s) % 2 == 0).to_numpy()
        else:
            mask = np.arange(len(new_df)) % 2 == 0
        if not np.any(mask) or np.all(mask):
            mask = np.arange(len(new_df)) % 2 == 0
        w_new = np.where(mask, w * float(domain_factor), w)
        w_sum = float(w.sum())
        w_new_sum = float(w_new.sum())
        if w_sum > 0 and w_new_sum > 0:
            w_new = w_new * (w_sum / w_new_sum)
        new_df[table.weight_col] = w_new
        return JointMicrodataTable(
            df=new_df,
            weight_col=table.weight_col,
            qi_columns=table.qi_columns,
            source=f"{table.source}_domain_skew_{domain_factor:.1f}x",
        )
    raise ValueError(f"Unknown defender p_aux shift mode: {mode!r}")


def compute_distribution_shift_metrics(
    true_table: JointMicrodataTable,
    def_table: JointMicrodataTable,
    *,
    cell_level: int = 1,
) -> dict[str, float]:
    """Compute TVD, JS divergence, and k_eff / mass over-estimation rates between aligned tables."""
    wt = true_table.df[true_table.weight_col].to_numpy(dtype=np.float64)
    wd = def_table.df[def_table.weight_col].to_numpy(dtype=np.float64)
    if len(wt) == 0 or len(wt) != len(wd) or wt.sum() <= 0 or wd.sum() <= 0:
        return {
            "row_tvd": 0.0,
            "js_divergence": 0.0,
            "cell_tvd": 0.0,
            "cell_keff_over_rate": 0.0,
            "cell_mass_over_rate": 0.0,
        }

    pt = wt / float(wt.sum())
    pd_arr = wd / float(wd.sum())
    row_tvd = 0.5 * float(np.abs(pt - pd_arr).sum())
    mid = 0.5 * (pt + pd_arr)
    mt = pt > 0
    md = pd_arr > 0
    js = 0.5 * float(np.sum(pt[mt] * np.log2(pt[mt] / mid[mt]))) + 0.5 * float(
        np.sum(pd_arr[md] * np.log2(pd_arr[md] / mid[md]))
    )

    cols = [c for c in ("age_band", "region", "occupation_industry") if c in true_table.df.columns]
    if not cols:
        return {
            "row_tvd": round(row_tvd, 4),
            "js_divergence": round(js, 4),
            "cell_tvd": round(row_tvd, 4),
            "cell_keff_over_rate": 0.0,
            "cell_mass_over_rate": 0.0,
        }

    work = true_table.df[cols].copy()
    for c in cols:
        work[c] = work[c].map(lambda v, col=c: coarsen(col, v, cell_level))
    work["_wt"] = wt
    work["_wd"] = wd
    tot_t = float(wt.sum())
    tot_d = float(wd.sum())
    cell_tvd = 0.0
    over_keff = 0
    over_mass = 0
    n_cells = 0
    for _, grp in work.groupby(cols, dropna=False, sort=False):
        a = grp["_wt"].to_numpy(dtype=np.float64)
        b = grp["_wd"].to_numpy(dtype=np.float64)
        sa, sb = float(a.sum()), float(b.sum())
        cell_tvd += 0.5 * abs(sa / tot_t - sb / tot_d)
        sq_a = float(np.square(a).sum())
        sq_b = float(np.square(b).sum())
        kt = min(float(len(a)), (sa * sa) / sq_a) if sq_a > 0 else 0.0
        kd = min(float(len(b)), (sb * sb) / sq_b) if sq_b > 0 else 0.0
        if kd > kt * 1.01:
            over_keff += 1
        if (sb / tot_d) > (sa / tot_t) * 1.05:
            over_mass += 1
        n_cells += 1

    return {
        "row_tvd": round(row_tvd, 4),
        "js_divergence": round(js, 4),
        "cell_tvd": round(cell_tvd, 4),
        "cell_keff_over_rate": round(over_keff / max(1, n_cells), 4),
        "cell_mass_over_rate": round(over_mass / max(1, n_cells), 4),
    }
