# Copyright Contributors to the Cellarium project.
# SPDX-License-Identifier: BSD-3-Clause

"""
The features of a :class:`~cellarium.ml.api.CellariumData`: which of them are genes (and which are CRISPR guides) when
the data has other kinds of features too (antibodies, guides, ...), how a selection of features is given to the api
functions (:func:`feature_mask`), and the sets of genes whose fraction of each cell's counts the QC metrics report
(mitochondrial, ribosomal and hemoglobin genes), detected from the names of the genes
(:func:`detect_qc_feature_sets`).
"""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from cellarium.ml.api.cellariumdata import CellariumData

# the feature types of 10x Genomics (Cell Ranger's "feature_types"), the defaults of the genes and the guides
DEFAULT_GENE_FEATURE_TYPE = "Gene Expression"
DEFAULT_GUIDE_FEATURE_TYPE = "CRISPR Guide Capture"

# The genes of the mitochondrial genome (13 protein-coding, 2 rRNA and 22 tRNA genes), from the Ensembl REST API
# (overlap/region/<species>/MT, feature=gene) of Ensembl release 116: human GRCh38 and mouse GRCm39. They identify the
# mitochondrial genes of data whose genes are named by Ensembl IDs only, without a column of gene symbols.
ENSEMBL_RELEASE = 116
HUMAN_MT_GENE_IDS: tuple[str, ...] = (
    "ENSG00000210049",  # MT-TF
    "ENSG00000211459",  # MT-RNR1
    "ENSG00000210077",  # MT-TV
    "ENSG00000210082",  # MT-RNR2
    "ENSG00000209082",  # MT-TL1
    "ENSG00000198888",  # MT-ND1
    "ENSG00000210100",  # MT-TI
    "ENSG00000210107",  # MT-TQ
    "ENSG00000210112",  # MT-TM
    "ENSG00000198763",  # MT-ND2
    "ENSG00000210117",  # MT-TW
    "ENSG00000210127",  # MT-TA
    "ENSG00000210135",  # MT-TN
    "ENSG00000210140",  # MT-TC
    "ENSG00000210144",  # MT-TY
    "ENSG00000198804",  # MT-CO1
    "ENSG00000210151",  # MT-TS1
    "ENSG00000210154",  # MT-TD
    "ENSG00000198712",  # MT-CO2
    "ENSG00000210156",  # MT-TK
    "ENSG00000228253",  # MT-ATP8
    "ENSG00000198899",  # MT-ATP6
    "ENSG00000198938",  # MT-CO3
    "ENSG00000210164",  # MT-TG
    "ENSG00000198840",  # MT-ND3
    "ENSG00000210174",  # MT-TR
    "ENSG00000212907",  # MT-ND4L
    "ENSG00000198886",  # MT-ND4
    "ENSG00000210176",  # MT-TH
    "ENSG00000210184",  # MT-TS2
    "ENSG00000210191",  # MT-TL2
    "ENSG00000198786",  # MT-ND5
    "ENSG00000198695",  # MT-ND6
    "ENSG00000210194",  # MT-TE
    "ENSG00000198727",  # MT-CYB
    "ENSG00000210195",  # MT-TT
    "ENSG00000210196",  # MT-TP
)
MOUSE_MT_GENE_IDS: tuple[str, ...] = (
    "ENSMUSG00000064336",  # mt-Tf
    "ENSMUSG00000064337",  # mt-Rnr1
    "ENSMUSG00000064338",  # mt-Tv
    "ENSMUSG00000064339",  # mt-Rnr2
    "ENSMUSG00000064340",  # mt-Tl1
    "ENSMUSG00000064341",  # mt-Nd1
    "ENSMUSG00000064342",  # mt-Ti
    "ENSMUSG00000064343",  # mt-Tq
    "ENSMUSG00000064344",  # mt-Tm
    "ENSMUSG00000064345",  # mt-Nd2
    "ENSMUSG00000064346",  # mt-Tw
    "ENSMUSG00000064347",  # mt-Ta
    "ENSMUSG00000064348",  # mt-Tn
    "ENSMUSG00000064349",  # mt-Tc
    "ENSMUSG00000064350",  # mt-Ty
    "ENSMUSG00000064351",  # mt-Co1
    "ENSMUSG00000064352",  # mt-Ts1
    "ENSMUSG00000064353",  # mt-Td
    "ENSMUSG00000064354",  # mt-Co2
    "ENSMUSG00000064355",  # mt-Tk
    "ENSMUSG00000064356",  # mt-Atp8
    "ENSMUSG00000064357",  # mt-Atp6
    "ENSMUSG00000064358",  # mt-Co3
    "ENSMUSG00000064359",  # mt-Tg
    "ENSMUSG00000064360",  # mt-Nd3
    "ENSMUSG00000064361",  # mt-Tr
    "ENSMUSG00000065947",  # mt-Nd4l
    "ENSMUSG00000064363",  # mt-Nd4
    "ENSMUSG00000064364",  # mt-Th
    "ENSMUSG00000064365",  # mt-Ts2
    "ENSMUSG00000064366",  # mt-Tl2
    "ENSMUSG00000064367",  # mt-Nd5
    "ENSMUSG00000064368",  # mt-Nd6
    "ENSMUSG00000064369",  # mt-Te
    "ENSMUSG00000064370",  # mt-Cytb
    "ENSMUSG00000064371",  # mt-Tt
    "ENSMUSG00000064372",  # mt-Tp
)

# The gene symbols of the sets, by species. They are tighter than the usual prefixes: the ribosomal protein genes
# without the RPS6K kinases and the RP pseudogenes (RPL13P5, RPL13AP5, Rpl13-ps3), and the hemoglobin genes without
# HBEGF, HBS1L, HBP1 and the pseudogenes (HBBP1, Hba-ps3).
QC_SET_PATTERNS: dict[str, dict[str, str]] = {
    "human": {
        "mt": r"^MT-",
        "ribo": r"^(?:RP[SL]\d+(?:A|X|Y\d?|L\d?|AL)?|RPLP[0-2]|RPSA)$",
        "hb": r"^HB[ABDEGMQZ]\d*$",
    },
    "mouse": {
        "mt": r"^mt-",
        "ribo": r"^(?:Rp[sl]\d+(?:a|x|y\d?|l\d?|al)?|Rplp[0-2]|Rpsa)$",
        "hb": r"^(?:Hb[ab]-(?!ps)[a-z]+\d*|Hbq1[ab]?)$",
    },
}
# the columns of var that hold gene symbols, by their usual names (CELLxGENE's "feature_name" first); other string
# columns are looked at after these
_SYMBOL_COLUMNS = ("feature_name", "gene_symbols", "gene_symbol", "gene_name", "gene_names", "symbol", "symbols")
# the mitochondrial genes that a source of gene names must have for its names to be taken as symbols of the species
_MIN_MT_GENES = 10
_ENSEMBL_GENE_VERSION = re.compile(r"^(ENS[A-Z]*G\d+)\.\d+(?=_|$)")
_SET_NAME = re.compile(r"^[A-Za-z0-9_]+$")


# ---- the types of the features ----------------------------------------------------------------------------------


def _as_types(value: str | Iterable[str] | None) -> tuple[str, ...] | None:
    if value is None:
        return None
    return (value,) if isinstance(value, str) else tuple(str(v) for v in value)


@dataclass(frozen=True)
class FeatureTypes:
    """
    Which features of the data are genes, and which are CRISPR guides, by the values of the ``var`` column
    ``column`` (see :class:`~cellarium.ml.api.CellariumData`). Without a column every feature is a gene.

    Attributes:
        column: The ``var`` column of the feature types, or ``None``.
        gene_types: The types of the gene features (empty without a column).
        guide_types: The types of the CRISPR guide features.
    """

    column: str | None = None
    gene_types: tuple[str, ...] = ()
    guide_types: tuple[str, ...] = ()

    @staticmethod
    def resolve(
        var: pd.DataFrame,
        column: str | None,
        gene_feature_type: str | Iterable[str] | None,
        guide_feature_type: str | Iterable[str] | None,
    ) -> "FeatureTypes":
        """
        The feature types of ``var``. With a ``column``, the gene types are ``gene_feature_type`` or, by default,
        ``"Gene Expression"``, which must then be among the values of the column; the guide types are
        ``guide_feature_type`` or, by default, ``"CRISPR Guide Capture"`` if it is among them (and none if not).

        Raises:
            ValueError: If types are given without a column, the column is not in ``var`` or has missing values, or a
                type is not among its values.
        """
        gene_types, guide_types = _as_types(gene_feature_type), _as_types(guide_feature_type)
        if column is None:
            if gene_types is not None or guide_types is not None:
                raise ValueError(
                    "gene_feature_type and guide_feature_type need a feature_type_column: the var column that has "
                    "the type of each feature."
                )
            return FeatureTypes()
        if column not in var.columns:
            raise ValueError(
                f"feature_type_column={column!r} is not a var column. var columns: {list(var.columns)[:20]}"
            )
        values = var[column]
        if values.isna().any():
            raise ValueError(f"The feature_type_column {column!r} has missing values: every feature must have a type.")
        present = pd.unique(values.astype(str))
        if gene_types is None:
            if DEFAULT_GENE_FEATURE_TYPE not in present:
                raise ValueError(
                    f"The feature types in var[{column!r}] are {list(present)}, without {DEFAULT_GENE_FEATURE_TYPE!r}: "
                    "pass gene_feature_type= to say which of them are genes."
                )
            gene_types = (DEFAULT_GENE_FEATURE_TYPE,)
        if guide_types is None:
            guide_types = (DEFAULT_GUIDE_FEATURE_TYPE,) if DEFAULT_GUIDE_FEATURE_TYPE in present else ()
        for what, types in (("gene_feature_type", gene_types), ("guide_feature_type", guide_types)):
            unknown = [t for t in types if t not in present]
            if unknown:
                raise ValueError(f"{what} {unknown} not among the feature types in var[{column!r}]: {list(present)}.")
        if set(gene_types) & set(guide_types):
            both = sorted(set(gene_types) & set(guide_types))
            raise ValueError(f"The feature types {both} are both genes and guides.")
        return FeatureTypes(column=column, gene_types=gene_types, guide_types=guide_types)

    def types_of(self, var: pd.DataFrame) -> np.ndarray | None:
        """The type of each feature of ``var`` (strings), or ``None`` without a column."""
        return None if self.column is None else var[self.column].astype(str).to_numpy()

    def gene_mask(self, var: pd.DataFrame) -> np.ndarray:
        """Whether each feature of ``var`` is a gene."""
        types = self.types_of(var)
        return np.ones(len(var), dtype=bool) if types is None else np.isin(types, self.gene_types)

    def guide_mask(self, var: pd.DataFrame) -> np.ndarray:
        """Whether each feature of ``var`` is a CRISPR guide."""
        types = self.types_of(var)
        return np.zeros(len(var), dtype=bool) if types is None else np.isin(types, self.guide_types)

    def other_types(self, var: pd.DataFrame) -> list[str]:
        """The types of the features that are not genes, in the order in which they first appear."""
        types = self.types_of(var)
        if types is None:
            return []
        return [t for t in pd.unique(types) if t not in self.gene_types]


# ---- selections of features -------------------------------------------------------------------------------------


def feature_mask(cdata: "CellariumData", selection: Any, what: str) -> np.ndarray:
    """
    The features (as a boolean mask over ``cdata.var``) that ``selection`` selects. It can be

    * a boolean mask: a numpy array (or list) with one entry per feature, or a boolean :class:`pandas.Series` indexed
      by feature names (such as ``cdata.var_computed["n_cells_nonzero"] >= 10``), which selects the features whose
      value is ``True`` (a feature that the Series does not have is not selected);
    * feature names (a list, array or Series of strings), or
    * the name of a boolean column of ``cdata.var`` or of ``cdata.var_computed``.

    ``what`` names the selection in error messages.

    Raises:
        KeyError: If a name is not a feature (or a column), or the selection selects nothing.
        TypeError: If the selection is none of the above.
        ValueError: If a column name is both in ``var`` and in ``var_computed``, or a mask has missing values or the
            wrong length.
    """
    names = cdata.var.index
    n = len(names)
    if isinstance(selection, str):
        in_var, in_computed = selection in cdata.var.columns, selection in cdata.var_computed
        if in_var and in_computed:
            raise ValueError(
                f"{what}: '{selection}' is both a var column and a var_computed entry, so it is ambiguous."
            )
        if not (in_var or in_computed):
            raise KeyError(
                f"{what}: '{selection}' is neither a var column nor a var_computed entry. var columns: "
                f"{list(cdata.var.columns)[:20]}; var_computed: {list(cdata.var_computed)}."
            )
        column = cdata.var[selection] if in_var else cdata.var_computed[selection]
        if not pd.api.types.is_bool_dtype(column.dtype):
            raise TypeError(f"{what}: the column '{selection}' is not boolean (it is {column.dtype}).")
        selection = column
    if isinstance(selection, pd.Series) and pd.api.types.is_bool_dtype(selection.dtype):
        if selection.isna().any():
            raise ValueError(f"{what}: the mask has missing values.")
        if selection.index.equals(names):
            mask = selection.to_numpy(dtype=bool)
        else:
            unknown = selection.index.difference(names)
            if len(unknown):
                raise KeyError(f"{what}: {len(unknown)} names are not features, for example {unknown[:5].tolist()}.")
            mask = names.isin(selection.index[selection.to_numpy(dtype=bool)])
    else:
        array = np.asarray(selection)
        if array.dtype == bool:
            if array.shape != (n,):
                raise ValueError(f"{what}: a boolean mask must have one entry per feature, ({n},), not {array.shape}.")
            mask = array.copy()
        elif array.size and array.dtype.kind in "OUS":
            wanted = pd.Index(array.ravel().astype(str))
            unknown = wanted.difference(names.astype(str))
            if len(unknown):
                raise KeyError(f"{what}: {len(unknown)} names are not features, for example {unknown[:5].tolist()}.")
            mask = names.astype(str).isin(wanted)
        else:
            raise TypeError(
                f"{what}: select features with a boolean mask, feature names, or the name of a boolean column of var "
                f"or var_computed, not {type(selection).__name__}"
                + (f" of {array.dtype} values." if array.size else " (empty).")
            )
    if not mask.any():
        raise KeyError(f"{what} selects no features.")
    return np.asarray(mask, dtype=bool)


# ---- the sets of genes of the QC metrics ------------------------------------------------------------------------


class QCFeatureSets(dict):
    """
    The sets of genes whose fraction of each cell's gene count the QC metrics report (as ``frac_count_<name>``),
    keyed by name: by default the mitochondrial (``"mt"``), ribosomal (``"ribo"``) and hemoglobin (``"hb"``) genes
    that are detected from the names of the genes (see :func:`detect_qc_feature_sets`). Each value selects gene
    features as :func:`feature_mask` describes (for example a list of names). Add, replace or delete sets as in any
    dict, before the metrics are computed (changing them afterwards makes
    :func:`~cellarium.ml.api.preprocessing.calculate_qc_metrics` compute them again).

    Attributes:
        descriptions: How each set was found ("given" for the sets that were set).
        notes: Why each of the default sets that is not here was not found, by the name of the set (setting the set
            removes its note).
    """

    def __init__(
        self,
        sets: Mapping[str, Any] | None = None,
        descriptions: Mapping[str, str] | None = None,
        notes: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__()
        self.descriptions: dict[str, str] = {}
        self.notes: dict[str, str] = dict(notes or {})
        for name, value in (sets or {}).items():
            self[name] = value
        self.descriptions.update(descriptions or {})

    def __setitem__(self, name: str, value: Any) -> None:
        if not isinstance(name, str) or not _SET_NAME.match(name):
            raise ValueError(
                f"The name of a QC feature set must be letters, digits and underscores (it names the column "
                f"frac_count_<name>), not {name!r}."
            )
        super().__setitem__(name, value)
        self.descriptions[name] = "given"
        self.notes.pop(name, None)

    def __delitem__(self, name: str) -> None:
        super().__delitem__(name)
        self.descriptions.pop(name, None)

    def copy(self) -> "QCFeatureSets":  # type: ignore[override]
        return QCFeatureSets(dict(self), self.descriptions, self.notes)

    def __repr__(self) -> str:
        lines = ["QCFeatureSets("]
        lines += [f"  {name!r}: {self.descriptions.get(name, 'given')}," for name in self]
        lines += [f"  (no {name!r}: {note})" for name, note in self.notes.items()]
        lines.append(")")
        return "\n".join(lines) if len(lines) > 2 else "QCFeatureSets({})"


def _strip_ensembl_version(names: np.ndarray) -> np.ndarray:
    return np.asarray(pd.Index(names.astype(str)).str.replace(_ENSEMBL_GENE_VERSION, r"\1", regex=True), dtype=str)


def _name_sources(var: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    """The names of the features that may be gene symbols: the feature names, then the string columns of ``var``
    (those with the usual names of symbol columns first)."""
    sources = [("feature names", np.asarray(var.index.astype(str)))]
    columns = [c for c in _SYMBOL_COLUMNS if c in var.columns]
    columns += [c for c in var.columns if c not in columns]
    for column in columns:
        values = var[column]
        dtype = values.cat.categories.dtype if isinstance(values.dtype, pd.CategoricalDtype) else values.dtype
        if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
            sources.append((f"var[{column!r}]", values.astype(object).where(values.notna(), "").astype(str).to_numpy()))
    return sources


def _matches(names: np.ndarray, pattern: str) -> np.ndarray:
    return pd.Series(names, dtype=object).str.contains(pattern, regex=True).to_numpy(dtype=bool)


def detect_qc_feature_sets(var: pd.DataFrame, is_gene: np.ndarray) -> QCFeatureSets:
    """
    The mitochondrial (``"mt"``), ribosomal (``"ribo"``) and hemoglobin (``"hb"``) genes among the gene features
    (``is_gene``) of ``var``, from their symbols: the feature names or a ``var`` column of gene symbols (such as
    CELLxGENE's ``"feature_name"``), whichever has at least 10 mitochondrial genes of human (``MT-``) or mouse
    (``mt-``) symbols, matched with :data:`QC_SET_PATTERNS`. Without symbols, the mitochondrial genes are found by
    their Ensembl IDs (:data:`HUMAN_MT_GENE_IDS`, :data:`MOUSE_MT_GENE_IDS`), and the other sets are not. What is
    not found is left out, and said in the ``notes`` of the result.
    """
    sources = _name_sources(var)
    names = var.index.to_numpy()
    for source, symbols in sources:
        for species, patterns in QC_SET_PATTERNS.items():
            if (_matches(symbols, patterns["mt"]) & is_gene).sum() < _MIN_MT_GENES:
                continue
            sets: dict[str, list[str]] = {}
            descriptions: dict[str, str] = {}
            notes: dict[str, str] = {}
            for name, pattern in patterns.items():
                mask = _matches(symbols, pattern) & is_gene
                if mask.any():
                    sets[name] = names[mask].tolist()
                    descriptions[name] = f"{int(mask.sum())} genes whose {source} match {pattern} ({species})"
                else:
                    notes[name] = f"none of the gene {source} match {pattern} ({species})"
            return QCFeatureSets(sets, descriptions, notes)
    for source, symbols in sources:
        ids = _strip_ensembl_version(symbols)
        for species, mt_ids in (("human", HUMAN_MT_GENE_IDS), ("mouse", MOUSE_MT_GENE_IDS)):
            mask = np.isin(ids, mt_ids) & is_gene
            if mask.sum() >= _MIN_MT_GENES:
                note = "no var column of gene symbols was found to detect it from"
                return QCFeatureSets(
                    {"mt": names[mask].tolist()},
                    {"mt": f"{int(mask.sum())} genes whose {source} are mitochondrial Ensembl IDs ({species})"},
                    {"ribo": note, "hb": note},
                )
    note = "neither the feature names nor a var column are human or mouse gene symbols or Ensembl IDs"
    return QCFeatureSets(notes={"mt": note, "ribo": note, "hb": note})


def resolve_qc_feature_sets(cdata: "CellariumData") -> dict[str, tuple[str, ...]]:
    """
    The names of the genes of each of ``cdata.qc_feature_sets``, in the order of the features.

    Raises:
        ValueError: If a set has features that are not genes.
        KeyError: If a set selects no features.
    """
    names = cdata.var.index
    is_gene = cdata.gene_feature_mask
    resolved = {}
    for name, selection in cdata.qc_feature_sets.items():
        mask = feature_mask(cdata, selection, f"qc_feature_sets[{name!r}]")
        if (mask & ~is_gene).any():
            raise ValueError(
                f"qc_feature_sets[{name!r}] has features that are not genes, for example "
                f"{names[mask & ~is_gene][:5].tolist()}: its fraction is of each cell's gene count."
            )
        resolved[name] = tuple(names[mask].astype(str))
    return resolved
