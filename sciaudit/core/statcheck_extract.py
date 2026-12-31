"""Statistical Cell Parsers, Exact Binomial/McNemar Math & CI Extraction (`sciaudit.core.statcheck_extract`).

Pure Python stdlib + NumPy foundation extracted from `sciaudit.core.statcheck`
to keep extraction, mathematical bounds, and rule auditing modular and maintainable.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..types import TableData

# Regex patterns for inline CI cells
_INLINE_CI_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*"
    r"[\(\[]\s*(?:95%?\s*CI\s*[:=]?\s*)?"
    r"([+-]?\d+(?:\.\d+)?)\s*(?:[-–—,~]|to)\s*([+-]?\d+(?:\.\d+)?)\s*[\)\]]\s*$",
    re.IGNORECASE,
)

# Detect European decimal-comma percentage like "7 (4,2)" inside n (%) count columns
_EURO_PCT_COUNT_RE = re.compile(r"^\s*\d+\s*\(\s*\d+,\d{1,2}\s*\)\s*$")
# Detect thousands-formatted single count in parentheses like "0.9247 (20,484)" or "0.071 (1,581)"
_THOUSANDS_COUNT_PAREN_RE = re.compile(r"[\(\[]\s*\d{1,3},\d{3}\s*[\)\]]\s*$")

_INLINE_PM_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:±|\+/-|\+-)\s*(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$"
)

_INTERVAL_ONLY_RE = re.compile(
    r"^\s*[\(\[]?\s*([+-]?\d+(?:\.\d+)?)\s*(?:[-–—,~]|to)\s*([+-]?\d+(?:\.\d+)?)\s*[\)\]]?\s*$",
    re.IGNORECASE,
)

_PVAL_SCI_RE = re.compile(
    r"^\s*([<>≤≥]?)\s*([+-]?\d+(?:\.\d+)?)\s*(?:[x×\*]\s*10\s*\^?\s*([+-]?\d+)|[eE]([+-]?\d+))?\s*$"
)

_EXCEL_FORMULA_ERRORS = frozenset({"#NUM!", "#REF!", "#DIV/0!", "#VALUE!", "#NAME?", "#NULL!"})

_ERR_OFFSET_COL_RE = re.compile(
    r"(?:^|[_\s\-])(?:yerr|xerr|err_?lo|err_?hi|error_?bar|sem|std_?err|sd_?lo|sd_?hi|"
    r"bar_?lo|bar_?hi|ymin_?err|ymax_?err|ci_?width|ci_?len|"
    r"ci[\s_\-]*(?:lo(?:w|wer)?|up(?:per)?|hi(?:gh)?)[\s_\-]*(?:diff(?:erence)?|err(?:or)?|offset|bar|len))(?:$|[_\s\-])",
    re.IGNORECASE,
)
_ASSOC_REG_COL_RE = re.compile(
    r"^(?:beta(?:[\s_\-]+est(?:imate)?)?|exp_?coef|or|hr|odds[\s_\-]+ratio|hazard[\s_\-]+ratio|"
    r"estimate|std[\s_\-.]?err(?:or)?|z[\s_\-.]?val(?:ue)?|t[\s_\-.]?stat|"
    r"corr(?:[\s_\-]?coef)?|abs[\s_\-]?corr(?:[\s_\-]?coef)?|pearson|spearman|"
    r"fold[\s_\-]+change|log2?[\s_\-]*fold[\s_\-]*change|log2?fc|avg[\s_\-]?log2?fc|"
    r"slope\d*[\s_\-]+(?:est(?:imate)?|se|t)|"
    r"metabolite.*|assay_?value|protein.*|aptamer.*|entrez.*|feature|gene)$",
    re.IGNORECASE,
)
_LO_COL_RE = re.compile(
    r"(?:^|[_\s\-])(?:95%?[\s_\-]*(?:ci|credible[\s_\-]*interval|confidence[\s_\-]*interval)[\s_\-]*(?:lo(?:w|wer)?|min)(?:[\s_\-]*bound)?|"
    r"ci[\s_\-]*(?:lo(?:w|wer)?|min)|"
    r"lo(?:w|wer)[\s_\-]*(?:95%?[\s_\-]*)?ci(?![\s_\-]*(?:up(?:per)?|hi(?:gh)?|max))|"
    r"lci|lower[\s_\-]*95%?[\s_\-]*(?:ci|conf(?:idence)?[\s_\-]*bound)?|"
    r"lower[\s_\-]*bound|low[\s_\-]*95|ci95\.low|lower)(?:$|[_\s\-])",
    re.IGNORECASE,
)
_HI_COL_RE = re.compile(
    r"(?:^|[_\s\-])(?:95%?[\s_\-]*(?:ci|credible[\s_\-]*interval|confidence[\s_\-]*interval)[\s_\-]*(?:hi(?:gh|gher)?|up(?:per)?|max)(?:[\s_\-]*bound)?|"
    r"ci[\s_\-]*(?:hi(?:gh|gher)?|up(?:per)?|max)|"
    r"(?:hi(?:gh|gher)?|up(?:per)?)[\s_\-]*(?:95%?[\s_\-]*)?ci(?![\s_\-]*(?:lo(?:w|wer)?|min))|"
    r"uci|upper[\s_\-]*95%?[\s_\-]*(?:ci|conf(?:idence)?[\s_\-]*bound)?|"
    r"upper[\s_\-]*bound|high[\s_\-]*95|ci95\.up|upper)(?:$|[_\s\-])",
    re.IGNORECASE,
)
_EXPLICIT_LO_SUFFIX_RE = re.compile(
    r"(?:ci[\s_\-]*(?:lo(?:w|wer)?|min)|(?:lo(?:w|wer)|lci|ll)(?:_\d+)?)$",
    re.IGNORECASE,
)
_EXPLICIT_HI_SUFFIX_RE = re.compile(
    r"(?:ci[\s_\-]*(?:hi(?:gh|gher)?|up(?:per)?|max)|(?:up(?:per)|uci|ul)(?:_\d+)?)$",
    re.IGNORECASE,
)
_NON_CI_BOUND_COL_RE = re.compile(
    r"(?:^|[_\s\-])(?:lower|upper)[\s_\-]+(?:respiratory|body|plane|panel|left|right|"
    r"jaw|limb|lobe|lip|incisor|arch|tooth|teeth|layer|rhombic|cutoff|threshold|"
    r"location|site|region|extremity|gi|tract|error|pretilt|xtilt|ytilt|tilt|face|delta|whiskers?)(?:$|[_\s\-])|"
    r"(?:^|[_\s\-])(?:location|count|site|region|panel|plane|body)[\s_\-]+(?:lower|upper)(?:$|[_\s\-])",
    re.IGNORECASE,
)
_PRISM_DF_ROW_LABEL_RE = re.compile(
    r"\(\s*dfn\s*,\s*dfd\s*\)|^\s*(?:f\*?|w)\s*\(\s*df",
    re.IGNORECASE,
)
_EXPLICIT_CI_COL_TOKEN_RE = re.compile(
    r"(?:95%?\s*ci|\bci\b|ci[\s_\-]|[\s_\-]ci\b|\blci\b|\buci\b|conf(?:idence)?|credible)",
    re.IGNORECASE,
)
_PM_COL_RE = re.compile(
    r"(?:^|[_\s\-])(?:ci[\s_\-]*half|half[\s_\-]*width|margin|ci[\s_\-]*margin|"
    r"pm|plus[\s_\-]*minus|ci[\s_\-]*delta)(?:$|[_\s\-])",
    re.IGNORECASE,
)
_SD_COL_RE = re.compile(
    r"(?:^|[_\s\-])(?:sd|std|stdev|std_?dev|sem|std_?err(?:or)?)(?:$|[_\s\-])",
    re.IGNORECASE,
)
_CI_STR_COL_RE = re.compile(r"(?:95%?\s*ci|^ci$|conf.*int)", re.IGNORECASE)

_NON_CI_INLINE_COL_RE = re.compile(
    r"(?:n\s*\(\s*%\s*\)|count\s*\(\s*%\s*\)|cases?\s*\(\s*%\s*\)|events?\s*\(\s*%\s*\)|"
    r"median\s*[\(\[]\s*(?:iqr|q1|q25|25%|range|min)|mean\s*[\(\[]\s*(?:sd|std|min|range)|"
    r"\biqr\b|interquartile|\brange\b|\bmin[\s/\-]+max\b|"
    r"\bstage\b|\bgrade\b|\btnm\b|^(?:c|p)?[tnm](?:[\s_\-]|$)|\bage\b|\bfollow[\s_\-]*up\b|"
    r"\bduration\b|\byears?\b|\bmonths?\b|\bdays?\b|\bnumber\s+of\b|\blikert\b)",
    re.IGNORECASE,
)
_DESCRIPTIVE_RANGE_CAPTION_RE = re.compile(
    r"(?:median\s*\(\s*(?:iqr|interquartile|range|min|q1|25)|"
    r"median\s+and\s+(?:interquartile\s+range|iqr)|"
    r"mean\s*\(\s*(?:sd|standard\s+deviation|range|min)|"
    r"values?\s+(?:are|shown|presented|expressed)\s+as\s+(?:median|mean|n\s*\(%))",
    re.IGNORECASE,
)
_EXPLICIT_CI_CAPTION_RE = re.compile(r"(?:95%?\s*ci|confidence\s+interval|credible\s+interval)", re.IGNORECASE)

_PVAL_COL_RE = re.compile(
    r"^(?:p|p[-_.\s]?val(?:ue)?s?|pval|p[-_.\s]?values?|"
    r"adj(?:usted)?[-_.\s]?p(?:[-_.\s]?val(?:ue)?)?|p[-_.\s]?adj(?:usted)?|padj|q[-_.\s]?val(?:ue)?|"
    r"fdr|bh[-_.\s]?fdr|perm[-_.\s]?fdr|fdr[-_.\s]?p(?:[-_.\s]?val(?:ue)?)?|"
    r"raw[-_.\s]?p(?:[-_.\s]?val(?:ue)?)?|"
    r"wilcoxon[_\s]?p(?:[_\s-]?val(?:ue)?)?|delong[_\s]?p(?:[_\s-]?val(?:ue)?)?|"
    r"mcnemar[_\s]?p(?:[_\s-]?val(?:ue)?)?|paired[-_\s]?p|p[-_\s]?diff|p[-_\s]?comp(?:arison)?)(?:_\d+)?$",
    re.IGNORECASE,
)
_PDIFF_COL_RE = re.compile(
    r"(?:(?:p[-_.\s]?val(?:ue)?|pval).*?(?:diff(?:erence)?|minimal|comp(?:arison)?|delong|lrt|change|nested)|"
    r"(?:delong|lrt|diff(?:erence)?)[-_\s]*p(?:[-_.\s]?val(?:ue)?)?)",
    re.IGNORECASE,
)
_PVAL_EXCLUDE_DOMAIN_RE = re.compile(
    r"(?:log\d*|ln\b|neglog|mlog|score|rank|%|pct|percent|ratio|fold|fc\b)",
    re.IGNORECASE,
)
_RAW_INTENSITY_COL_RE = re.compile(
    r"(?:log2?area|area_?mean|intensity|abundance|expression|counts|tpm|fpkm|rpkm|rfu|mfi|signal)",
    re.IGNORECASE,
)
_N_COL_RE = re.compile(
    r"^(?:n|n[-_\s]?total|n[-_\s]?test|n[-_\s]?samples?|n[-_\s]?patients?|n[-_\s]?donors?|"
    r"n[-_\s]?subjects?|n[-_\s]?individuals?|n[-_\s]?cases?|n[-_\s]?min[-_\s]?max|"
    r"sample[-_\s]?size|cohort[-_\s]?size|total[-_\s]?n|total|#\s*(?:total\s*)?samples?)$",
    re.IGNORECASE,
)
_DELTA_COL_RE = re.compile(
    r"^(?:delta|diff|difference|delta_?auc|auc_?diff|delta_?metric|effect_?size|improvement|abs_?diff|"
    r"difference\s+of\s+model.*)$",
    re.IGNORECASE,
)
_UNIT_BOUNDED_METRIC_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:auc|auroc|auprc|roc_?auc|pr_?auc|c_?index|concordance|"
    r"acc(?:uracy)?|sens(?:itivity)?|spec(?:ificity)?|ppv|npv|f1(?:_?score)?|"
    r"recall|precision|brier|r2|r_?squared)(?:$|[_\s\-\)\]/%])",
    re.IGNORECASE,
)
_STRICT_ML_ROW_LABEL_RE = re.compile(
    r"^(?:auc|auroc|auprc|roc[-_\s]?auc|pr[-_\s]?auc|c[-_\s]?index|concordance|"
    r"accuracy|sensitivity|specificity|ppv|npv|f1(?:[-_\s]?score)?|"
    r"recall|precision|brier|rmse|mae|r2|r\^?2)(?:\s*\(%\))?$",
    re.IGNORECASE,
)
_NON_NEGATIVE_UNIT_METRIC_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:auc|auroc|auprc|roc_?auc|pr_?auc|c_?index|concordance|"
    r"acc(?:uracy)?|sens(?:itivity)?|spec(?:ificity)?|ppv|npv|f1(?:_?score)?|"
    r"recall|precision|brier|survival|prob(?:ability)?)(?:$|[_\s\-\)\]/%])",
    re.IGNORECASE,
)
_DIFF_OR_SHIFT_NAME_RE = re.compile(
    r"(?:delta|diff|change|gain|improv|shift|bias|error|resid|log|logit|slope|coef|beta|mean_?diff)",
    re.IGNORECASE,
)
_NOT_ESTIMATE_COL_RE = re.compile(
    r"^(?:n|n[-_\s]?total|n[-_\s]?samples?|count|counts|cases|events|sample[-_\s]?size|id|index|idx|rank|"
    r"fold|k[-_\s]?fold|p|p[-_.\s]?val(?:ue)?s?|pval|adj(?:usted)?[-_.\s]?p(?:[-_.\s]?val(?:ue)?)?|"
    r"fdr|padj|q[-_.\s]?val(?:ue)?s?|se|sd|sem|std[-_.\s]?err(?:or)?|std[-_.\s]?dev|stddev|ci[-_\s]?level|"
    r"z|z[-_.\s]?val(?:ue)?|z[-_.\s]?stat|t|t[-_.\s]?stat|chi2|chisq|df|width|ci[-_\s]?width|err|weight|order)$",
    re.IGNORECASE,
)
_NOT_ESTIMATE_TOKEN_RE = re.compile(
    r"(?:(?:^|[_\s\-])(?:se|sd|std|stddev|std_?dev|sem|std_?err(?:or)?|stderr|sigma|"
    r"chi2|chisq|f_?stat|t_?stat|z_?stat|z_?score|wald|"
    r"err|var|variance|width|ci_?width|ci_?level|conf_?level|"
    r"pval|p_?val(?:ue)?|fdr|padj|qval|q_?val|ll|ul|lci|uci)(?:$|[_\s\-])|"
    r"^(?:abs|max|min)[_\s\-])",
    re.IGNORECASE,
)
_GSEA_PATHWAY_HDR_RE = re.compile(
    r"^(?:gene[\s_\-]?set|geneset|pathway|go[\s_\-]?id|go[\s_\-]?term|nes|es|enrichment[\s_\-]?score)$",
    re.IGNORECASE,
)
_REF_ROW_LABEL_RE = re.compile(
    r"(?:^|[\s_\-\(\[/])(?:ref(?:erence)?|baseline|control|normal|unexposed|q1|"
    r"quartile[\s_\-]*1|tertile[\s_\-]*1|quintile[\s_\-]*1|decile[\s_\-]*1|"
    r"low[\s_\-]*risk|lowest|medium|moderate|none|no|0\s*\(ref\))(?:$|[\s_\-\)\]/])",
    re.IGNORECASE,
)
_RATIO_METRIC_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:hr|or|irr|rr|hazard|odds|ratio)(?:$|[_\s\-\(\)\]/])",
    re.IGNORECASE,
)
_CURVE_HEADER_RE = re.compile(
    r"^(?:x|y|fpr|tpr|time|days|months|years|surv|recall|precision|"
    r"threshold|cutoff|spec|sens|1-spec|curve|group|model)(?:$|[_\s\-])",
    re.IGNORECASE,
)
_CURVE_SHEET_RE = re.compile(r"(?:roc|pr_?curve|km|kaplan|surv|curve|fig)", re.IGNORECASE)

# Algebraic self-consistency column patterns (supporting prefixed regression columns like 'slope1 SE', 'slope1 t')
_SE_COL_RE = re.compile(
    r"(?:^|[_\s.])(?:se|s\.e\.|std[-_.\s]?err(?:or)?|stderr|lfcse|se[-_.\s]?beta|beta[-_.\s]?se|"
    r"se[-_.\s]?log|log[-_.\s]?se|se[-_.\s]?coef|se[-_.\s]?est(?:imate)?)$",
    re.IGNORECASE,
)
_BETA_COL_RE = re.compile(
    r"(?:^|[_\s.])(?:beta(?:[\s_\-]+est(?:imate)?)?|b|coef(?:ficient)?|estimate|est|"
    r"log2?[-_\s]?f(?:old)?[-_\s]?c(?:hange)?|log[-_.\s]?fc|avg[-_.\s]?log2?fc|"
    r"slope\d*[\s_\-]+est(?:imate)?|slope|effect(?:[-_.\s]?size)?|log[-_.\s]?or|log[-_.\s]?hr|diff(?:erence)?)$",
    re.IGNORECASE,
)
_RATIO_EST_COL_RE = re.compile(
    r"^(?:or|hr|irr|rr|st\.?\s*or|st\.?\s*hr|odds[-_.\s]?ratio|hazard[-_.\s]?ratio|exp[-_.\s]?coef|fold[-_\s]?change)$",
    re.IGNORECASE,
)
_Z_COL_RE = re.compile(
    r"(?:^|[_\s.])(?:z|z[-_.\s]?val(?:ue)?|z[-_.\s]?stat(?:istic)?|z[-_.\s]?score|wald[-_.\s]?z|stat)$",
    re.IGNORECASE,
)
_T_COL_RE = re.compile(r"(?:^|[_\s.])(?:t|t[-_.\s]?val(?:ue)?|t[-_.\s]?stat(?:istic)?)$", re.IGNORECASE)
_DF_COL_RE = re.compile(r"^(?:df|dof|deg(?:rees)?[-_.\s]?freedom)$", re.IGNORECASE)
_CHI2_COL_RE = re.compile(
    r"^(?:chi2|chisq|chi[-_.\s]?sq(?:uared)?|wald[-_.\s]?chi2|lrt[-_.\s]?stat|f[-_.\s]?stat(?:istic)?)$",
    re.IGNORECASE,
)
_CORR_COL_RE = re.compile(
    r"^(?:r|rho|cor(?:r(?:elation)?)?|corr[-_\s]?coef|pearson[-_.\s]?r|spearman[-_.\s]?rho)$",
    re.IGNORECASE,
)

# Omics / GWAS / pathway / scRNA exploratory triage patterns (routes generic microscopic P to P2 or suppresses under GWAS profile; NEVER disables P0 STAT-006)
_OMICS_HEADER_RE = re.compile(
    r"(?:^|[_\s\-.])(?:gene|genes|gene_?id|gene_?name|gene_?symbol|ensembl|entrez|entrezgenesymbol|symbol|"
    r"transcript|probe|cpg|snp|rsid|variant|locus|chr|chromosome|bp|pos|allele|ea|nea|eaf|maf|"
    r"pathway|go_?id|go_?term|kegg|reactome|hallmark|gsea|nes|leading_?edge|geneset|"
    r"term|description|overlap|odds_?ratio|combined_?score|"
    r"cluster|pct\.1|pct\.2|avg_?log2?fc|log2?[-_\s]?fold[-_\s]?change|log2?foldchange|logfc|basemean|lfcse|"
    r"aptamer|aptamer_?name|seqid|uniprot|protein|peptide|metabolite|lipid|otu|asv|taxon|species|genus|phylum|"
    r"cell_?type|celltype|chem_?id)(?:$|[_\s\-.])",
    re.IGNORECASE,
)
_OMICS_SHEET_RE = re.compile(
    r"(?:gsea|go_|go\b|kegg|reactome|enrich|pathway|kea3|deg\b|degs|dep\b|deps|deseq|edger|limma|"
    r"marker|seurat|scrna|snrna|cluster|gwas|ewas|eqtl|pqtl|mqtl|proteom|metabolom|manhattan|"
    r"aptamer|olink|soma|lipid|microb|diff_?exp|mwu\b|volcano|"
    r"t\s+and\s+nk|b\s+cells|stromal|tumor\s+cells|overlapped\s+genes|expressed\s+proteins|"
    r"immune_?checkpoint|cytokine|cm_|ec_|piecewise|brown[\s\-]?forsythe)",
    re.IGNORECASE,
)
_ML_PERF_HEADER_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:auc|auroc|auprc|roc_?auc|pr_?auc|c_?index|concordance|acc(?:uracy)?|"
    r"sens(?:itivity)?|spec(?:ificity)?|ppv|npv|f1(?:_?score)?|brier|rmse|mae|mse|r2|"
    r"delong|mcnemar|method1|method2|finetuning|k_?folds?|n_?folds?)(?:$|[_\s\-\)\]/%])",
    re.IGNORECASE,
)
_STAT_METRIC_ERR_COL_RE = re.compile(
    r"(?:^|[_\s\-\(\[/])(?:mean|median|score|ci|95%?\s*ci|mae|rmse|mse|r2|r_?squared|"
    r"band_?gap|density|efficiency|pce|formation_?energy)(?:$|[_\s\-\)\]/%])",
    re.IGNORECASE,
)

# Semantic mismatch tokens for CORE-STAT-003 cross-table guard
_HORIZON_RE = re.compile(
    r"(?:^|[\s_\-\(\[/])(\d+)\s*[-_\s]?(y(?:ear|r)?s?|m(?:onth|o)?s?|d(?:ay)?s?)(?:$|[\s_\-\)\]/])",
    re.IGNORECASE,
)
_COHORT_SPLIT_TOKENS = {
    "train": re.compile(r"\b(?:train|training|dev|development|discovery)\b", re.I),
    "val": re.compile(r"\b(?:val|validation|test|testing|external|holdout|replication)\b", re.I),
}
_SEX_TOKENS = {
    "male": re.compile(r"\b(?:male|males|men)\b", re.I),
    "female": re.compile(r"\b(?:female|females|women)\b", re.I),
}
_ENDPOINT_TOKENS = {
    "os": re.compile(r"\b(?:os|overall[\s_\-]*survival)\b", re.I),
    "pfs": re.compile(r"\b(?:pfs|progression[\s_\-]*free)\b", re.I),
    "dfs": re.compile(r"\b(?:dfs|disease[\s_\-]*free|rfs|recurrence[\s_\-]*free)\b", re.I),
    "css": re.compile(r"\b(?:css|dss|cancer[\s_\-]*specific|disease[\s_\-]*specific)\b", re.I),
}
_ASSAY_TOKENS = {
    "snp": re.compile(r"\b(?:snp|prs|pgs|gwas|genomic|genotype)\b", re.I),
    "methyl": re.compile(r"\b(?:methyl|cpg|dnam|epigen)\b", re.I),
    "protein": re.compile(r"\b(?:protein|proteom|olink|soma|aptamer)\b", re.I),
    "metabol": re.compile(r"\b(?:metabol|lipid)\b", re.I),
    "antibody": re.compile(r"\b(?:antibod|igg|igm|iga|serolog|neutraliz)\b", re.I),
    "tcell": re.compile(r"\b(?:t[\s_\-]*cell|cd4|cd8|elispot)\b", re.I),
}

_BOOTSTRAP_CANDIDATES = (50, 100, 200, 250, 500, 1000, 2000, 5000, 10000)
_Z_95 = 1.959963984540054


@dataclass(slots=True)
class CIRecord:
    """Single parsed confidence interval observation from a table row."""

    table_name: str
    source_file: str | None
    row_index: int
    row_key: str
    metric_name: str
    estimate: float | None
    lo: float
    hi: float
    decimals: int
    n_sample: float | None = None
    is_unit_bounded: bool = False
    is_pm_format: bool = False
    sheet_base_name: str | None = None
    row_label_raw: str = ""
    row_has_numeric_p: bool = False
    row_p_val: float | None = None
    source_strategy: int = 1
    is_percent_scale: bool = False

    @property
    def width(self) -> float:
        return self.hi - self.lo

    @property
    def half_width(self) -> float:
        return 0.5 * (self.hi - self.lo)


def _clean_ws(s: str) -> str:
    if "\xa0" not in s and "\u202f" not in s and "\u2009" not in s and "  " not in s and "\t" not in s and "\n" not in s:
        return s.strip()
    return re.sub(r"[\s\xa0\u202f\u2009]+", " ", s).strip()


def _count_decimals(token: str) -> int:
    s = _clean_ws(token)
    if "e" in s.lower():
        return 4
    if "." in s:
        return len(s.split(".", 1)[1])
    return 0


def _normal_two_sided_p_log10(z: float) -> tuple[float, float]:
    """Exact two-sided standard normal P-value and log10(P) without float64 underflow."""
    az = abs(float(z))
    if not math.isfinite(az):
        return 0.0, -math.inf
    if az == 0.0:
        return 1.0, 0.0
    if az <= 35.0:
        p = math.erfc(az / math.sqrt(2.0))
        if p > 0.0:
            return min(1.0, p), math.log10(p)
    inv_z2 = 1.0 / (az * az)
    series = max(1e-12, 1.0 - inv_z2 + 3.0 * inv_z2 * inv_z2)
    log_p = 0.5 * math.log(2.0 / math.pi) - 0.5 * az * az - math.log(az) + math.log(series)
    log10_p = log_p / math.log(10.0)
    p = math.exp(log_p) if log_p > -745.0 else 0.0
    return min(1.0, p), log10_p


def _student_t_two_sided_log10_p(t_val: float, df: float) -> float:
    """Accurate log10 two-sided Student-t tail via Wallace's z-transformation (never underflows)."""
    at = abs(float(t_val))
    if not math.isfinite(at) or df <= 0 or at == 0.0:
        return 0.0
    z_eq = math.sqrt(df * math.log1p((at * at) / df))
    if df >= 2.0:
        z_eq *= (df - 0.125) / (df + 0.125)
    _, log10_p = _normal_two_sided_p_log10(z_eq)
    return log10_p


def _log_comb(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


def exact_binomial_test(
    k: int,
    n: int,
    p0: float = 0.5,
    alternative: str = "two-sided",
) -> dict[str, Any]:
    """Exact binomial test computed in log-space using stdlib math.lgamma."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"Invalid binomial parameters k={k}, n={n}")
    if not (0.0 <= p0 <= 1.0):
        raise ValueError(f"p0 must be in [0, 1], got {p0}")
    if n == 0:
        return {"k": k, "n": n, "p0": p0, "p_value": 1.0, "log10_p_value": 0.0}

    def _log_pmf(j: int) -> float:
        if p0 == 0.0:
            return 0.0 if j == 0 else -math.inf
        if p0 == 1.0:
            return 0.0 if j == n else -math.inf
        return _log_comb(n, j) + j * math.log(p0) + (n - j) * math.log1p(-p0)

    def _logsumexp(vals: list[float]) -> float:
        finite = [v for v in vals if math.isfinite(v)]
        if not finite:
            return -math.inf
        m = max(finite)
        return m + math.log(sum(math.exp(v - m) for v in finite))

    if alternative == "greater":
        log_p = _logsumexp([_log_pmf(j) for j in range(k, n + 1)])
    elif alternative == "less":
        log_p = _logsumexp([_log_pmf(j) for j in range(0, k + 1)])
    elif alternative == "two-sided":
        if abs(p0 - 0.5) < 1e-12:
            tail_k = max(k, n - k)
            log_tail = _logsumexp([_log_pmf(j) for j in range(tail_k, n + 1)])
            log_p = min(0.0, log_tail + math.log(2.0))
        else:
            lp_k = _log_pmf(k)
            log_p = _logsumexp([_log_pmf(j) for j in range(0, n + 1) if _log_pmf(j) <= lp_k + 1e-12])
    else:
        raise ValueError(f"Unknown alternative: {alternative}")

    log_p = min(0.0, log_p)
    p_val = math.exp(log_p) if log_p > -745.0 else 0.0
    return {
        "k": k,
        "n": n,
        "p0": p0,
        "alternative": alternative,
        "p_value": min(1.0, p_val),
        "log10_p_value": log_p / math.log(10.0) if math.isfinite(log_p) else -math.inf,
    }


def exact_mcnemar_test(b: int, c: int) -> dict[str, Any]:
    """Exact two-sided McNemar binomial test plus Edwards continuity-corrected chi2."""
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative: b={b}, c={c}")
    d = b + c
    if d == 0:
        return {
            "b": b,
            "c": c,
            "n_discordant": 0,
            "p_value": 1.0,
            "log10_p_value": 0.0,
            "chi2_edwards": 0.0,
        }
    res = exact_binomial_test(max(b, c), d, p0=0.5, alternative="two-sided")
    chi2_cc = (max(0.0, abs(b - c) - 1.0) ** 2) / float(d)
    return {
        "b": b,
        "c": c,
        "n_discordant": d,
        "p_value": res["p_value"],
        "log10_p_value": res["log10_p_value"],
        "chi2_edwards": chi2_cc,
    }


def min_mcnemar_p_for_net_diff(net_diff_count: int) -> tuple[float, float]:
    """Smallest mathematically possible two-sided McNemar P-value for net difference |b - c|."""
    d = max(0, int(net_diff_count))
    if d == 0:
        return 1.0, 0.0
    log10_p = min(0.0, (1 - d) * math.log10(2.0))
    p = min(1.0, 10.0**log10_p) if log10_p > -323.0 else 0.0
    return p, log10_p


def paired_z_sensitivity_check(
    delta: float,
    se1: float | None = None,
    se2: float | None = None,
    se_diff: float | None = None,
    p_reported: float | None = None,
    rhos: tuple[float, ...] = (0.0, 0.5, 0.8, 0.9, 0.95),
) -> dict[str, Any]:
    """Normal-approximation paired-Z sensitivity grid across correlations rho."""
    abs_d = abs(float(delta))
    grid: dict[str, dict[str, float]] = {}

    if se_diff is not None and se_diff > 0.0:
        z = abs_d / float(se_diff)
        p, log10_p = _normal_two_sided_p_log10(z)
        grid["direct"] = {"se_diff": float(se_diff), "z": z, "p_value": p, "log10_p": log10_p}
    elif se1 is not None and se2 is not None and se1 > 0.0 and se2 > 0.0:
        for rho in rhos:
            var_d = max(1e-24, se1 * se1 + se2 * se2 - 2.0 * rho * se1 * se2)
            sed = math.sqrt(var_d)
            z = abs_d / sed
            p, log10_p = _normal_two_sided_p_log10(z)
            grid[f"rho={rho:.2f}"] = {"rho": rho, "se_diff": sed, "z": z, "p_value": p, "log10_p": log10_p}

    inconsistent = False
    max_rho_key = f"rho={max(rhos):.2f}" if rhos else "direct"
    ref_entry = grid.get("direct") or grid.get(max_rho_key)
    if p_reported is not None and ref_entry is not None and p_reported > 0.0:
        log10_rep = math.log10(p_reported)
        ref_p = ref_entry["p_value"]
        ref_log10_p = ref_entry["log10_p"]
        if p_reported < 1e-4 and ((ref_p > 0.05) or (log10_rep < ref_log10_p - 5.0)):
            inconsistent = True
    elif p_reported == 0.0 and ref_entry is not None and ref_entry["p_value"] > 1e-4:
        inconsistent = True

    return {
        "delta": abs_d,
        "p_reported": p_reported,
        "sensitivity_grid": grid,
        "contradicts_reported_p": inconsistent,
    }


def _parse_p_value_cell_unbounded(val: Any, raw_str: str = "") -> tuple[float | None, bool]:
    """Parse numeric or string P-value cell WITHOUT clipping to [0, 1] (used for STAT-006 domain checks)."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        return (f, False) if math.isfinite(f) else (None, False)
    s = _clean_ws(raw_str or (str(val) if val is not None else ""))
    if not s:
        return None, False
    m = _PVAL_SCI_RE.match(s)
    if not m:
        return None, False
    op, mant_s, exp1, exp2 = m.group(1), m.group(2), m.group(3), m.group(4)
    try:
        mant = float(mant_s)
        exp = int(exp1) if exp1 is not None else (int(exp2) if exp2 is not None else 0)
        p = mant * (10.0**exp)
    except (ValueError, OverflowError):
        return None, False
    if not math.isfinite(p):
        return None, False
    return p, (op in ("<", "≤"))


def _parse_p_value_cell(val: Any, raw_str: str = "") -> tuple[float | None, bool]:
    """Parse numeric or string P-value cell into (p_float, is_inequality_less_than) within [0, 1]."""
    p, is_lt = _parse_p_value_cell_unbounded(val, raw_str=raw_str)
    if p is None or not (0.0 <= p <= 1.0):
        return None, False
    return p, is_lt


def _raw_cell(table: TableData, r_idx: int, c_idx: int) -> str:
    if r_idx < len(table.raw_rows) and c_idx < len(table.raw_rows[r_idx]):
        return str(table.raw_rows[r_idx][c_idx])
    if r_idx < len(table.rows) and c_idx < len(table.rows[r_idx]) and table.rows[r_idx][c_idx] is not None:
        return str(table.rows[r_idx][c_idx])
    return ""


def _to_float_or_none(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        f = float(val)
        return f if math.isfinite(f) else None
    try:
        f = float(_clean_ws(str(val)))
        return f if math.isfinite(f) else None
    except ValueError:
        return None


def _parse_n_cell(val: Any) -> float | None:
    """Parse sample-size cell including '450-460' ranges (returning the upper bound)."""
    f = _to_float_or_none(val)
    if f is not None and f > 0:
        return f
    if isinstance(val, str):
        m = re.match(r"^\s*(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)\s*$", val.strip())
        if m:
            hi = float(m.group(2))
            return hi if hi > 0 else None
    return None


def _normalize_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", _clean_ws(text).lower()).strip("_")


def _detect_unaligned_roc_columns(table: TableData, lo_j: int, hi_j: int) -> bool:
    """Detect ROC/PR sheets storing separate unaligned (x_min, y_min) and (x_max, y_max) polylines."""
    if table.n_rows < 30:
        return False
    headers = table.headers
    h_lo = _clean_ws(headers[lo_j]).lower()
    h_hi = _clean_ws(headers[hi_j]).lower()
    if not (
        re.search(r"\b(?:tpr|fpr|sens|spec|recall|precision)\b", h_lo)
        and re.search(r"\b(?:tpr|fpr|sens|spec|recall|precision)\b", h_hi)
    ):
        return False
    x_lo_j = lo_j - 1 if lo_j > 0 else None
    x_hi_j = hi_j - 1 if hi_j > 0 else None
    if x_lo_j is not None and x_hi_j is not None and x_lo_j != x_hi_j:
        hx_lo = _clean_ws(headers[x_lo_j]).lower()
        hx_hi = _clean_ws(headers[x_hi_j]).lower()
        if re.search(r"\b(?:fpr|tpr|1-spec|recall|x)\b", hx_lo) and re.search(r"\b(?:fpr|tpr|1-spec|recall|x)\b", hx_hi):
            n_diff_x = 0
            n_both = 0
            n_lo_only = 0
            n_hi_only = 0
            for row in table.rows:
                v_lo = _to_float_or_none(row[x_lo_j]) if x_lo_j < len(row) else None
                v_hi = _to_float_or_none(row[x_hi_j]) if x_hi_j < len(row) else None
                if v_lo is not None and v_hi is not None:
                    n_both += 1
                    if abs(v_lo - v_hi) > 1e-4:
                        n_diff_x += 1
                elif v_lo is not None:
                    n_lo_only += 1
                elif v_hi is not None:
                    n_hi_only += 1
            if n_both >= 20 and (n_diff_x / n_both >= 0.20 or abs(n_lo_only - n_hi_only) >= 5):
                return True
    return False


def _is_descriptive_non_ci_table(table: TableData) -> bool:
    """Return True if table captions explicitly describe Median (IQR) / Mean (SD) / n (%) with NO CI mention."""
    cap = " ".join(table.caption_lines)
    if not cap:
        return False
    if _EXPLICIT_CI_CAPTION_RE.search(cap):
        return False
    return bool(_DESCRIPTIVE_RANGE_CAPTION_RE.search(cap))


def _is_omics_exploratory_table(table: TableData, has_ml_perf_context: bool) -> bool:
    """Identify exploratory omics / GWAS / enrichment / scRNA / differential-expression tables."""
    if has_ml_perf_context:
        return False
    clean_headers = [_clean_ws(h) for h in table.headers]
    omics_hdr_hits = sum(1 for h in clean_headers if _OMICS_HEADER_RE.search(h))
    sheet_text = f"{table.sheet_base_name or table.name} {' '.join(table.caption_lines[:2])}"
    omics_sheet_hit = bool(_OMICS_SHEET_RE.search(sheet_text))
    if omics_hdr_hits >= 2:
        return True
    if omics_hdr_hits >= 1 and (omics_sheet_hit or table.n_rows >= 80):
        return True
    if omics_sheet_hit and table.n_rows >= 15:
        return True
    return False


def is_gwas_or_high_dim_table(
    table: TableData,
    suppress_rules: Sequence[Any] | None = None,
) -> bool:
    """Return True if table is GWAS/high-dimensional omics where profile requests microscopic-P suppression."""
    clean_headers = [_clean_ws(h) for h in table.headers]
    has_ml_perf = any(_ML_PERF_HEADER_RE.search(h) for h in clean_headers)
    if has_ml_perf:
        return False
    if _is_omics_exploratory_table(table, has_ml_perf_context=False):
        return True
    sheet_txt = f"{table.sheet_base_name or table.name} {' '.join(table.caption_lines[:2])} {' '.join(clean_headers)}"
    for sr in (suppress_rules or ()):
        if isinstance(sr, dict):
            rid = str(sr.get("rule_id", "")).lower()
            pat = str(sr.get("pattern", ""))
            if rid in ("gwas_microscopic_p", "high_dim_p_values", "core-stat-005") and pat:
                if re.search(pat, sheet_txt, re.I):
                    return True
    return False


def _profile_requests_gwas_suppression(suppress_rules: Sequence[Any] | None) -> bool:
    for sr in (suppress_rules or ()):
        if isinstance(sr, str) and sr.strip().lower() in ("gwas_microscopic_p", "high_dim_p_values"):
            return True
        if isinstance(sr, dict) and str(sr.get("rule_id", "")).strip().lower() in (
            "gwas_microscopic_p",
            "high_dim_p_values",
        ):
            return True
    return False


def extract_ci_records(table: TableData) -> list[CIRecord]:
    """Extract structured CI records from inline formatted cells or paired low/high columns."""
    if not table.headers or not table.rows:
        return []

    n_cols = len(table.headers)
    headers = [_clean_ws(h) for h in table.headers]

    n_col_idx: int | None = None
    for j, h in enumerate(headers):
        if _N_COL_RE.match(h):
            n_col_idx = j
            break

    pval_cols = [j for j, h in enumerate(headers) if _PVAL_COL_RE.match(h)]

    key_col_indices: list[int] = []
    for j, h in enumerate(headers):
        hl = h.lower()
        if (
            j == n_col_idx
            or _UNIT_BOUNDED_METRIC_RE.search(h)
            or _LO_COL_RE.search(h)
            or _HI_COL_RE.search(h)
            or _PM_COL_RE.search(h)
            or _CI_STR_COL_RE.search(h)
            or _PVAL_COL_RE.match(h)
            or _DELTA_COL_RE.match(h)
        ):
            continue
        sample_cells = [_clean_ws(_raw_cell(table, r, j)) for r in range(min(5, len(table.rows)))]
        if any(_INLINE_CI_RE.match(s) or _INLINE_PM_RE.match(s) for s in sample_cells if s):
            continue
        if any(
            k in hl
            for k in (
                "model",
                "method",
                "task",
                "cohort",
                "dataset",
                "endpoint",
                "subgroup",
                "name",
                "metric",
                "outcome",
                "algorithm",
                "comparison",
                "feature",
                "marker",
                "variable",
                "diagnosis",
                "cancer",
                "curve",
                "geneset",
                "material",
                "property",
                "target",
            )
        ):
            key_col_indices.append(j)
    if not key_col_indices:
        for j in range(min(2, n_cols)):
            sample_cells = [_clean_ws(_raw_cell(table, r, j)) for r in range(min(5, len(table.rows)))]
            if any(_INLINE_CI_RE.match(s) or _INLINE_PM_RE.match(s) for s in sample_cells if s):
                continue
            str_hits = sum(1 for row in table.rows[:20] if j < len(row) and isinstance(row[j], str))
            if str_hits >= max(1, min(len(table.rows), 20) // 2):
                key_col_indices.append(j)
                break

    def _row_key_and_label(r_idx: int) -> tuple[str, str]:
        parts: list[str] = []
        raw_parts: list[str] = []
        row = table.rows[r_idx]
        for j in key_col_indices:
            if j < len(row) and row[j] is not None and str(row[j]).strip():
                s = _clean_ws(str(row[j]))
                parts.append(_normalize_key(s))
                raw_parts.append(s)
        if not raw_parts:
            for j in range(min(3, len(row))):
                if isinstance(row[j], str) and row[j].strip():
                    raw_parts.append(_clean_ws(row[j]))
        return ("|".join(parts) if parts else f"row_{r_idx}"), " ".join(raw_parts)

    def _row_n(r_idx: int) -> float | None:
        if n_col_idx is None or n_col_idx >= len(table.rows[r_idx]):
            return None
        return _parse_n_cell(table.rows[r_idx][n_col_idx])

    def _row_p_info(r_idx: int, col_j: int | None = None) -> tuple[bool, float | None]:
        if not pval_cols:
            return False, None
        row = table.rows[r_idx]
        ordered = pval_cols
        if col_j is not None and len(pval_cols) > 1:
            right = [pj for pj in pval_cols if pj > col_j]
            left = [pj for pj in pval_cols if pj <= col_j]
            ordered = right + left
        for pj in ordered:
            if pj < len(row):
                pv, _ = _parse_p_value_cell(row[pj], _raw_cell(table, r_idx, pj))
                if pv is not None:
                    return True, pv
        return False, None

    records: list[CIRecord] = []
    used_cols: set[int] = set()
    base_sheet = table.sheet_base_name or table.name

    def _is_valid_est_header(h: str) -> bool:
        if _NOT_ESTIMATE_COL_RE.match(h) or _NOT_ESTIMATE_TOKEN_RE.search(h):
            return False
        if _LO_COL_RE.search(h) or _HI_COL_RE.search(h) or _PVAL_COL_RE.match(h):
            return False
        return True

    # Strategy 1: Paired low/high columns (v0.3.1 guards: anatomy exclusion, compound prefix disambiguation, non-estimate rejection)
    lo_cols = [
        j
        for j, h in enumerate(headers)
        if _LO_COL_RE.search(h)
        and not _ERR_OFFSET_COL_RE.search(h)
        and not (_NON_CI_BOUND_COL_RE.search(h) and not _EXPLICIT_CI_COL_TOKEN_RE.search(h))
        and not (_EXPLICIT_HI_SUFFIX_RE.search(h) and not _EXPLICIT_LO_SUFFIX_RE.search(h))
    ]
    hi_cols = [
        j
        for j, h in enumerate(headers)
        if _HI_COL_RE.search(h)
        and not _ERR_OFFSET_COL_RE.search(h)
        and not (_NON_CI_BOUND_COL_RE.search(h) and not _EXPLICIT_CI_COL_TOKEN_RE.search(h))
        and not (_EXPLICIT_LO_SUFFIX_RE.search(h) and not _EXPLICIT_HI_SUFFIX_RE.search(h))
    ]
    matched_pairs: list[tuple[int | None, int, int, str]] = []

    used_hi: set[int] = set()
    for lo_j in lo_cols:
        lo_prefix = _normalize_key(_LO_COL_RE.sub("", headers[lo_j]))
        lo_has_ci_tok = bool(_EXPLICIT_CI_COL_TOKEN_RE.search(headers[lo_j]))
        best_hi: int | None = None
        for hi_j in hi_cols:
            if hi_j in used_hi or hi_j == lo_j:
                continue
            hi_prefix = _normalize_key(_HI_COL_RE.sub("", headers[hi_j]))
            if lo_prefix and lo_prefix == hi_prefix:
                best_hi = hi_j
                break
        if best_hi is None:
            after_cands = [h_j for h_j in hi_cols if h_j not in used_hi and h_j > lo_j]
            if after_cands:
                cand_hi = min(after_cands)
                hi_has_ci_tok = bool(_EXPLICIT_CI_COL_TOKEN_RE.search(headers[cand_hi]))
                if lo_has_ci_tok or hi_has_ci_tok or (cand_hi - lo_j) <= 3:
                    best_hi = cand_hi
            else:
                before_cands = [h_j for h_j in hi_cols if h_j not in used_hi and h_j == lo_j - 1]
                if before_cands:
                    best_hi = before_cands[0]

        if best_hi is not None:
            used_hi.add(best_hi)
            if _detect_unaligned_roc_columns(table, lo_j, best_hi):
                used_cols.update({lo_j, best_hi})
                continue

            est_j: int | None = None
            metric_name = _LO_COL_RE.sub("", headers[lo_j]).strip("_ -") or headers[lo_j]
            if lo_prefix:
                exact_cand: int | None = None
                suffixed_cand: int | None = None
                for k_j, kh in enumerate(headers):
                    if k_j in (lo_j, best_hi) or k_j in used_cols or not _is_valid_est_header(kh):
                        continue
                    nk = _normalize_key(kh)
                    if nk in (f"{lo_prefix}_b", f"{lo_prefix}_mean", f"{lo_prefix}_est", f"{lo_prefix}_beta"):
                        suffixed_cand = k_j
                        break
                    if nk == lo_prefix and exact_cand is None:
                        exact_cand = k_j
                picked = suffixed_cand if suffixed_cand is not None else exact_cand
                if picked is not None:
                    est_j = picked
                    metric_name = headers[picked]
            if est_j is None:
                base_left = min(lo_j, best_hi) - 1
                has_nearby_mean = any(
                    0 <= m_j < len(headers)
                    and m_j not in (lo_j, best_hi)
                    and bool(re.search(r"(?:^|[_\s\-])mean(?:$|[_\s\-])", headers[m_j], re.I))
                    for m_j in range(max(0, base_left - 3), min(len(headers), max(lo_j, best_hi) + 3))
                )
                for step_back in (0, 1, 2):
                    cand_j = base_left - step_back
                    if (
                        cand_j < 0
                        or cand_j in used_cols
                        or cand_j in (lo_j, best_hi)
                        or cand_j in key_col_indices
                        or cand_j == n_col_idx
                    ):
                        continue
                    ch = headers[cand_j]
                    if not _is_valid_est_header(ch):
                        continue
                    # Do not erroneously bind a `median` column to a sibling `mean`'s confidence interval
                    if has_nearby_mean and re.search(r"(?:^|[_\s\-])median(?:$|[_\s\-])", ch, re.I):
                        continue
                    if step_back > 0:
                        nch = _normalize_key(ch)
                        if not (
                            (lo_prefix and (nch == lo_prefix or nch.startswith(f"{lo_prefix}_") or lo_prefix in nch))
                            or re.search(r"(?:^|_)(?:mean|est|estimate|b|beta|coef|auc|auroc|auprc|hr|or|score|rate)$", nch)
                        ):
                            continue
                    num_hits = sum(
                        1
                        for row in table.rows[:20]
                        if cand_j < len(row) and _to_float_or_none(row[cand_j]) is not None
                    )
                    if num_hits >= max(1, min(len(table.rows), 20) // 2):
                        est_j = cand_j
                        metric_name = ch
                        break
                    break

            matched_pairs.append((est_j, lo_j, best_hi, metric_name))
            used_cols.update({lo_j, best_hi})
            if est_j is not None:
                used_cols.add(est_j)

    for est_j, lo_j, hi_j, metric_name in matched_pairs:
        is_unit = bool(_UNIT_BOUNDED_METRIC_RE.search(metric_name))
        is_pct = "%" in re.sub(r"\b(?:90|95|99)%", "", metric_name)
        for r_idx, row in enumerate(table.rows):
            lo_v = _to_float_or_none(row[lo_j] if lo_j < len(row) else None)
            hi_v = _to_float_or_none(row[hi_j] if hi_j < len(row) else None)
            if lo_v is None or hi_v is None:
                continue
            est_v = _to_float_or_none(row[est_j]) if (est_j is not None and est_j < len(row)) else None
            dec = max(
                _count_decimals(_raw_cell(table, r_idx, lo_j)),
                _count_decimals(_raw_cell(table, r_idx, hi_j)),
            )
            rkey, rlbl = _row_key_and_label(r_idx)
            has_p, p_v = _row_p_info(r_idx, col_j=max(lo_j, hi_j))
            records.append(
                CIRecord(
                    table_name=table.name,
                    source_file=table.source_file,
                    row_index=r_idx,
                    row_key=rkey,
                    metric_name=metric_name,
                    estimate=est_v,
                    lo=lo_v,
                    hi=hi_v,
                    decimals=dec,
                    n_sample=_row_n(r_idx),
                    is_unit_bounded=is_unit,
                    sheet_base_name=base_sheet,
                    row_label_raw=rlbl,
                    row_has_numeric_p=has_p,
                    row_p_val=p_v,
                    source_strategy=1,
                    is_percent_scale=is_pct,
                )
            )

    # Strategy 2: Estimate + margin/half-width columns
    pm_cols = [j for j, h in enumerate(headers) if j not in used_cols and _PM_COL_RE.search(h)]
    for pm_j in pm_cols:
        est_j = (
            pm_j - 1
            if pm_j > 0 and (pm_j - 1) not in used_cols and (pm_j - 1) not in key_col_indices
            else None
        )
        if est_j is None:
            continue
        metric_name = headers[est_j]
        is_unit = bool(_UNIT_BOUNDED_METRIC_RE.search(metric_name))
        is_pct = "%" in metric_name
        used_cols.update({est_j, pm_j})
        for r_idx, row in enumerate(table.rows):
            est_v = _to_float_or_none(row[est_j] if est_j < len(row) else None)
            hw_v = _to_float_or_none(row[pm_j] if pm_j < len(row) else None)
            if est_v is None or hw_v is None or hw_v < 0:
                continue
            dec = _count_decimals(_raw_cell(table, r_idx, pm_j))
            rkey, rlbl = _row_key_and_label(r_idx)
            has_p, p_v = _row_p_info(r_idx, col_j=pm_j)
            records.append(
                CIRecord(
                    table_name=table.name,
                    source_file=table.source_file,
                    row_index=r_idx,
                    row_key=rkey,
                    metric_name=metric_name,
                    estimate=est_v,
                    lo=est_v - hw_v,
                    hi=est_v + hw_v,
                    decimals=dec,
                    n_sample=_row_n(r_idx),
                    is_unit_bounded=is_unit,
                    is_pm_format=True,
                    sheet_base_name=base_sheet,
                    row_label_raw=rlbl,
                    row_has_numeric_p=has_p,
                    row_p_val=p_v,
                    source_strategy=2,
                    is_percent_scale=is_pct,
                )
            )

    # Strategy 3: Inline formatted string columns
    is_desc_table = _is_descriptive_non_ci_table(table)
    for j, h in enumerate(headers):
        if j in used_cols or j in key_col_indices or j == n_col_idx:
            continue
        has_explicit_ci_hdr = bool(_CI_STR_COL_RE.search(h))
        if not has_explicit_ci_hdr:
            if _NON_CI_INLINE_COL_RE.search(h) or is_desc_table:
                continue

        is_unit = bool(_UNIT_BOUNDED_METRIC_RE.search(h))
        is_pct = "%" in h
        if len(table.rows) > 200:
            has_cand_str = False
            for r_chk in table.rows[:100]:
                if j < len(r_chk) and isinstance(r_chk[j], str):
                    sc = r_chk[j]
                    if "(" in sc or "[" in sc or "±" in sc or "+-" in sc or "+/-" in sc or (has_explicit_ci_hdr and ("-" in sc or "," in sc)):
                        has_cand_str = True
                        break
            if not has_cand_str:
                continue
        for r_idx, row in enumerate(table.rows):
            if j >= len(row):
                continue
            cell_v = row[j]
            if not isinstance(cell_v, str):
                continue
            s = _clean_ws(cell_v)
            if not s:
                continue
            if not has_explicit_ci_hdr and (_EURO_PCT_COUNT_RE.match(s) or _THOUSANDS_COUNT_PAREN_RE.search(s)):
                continue
            if (
                not has_explicit_ci_hdr
                and j > 0
                and isinstance(row[j - 1], str)
                and _PRISM_DF_ROW_LABEL_RE.search(row[j - 1])
            ):
                continue
            m_ci = _INLINE_CI_RE.match(s)
            if m_ci:
                est_v = float(m_ci.group(1))
                lo_v = float(m_ci.group(2))
                hi_v = float(m_ci.group(3))
                dec = max(_count_decimals(m_ci.group(2)), _count_decimals(m_ci.group(3)))
                rkey, rlbl = _row_key_and_label(r_idx)
                has_p, p_v = _row_p_info(r_idx, col_j=j)
                records.append(
                    CIRecord(
                        table_name=table.name,
                        source_file=table.source_file,
                        row_index=r_idx,
                        row_key=rkey,
                        metric_name=h,
                        estimate=est_v,
                        lo=lo_v,
                        hi=hi_v,
                        decimals=dec,
                        n_sample=_row_n(r_idx),
                        is_unit_bounded=is_unit,
                        sheet_base_name=base_sheet,
                        row_label_raw=rlbl,
                        row_has_numeric_p=has_p,
                        row_p_val=p_v,
                        source_strategy=3,
                        is_percent_scale=is_pct,
                    )
                )
                continue
            m_pm = _INLINE_PM_RE.match(s)
            if m_pm:
                est_v = float(m_pm.group(1))
                hw_v = float(m_pm.group(2))
                dec = _count_decimals(m_pm.group(2))
                rkey, rlbl = _row_key_and_label(r_idx)
                has_p, p_v = _row_p_info(r_idx, col_j=j)
                records.append(
                    CIRecord(
                        table_name=table.name,
                        source_file=table.source_file,
                        row_index=r_idx,
                        row_key=rkey,
                        metric_name=h,
                        estimate=est_v,
                        lo=est_v - hw_v,
                        hi=est_v + hw_v,
                        decimals=dec,
                        n_sample=_row_n(r_idx),
                        is_unit_bounded=is_unit,
                        is_pm_format=True,
                        sheet_base_name=base_sheet,
                        row_label_raw=rlbl,
                        row_has_numeric_p=has_p,
                        row_p_val=p_v,
                        source_strategy=3,
                        is_percent_scale=is_pct,
                    )
                )
                continue
            if has_explicit_ci_hdr:
                m_int = _INTERVAL_ONLY_RE.match(s)
                if m_int:
                    lo_v = float(m_int.group(1))
                    hi_v = float(m_int.group(2))
                    can_bind_left = (
                        j > 0
                        and (j - 1) not in key_col_indices
                        and (j - 1) != n_col_idx
                        and _is_valid_est_header(headers[j - 1])
                    )
                    est_v = _to_float_or_none(row[j - 1]) if can_bind_left else None
                    m_name = headers[j - 1] if est_v is not None else h
                    dec = max(_count_decimals(m_int.group(1)), _count_decimals(m_int.group(2)))
                    rkey, rlbl = _row_key_and_label(r_idx)
                    has_p, p_v = _row_p_info(r_idx)
                    records.append(
                        CIRecord(
                            table_name=table.name,
                            source_file=table.source_file,
                            row_index=r_idx,
                            row_key=rkey,
                            metric_name=m_name,
                            estimate=est_v,
                            lo=lo_v,
                            hi=hi_v,
                            decimals=dec,
                            n_sample=_row_n(r_idx),
                            is_unit_bounded=bool(_UNIT_BOUNDED_METRIC_RE.search(m_name)),
                            sheet_base_name=base_sheet,
                            row_label_raw=rlbl,
                            row_has_numeric_p=has_p,
                            row_p_val=p_v,
                            source_strategy=3,
                            is_percent_scale="%" in m_name,
                        )
                    )

    return records


def _is_legitimate_zero_width(
    rec: CIRecord,
    is_curve_sheet: bool,
    table_has_pval_col: bool,
) -> bool:
    """Return True ONLY for mathematically/conventionally legitimate zero-width CI rows."""
    est = rec.estimate
    if est is not None and (est < rec.lo - 1e-6 or est > rec.hi + 1e-6):
        return False

    if est is not None and abs(est - 1.0) <= 1e-6 and abs(rec.lo - 1.0) <= 1e-6:
        if _REF_ROW_LABEL_RE.search(rec.row_label_raw):
            return True
        if table_has_pval_col and not rec.row_has_numeric_p:
            return True
        if rec.decimals <= 3 and _RATIO_METRIC_RE.search(rec.metric_name):
            if (rec.row_p_val is not None and rec.row_p_val > 0.05) or ("per " in rec.metric_name.lower()):
                return True
        if re.search(r"\b(?:univariate|multivariate|multivariable|adjusted|crude)\b", rec.metric_name, re.I):
            if not rec.row_has_numeric_p or (rec.row_p_val is not None and rec.row_p_val > 0.10):
                return True

    if is_curve_sheet and est is not None and (abs(est) <= 1e-6 or abs(est - 1.0) <= 1e-6):
        return True

    if rec.n_sample is not None and rec.n_sample >= 5000 and rec.decimals <= 2:
        return True

    if (
        rec.n_sample is not None
        and rec.n_sample <= 3
        and est is not None
        and (abs(est) <= 1e-6 or abs(est - 1.0) <= 1e-6 or abs(est - 100.0) <= 1e-6)
    ):
        return True

    # Exact 0.0 [0.0, 0.0] on paired-difference / contrast / delta metrics when two models tie identically
    if est is not None and abs(est) <= 1e-9 and abs(rec.lo) <= 1e-9 and abs(rec.hi) <= 1e-9:
        if _DIFF_OR_SHIFT_NAME_RE.search(rec.metric_name) or re.search(
            r"\b(?:diff|delta|change|gap|contrast|paired|vs|difference)\b",
            f"{rec.table_name} {rec.metric_name} {rec.row_label_raw}",
            re.I,
        ):
            return True

    return False


def _algebraic_p_consistent(
    row: list[Any],
    eff_p: float,
    row_n: float | None,
    se_col: int | None,
    beta_col: int | None,
    ratio_col: int | None,
    z_col: int | None,
    t_col: int | None,
    df_col: int | None,
    chi2_col: int | None,
    corr_col: int | None,
    row_cis: list[CIRecord],
) -> bool:
    """Return True if summary stats in the same row algebraically reproduce the reported P-value."""
    expected_log10_ps: list[float] = []

    if z_col is not None and z_col < len(row):
        zv = _to_float_or_none(row[z_col])
        if zv is not None and abs(zv) >= 4.0:
            _, lp = _normal_two_sided_p_log10(zv)
            expected_log10_ps.append(lp)

    if t_col is not None and t_col < len(row):
        tv = _to_float_or_none(row[t_col])
        if tv is not None and abs(tv) >= 4.0:
            df_v = _to_float_or_none(row[df_col]) if (df_col is not None and df_col < len(row)) else None
            if df_v is None and row_n is not None and row_n > 3:
                df_v = row_n - 2.0
            if df_v is not None and df_v >= 3.0:
                expected_log10_ps.append(_student_t_two_sided_log10_p(tv, df_v))
            elif abs(tv) >= 8.0:
                _, lp = _normal_two_sided_p_log10(tv)
                expected_log10_ps.append(lp)

    if chi2_col is not None and chi2_col < len(row):
        c2 = _to_float_or_none(row[chi2_col])
        if c2 is not None and c2 >= 16.0:
            _, lp = _normal_two_sided_p_log10(math.sqrt(c2))
            expected_log10_ps.append(lp)

    if se_col is not None and se_col < len(row):
        se_v = _to_float_or_none(row[se_col])
        if se_v is not None and se_v > 0.0:
            if beta_col is not None and beta_col < len(row):
                bv = _to_float_or_none(row[beta_col])
                if bv is not None:
                    _, lp = _normal_two_sided_p_log10(abs(bv) / se_v)
                    expected_log10_ps.append(lp)
            if ratio_col is not None and ratio_col < len(row):
                rv = _to_float_or_none(row[ratio_col])
                if rv is not None and rv > 0.0:
                    _, lp = _normal_two_sided_p_log10(abs(math.log(rv)) / se_v)
                    expected_log10_ps.append(lp)

    if corr_col is not None and corr_col < len(row) and row_n is not None and row_n >= 15:
        rv = _to_float_or_none(row[corr_col])
        if rv is not None and 0.0 < abs(rv) < 0.999999:
            df_v = row_n - 2.0
            t_eq = abs(rv) * math.sqrt(df_v / max(1e-12, 1.0 - rv * rv))
            expected_log10_ps.append(_student_t_two_sided_log10_p(t_eq, df_v))

    for rec in row_cis:
        if rec.width <= 1e-9 or rec.estimate is None:
            continue
        if _RATIO_METRIC_RE.search(rec.metric_name) and rec.lo > 0 and rec.hi > rec.lo and rec.estimate > 0:
            se_log = (math.log(rec.hi) - math.log(rec.lo)) / (2.0 * _Z_95)
            if se_log > 1e-12:
                _, lp = _normal_two_sided_p_log10(abs(math.log(rec.estimate)) / se_log)
                expected_log10_ps.append(lp)
        elif _BETA_COL_RE.match(_clean_ws(rec.metric_name)):
            se_est = rec.half_width / _Z_95
            if se_est > 1e-12:
                _, lp = _normal_two_sided_p_log10(abs(rec.estimate) / se_est)
                expected_log10_ps.append(lp)

    if not expected_log10_ps:
        return False

    best_exp = min(expected_log10_ps)
    if eff_p == 0.0:
        return best_exp <= -200.0
    log10_rep = math.log10(eff_p)
    return (abs(log10_rep - best_exp) <= 3.5) or (best_exp <= -10.0 and log10_rep >= best_exp - 4.0)


def _column_is_fixed_decimal_rounded_p(table: TableData, col_idx: int) -> bool:
    """Detect columns where all non-zero P-values are fixed-decimal rounded (<= 5 dec) with rare 0.00000."""
    n_nonzero = 0
    n_zero = 0
    n_short_fixed = 0
    for r_idx, row in enumerate(table.rows[:5000]):
        if col_idx >= len(row):
            continue
        cell_v = row[col_idx]
        if cell_v is None:
            continue
        raw = _raw_cell(table, r_idx, col_idx)
        pv, is_lt = _parse_p_value_cell(cell_v, raw)
        if pv is None or is_lt:
            continue
        if pv == 0.0:
            n_zero += 1
        else:
            n_nonzero += 1
            if "e" not in raw.lower() and pv >= 1e-5 and _count_decimals(raw) <= 5:
                n_short_fixed += 1
    if n_nonzero < 40 or n_zero == 0:
        return False
    return (n_short_fixed / float(n_nonzero) >= 0.90) and (n_zero <= max(3, int(0.02 * n_nonzero)))

