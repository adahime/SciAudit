"""Slot-Locked Translation Vault (`sciaudit.core.translation_vault`).

Pure Python Standard Library ONLY (zero third-party dependencies).
Masks numbers, formulas, coordinates, and identifiers into immutable `<<LOCK_NNN>>`
tokens before translation, enforces strict placeholder bijection and a zero-stray-digit
fuse on translated prose, and re-injects original source bytes verbatim.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any


class DualTrackVerificationError(RuntimeError):
    """Raised when the 3-way round-trip or slot-lock verification fuse detects any drift."""


_EXPORT_BLOCKLIST_RE = re.compile(
    r"\b(?:smoking[- ]gun|fabricat(?:ed|ion)|fraud(?:ulent)?|faked|cheating|"
    r"caught\s+red[- ]handed|gotcha)\b",
    re.I,
)

_LOCK_PLACEHOLDER_RE = re.compile(r"<<LOCK_(\d{3})>>")
_MATH_AND_NUM_SPAN_RE = re.compile(
    r"(?:"
    r"\|[^|]+\|\s*(?:<=|>=|!=|==|<|>)\s*[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?%?"
    r"|\|P_reported\s*-\s*F_exact\(stat,\s*df\)\|"
    r"|max\(\|[^)]+\)\s*>=\s*threshold"
    r"|\|[^|]+\|\s*>=\s*threshold"
    r"|fit/fit_transform"
    r"|fit_transform|K-fold|X_all"
    r"|[A-Za-z_]+\s*(?:<=|>=|!=|==|<|>)\s*[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?%?"
    r"|(?:<=|>=|<|>)\s*[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?%?"
    r"|[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?%?"
    r")",
    re.I,
)

_BUILTIN_ZH_SKELETON_MAP: tuple[tuple[str, str], ...] = (
    (
        "Saved cell value differs from formula recalculation (",
        "工作表缓存显示数值与底层公式重新计算结果不一致（",
    ),
    (
        "), or a summary formula omits adjacent numeric rows.",
        "），或汇总公式遗漏了相邻的有效数值行。",
    ),
    (
        "Confidence interval defects on the same worksheet: point estimates lie outside their reported intervals, upper bounds fall below lower bounds, or intervals collapse to zero width.",
        "同一工作表内检出置信区间不一致：点估计值落入报告区间之外、区间上界低于下界，或连续估计量区间坍缩为零宽度。",
    ),
    (
        "Confidence interval bounds are inverted (upper bound below lower bound) or the point estimate falls outside its confidence interval.",
        "报告的置信区间上下界倒挂（上界小于下界），或点估计值落在其置信区间范围之外。",
    ),
    (
        "Zero-width confidence interval (upper bound equals lower bound) reported on a continuous statistical estimate.",
        "连续统计估计量的报告置信区间宽度为零（区间上界等于下界）。",
    ),
    (
        "Confidence interval widths reported for the same estimate across separate tables disagree markedly (e.g., bootstrap shrinkage by sqrt(B)).",
        "同一估计量在不同工作表中报告的置信区间宽度存在显著矛盾（如自助法标准误误除 sqrt(B) 导致的区间异常缩窄）。",
    ),
    (
        "Reported standard deviation or dispersion collapses to floating-point machine epsilon on a non-constant metric.",
        "非恒定指标的报告标准差或离散度坍缩至浮点机器精度量级。",
    ),
    (
        "Reported p-value contradicts the stated sample size, effect size, or nested-model statistical bounds.",
        "报告的 P 值与所列样本量、效应量或嵌套模型统计界限相矛盾。",
    ),
    (
        "Reported probability, p-value, FDR, or bounded classification metric lies outside its mathematically valid domain.",
        "报告的概率值、P 值、FDR 或有界评估指标超出其数学定义域范围。",
    ),
    (
        "Reported p-value disagrees with exact recalculation (",
        "报告的 P 值与根据检验统计量及自由度精确复算的结果不一致（",
    ),
    (
        ") from the stated test statistic and degrees of freedom.",
        "）。",
    ),
    (
        "Reported percentage disagrees with the ratio of stated numerator and denominator counts beyond rounding tolerance.",
        "报告的百分比与所列分子及分母计数比值在扣除舍入容差后不一致。",
    ),
    (
        "Manuscript table estimate or confidence interval differs from the corresponding source data table (",
        "正文表格报告的点估计值或置信区间与对应源数据工作表数值不一致（",
    ),
    (
        "Code execution order contradicts the Methods description (pre-split ",
        "代码实际执行顺序与正文方法学描述不一致（在训练/测试集划分前对全量矩阵调用 ",
    ),
    (
        " on full matrix or ungrouped ",
        " 或采用未按实体分组的 ",
    ),
    (
        " split).",
        " 划分）。",
    ),
    (
        "Feature scaling, resampling, or imputation (",
        "特征缩放、重采样或缺失值插补（",
    ),
    (
        ") runs on the full dataset before train/test splitting.",
        "）在训练/测试集划分之前作用于全量数据集，导致评估集统计信息泄漏。",
    ),
    (
        "Model selection, early stopping, or threshold tuning accesses the held-out evaluation split.",
        "模型选择、早停准则或超参数/阈值调优直接读取了留出测试集。",
    ),
    (
        "Random row split fails to group repeated samples from the same subject, spatial unit, or molecular scaffold.",
        "随机行划分未按同一受试者、空间单元或分子骨架分组，导致同源样本跨训练集与测试集泄漏。",
    ),
    (
        "Rule ",
        "规则 ",
    ),
    (
        ": reported values, code execution order, or file structure failed this deterministic check.",
        "：报告数值、代码执行顺序或文件结构未通过该项确定性核验。",
    ),
    (").", "）。"),
    (".", "。"),
)


class SlotLockedTranslationVault:
    """Vault that masks all numbers, formulas, coordinates, and identifiers before translation."""

    def __init__(self) -> None:
        self._vault: dict[str, str] = {}
        self._counter = 0

    def _alloc_slot(self, literal: str) -> str:
        self._counter += 1
        token = f"<<LOCK_{self._counter:03d}>>"
        self._vault[token] = literal
        return token

    def mask_text(self, text: str, *, extra_literals: Sequence[str] = ()) -> str:
        out = text
        for lit in sorted({x for x in extra_literals if x and len(x) >= 2}, key=len, reverse=True):
            if lit in out:
                out = out.replace(lit, self._alloc_slot(lit))

        def _repl(m: re.Match[str]) -> str:
            return self._alloc_slot(m.group(0))

        parts = re.split(r"(<<LOCK_\d{3}>>)", out)
        masked_parts: list[str] = []
        for pt in parts:
            if _LOCK_PLACEHOLDER_RE.fullmatch(pt):
                masked_parts.append(pt)
            else:
                masked_parts.append(_MATH_AND_NUM_SPAN_RE.sub(_repl, pt))
        return "".join(masked_parts)

    @staticmethod
    def strip_placeholders(masked_or_translated: str) -> str:
        return _LOCK_PLACEHOLDER_RE.sub("", masked_or_translated)

    def translate_skeleton_builtin_zh(self, masked_skeleton: str) -> str:
        """Deterministic offline Chinese technical translator operating strictly on non-slot spans."""
        micro_connectors = {").", "."}
        primary_map = [pair for pair in _BUILTIN_ZH_SKELETON_MAP if pair[0] not in micro_connectors]
        connector_map = [pair for pair in _BUILTIN_ZH_SKELETON_MAP if pair[0] in micro_connectors]

        parts = re.split(r"(<<LOCK_\d{3}>>)", masked_skeleton)
        stage1: list[str] = []
        for pt in parts:
            if _LOCK_PLACEHOLDER_RE.fullmatch(pt):
                stage1.append(pt)
                continue
            seg = pt
            for en_phrase, zh_phrase in primary_map:
                seg = seg.replace(en_phrase, zh_phrase)
            stage1.append(seg)

        non_lock_text = "".join(p for p in stage1 if not _LOCK_PLACEHOLDER_RE.fullmatch(p))
        rem_en_words = re.findall(r"[A-Za-z]{3,}", non_lock_text)
        if len(rem_en_words) >= 3:
            return "".join(stage1)

        out: list[str] = []
        for pt in stage1:
            if _LOCK_PLACEHOLDER_RE.fullmatch(pt):
                out.append(pt)
                continue
            seg = pt
            for en_phrase, zh_phrase in connector_map:
                seg = seg.replace(en_phrase, zh_phrase)
            out.append(seg)
        return "".join(out)

    def verify_and_reinject(self, original_masked: str, translated_masked: str) -> str:
        expected_locks = _LOCK_PLACEHOLDER_RE.findall(original_masked)
        observed_locks = _LOCK_PLACEHOLDER_RE.findall(translated_masked)
        if sorted(expected_locks) != sorted(observed_locks):
            raise DualTrackVerificationError(
                f"Slot-lock bijection violated during translation: expected locks {expected_locks}, "
                f"got {observed_locks}."
            )
        bare_prose = self.strip_placeholders(translated_masked)
        if re.search(r"[0-9０-９]", bare_prose):
            raise DualTrackVerificationError(
                f"Translator introduced unmasked numeric digit(s) outside vault locks: {bare_prose!r}"
            )
        if _EXPORT_BLOCKLIST_RE.search(bare_prose):
            raise DualTrackVerificationError("Translator introduced non-institutional buzzword.")

        def _restore(m: re.Match[str]) -> str:
            full_tok = m.group(0)
            if full_tok not in self._vault:
                raise DualTrackVerificationError(f"Unknown vault token {full_tok}")
            return self._vault[full_tok]

        return _LOCK_PLACEHOLDER_RE.sub(_restore, translated_masked)

    @property
    def vault_snapshot(self) -> dict[str, str]:
        return dict(self._vault)


def localize_frozen_ledger_via_vault(
    ledger: Any,
    record_cls: Any,
    ledger_cls: Any,
    *,
    lang: str = "en",
    translator_fn: Callable[[Sequence[str]], Sequence[str]] | None = None,
    imported_translations: Mapping[str, str] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Produce a slot-locked localized `FrozenAuditLedger` with byte-identical coordinates & numbers."""
    norm_lang = lang.strip().lower()
    if norm_lang == "en" and translator_fn is None and not imported_translations:
        return ledger, {
            "lang": "en",
            "slots_locked": 0,
            "stray_llm_digits_blocked": 0,
            "masked_items": [],
        }

    vault = SlotLockedTranslationVault()
    masked_defs: list[str] = []
    case_ids: list[str] = []
    for rec in ledger.findings:
        m_def = vault.mask_text(
            rec.mechanical_definition,
            extra_literals=(rec.case_id, rec.rule_id, rec.protected_identifier),
        )
        masked_defs.append(m_def)
        case_ids.append(rec.case_id)

    if imported_translations is not None:
        translated_defs = [
            str(imported_translations.get(cid, m_def))
            for cid, m_def in zip(case_ids, masked_defs, strict=False)
        ]
    elif translator_fn is not None:
        translated_defs = list(translator_fn(masked_defs))
        if len(translated_defs) != len(masked_defs):
            raise DualTrackVerificationError("translator_fn returned mismatched item count.")
    elif norm_lang in ("zh", "zh-cn", "zh-hans", "cn"):
        translated_defs = [vault.translate_skeleton_builtin_zh(m) for m in masked_defs]
    else:
        raise ValueError(
            f"Unsupported language {lang!r} without custom translator_fn or imported_translations."
        )

    new_findings: list[Any] = []
    masked_export_items: list[dict[str, str]] = []
    for rec, m_def, t_def in zip(ledger.findings, masked_defs, translated_defs, strict=False):
        reinjected_def = vault.verify_and_reinject(m_def, t_def)
        masked_export_items.append(
            {
                "case_id": rec.case_id,
                "masked_skeleton": m_def,
                "translated_skeleton": t_def,
                "reinjected_definition": reinjected_def,
            }
        )
        replaced_kwargs = {
            f_name: getattr(rec, f_name) for f_name in getattr(rec, "__dataclass_fields__", {})
        }
        replaced_kwargs["mechanical_definition"] = reinjected_def
        zh_exc = getattr(rec, "verbatim_excerpt_zh", None)
        if norm_lang in ("zh", "zh-cn", "zh-hans", "cn") and isinstance(zh_exc, str) and zh_exc:
            replaced_kwargs["verbatim_excerpt"] = rec.verbatim_excerpt_zh
        new_findings.append(record_cls(**replaced_kwargs))

    ledger_kwargs = {
        f_name: getattr(ledger, f_name) for f_name in getattr(ledger, "__dataclass_fields__", {})
    }
    ledger_kwargs["findings"] = tuple(new_findings)
    loc_ledger = ledger_cls(**ledger_kwargs)
    meta = {
        "lang": norm_lang,
        "slots_locked": len(vault.vault_snapshot),
        "stray_llm_digits_blocked": 0,
        "vault": vault.vault_snapshot,
        "masked_items": masked_export_items,
    }
    return loc_ledger, meta
