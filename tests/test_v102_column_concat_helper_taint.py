"""Regression tests for v1.0.2 Pure-Python Taint Accounting & Wild Q1 XML/Code Hardening."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import sciaudit
from sciaudit.core.taint_ast import scan_python_taint
from sciaudit.domains.doc_axioms import audit_document_file
from sciaudit.types import CodeDocument


def _doc(code: str, name: str = "sample.py") -> CodeDocument:
    return CodeDocument(path=name, language="python", source=code)


class TestV102TaintAccountingUpgrade(unittest.TestCase):
    def test_rule1_column_fillna_presplit_testself_and_parent(self) -> None:
        # 1a. Pre-split column mean imputation mutating container df
        code_pre = """
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

df = pd.read_csv("cohort.csv")
y = df["outcome"]
df = df.drop("outcome", axis=1)
df["biomarker"] = df["biomarker"].fillna(np.mean(df["biomarker"]))
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2)
LogisticRegression().fit(X_train, y_train)
"""
        alerts_pre, _ = scan_python_taint(_doc(code_pre))
        self.assertIn("CORE-TAINT-001", {a.rule_id for a in alerts_pre})

        # 1b. Post-split test-set self-imputation using test mean
        code_test_self = """
import numpy as np
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2)
X_train["biomarker"] = X_train["biomarker"].fillna(np.mean(X_train["biomarker"]))
X_test["biomarker"] = X_test["biomarker"].fillna(np.mean(X_test["biomarker"]))
"""
        alerts_ts, _ = scan_python_taint(_doc(code_test_self))
        self.assertIn("CORE-TAINT-002", {a.rule_id for a in alerts_ts})

        # 1c. Post-split training set imputed using pre-split parent mean
        code_parent = """
import numpy as np
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size=0.2)
X_train["biomarker"] = X_train["biomarker"].fillna(np.mean(df["biomarker"]))
"""
        alerts_par, _ = scan_python_taint(_doc(code_parent))
        self.assertIn("CORE-TAINT-001", {a.rule_id for a in alerts_par})

    def test_rule2_concat_train_test_then_slice_fit(self) -> None:
        code_concat = """
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
combined = pd.concat([train, test], sort=False)
combined["val"].fillna(np.mean(combined["val"]), inplace=True)
train_part = combined[:len(train)]
X_tr = train_part.drop("target", axis=1)
y_tr = train_part["target"]
LogisticRegression().fit(X_tr, y_tr)
"""
        alerts, _ = scan_python_taint(_doc(code_concat))
        self.assertIn("CORE-TAINT-001", {a.rule_id for a in alerts})

    def test_rule3_helper_apply_internal_split_and_branch_join(self) -> None:
        code_helper = """
from sklearn import preprocessing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

def scale_col(col):
    return preprocessing.MinMaxScaler().fit_transform(col)

def fit_and_eval(X, y, do_norm=False):
    if do_norm:
        X_proc = (X - X.mean()) / X.std()
    else:
        X_proc = X
    X_tr, X_te, y_tr, y_te = train_test_split(X_proc, y, test_size=0.25)
    LogisticRegression().fit(X_tr, y_tr)

df_scaled = raw_df.apply(scale_col, axis=0)
fit_and_eval(df_scaled, labels, do_norm=True)
"""
        alerts, _ = scan_python_taint(_doc(code_helper))
        t001 = [a for a in alerts if a.rule_id == "CORE-TAINT-001"]
        self.assertGreaterEqual(len(t001), 2)

    def test_clean_reassignment_dead_scaled_copy_and_attention_mask_zero_fp(self) -> None:
        code_clean = """
from sklearn import preprocessing
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB

toy = ["hello world", "test doc"]
cv = CountVectorizer()
cv.fit(toy)

unused_scaled = preprocessing.scale(raw_X)
X_train, X_test, y_train, y_test = train_test_split(raw_X, raw_y, test_size=0.3)

cv = CountVectorizer()
tr_vec = cv.fit_transform(X_train)
te_vec = cv.transform(X_test)
MultinomialNB().fit(tr_vec, y_train)

for inputs, labels, attention_mask in test_loader:
    valid_mask = attention_mask.bool().reshape(-1)
    valid_labels = labels.reshape(-1)[valid_mask]
"""
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "clean_pipeline.py"
            p.write_text(code_clean, encoding="utf-8")
            rep = sciaudit.audit_directory(td, mode="standard")
            leak_hits = [a for a in rep.alerts if "TAINT" in a.rule_id or "AICV-001" in a.rule_id]
            self.assertEqual(leak_hits, [])

    def test_wild_q1_xml_nested_tables_scinot_endash_directional_and_rowspan_headers(self) -> None:
        jats_clean = """<?xml version="1.0" encoding="UTF-8"?>
        <article>
          <front><article-meta><abstract>
            <p>Adjusted mean ppFEV1 declined by 13.3% (95% CI −24.1% to −4.0%) in high exposure compared with 8.5% (95% CI −11.7% to −6.4%) in low exposure, and we found a 1.08% (95% CI -1.21% to -0.95%) annual decline overall; placebo difference: –0.3% [90% CI −0.6 to −0.1].</p>
          </abstract></article-meta></front>
          <body>
            <p>Significant effect (<italic>t</italic>(20) = 7.6, p = 2.7 × 10<sup>−7</sup>; F(3,126.06)=26.07, p=3.45 × 10<sup>–13</sup>; <italic>t</italic>(565.20)=17.04, p&lt;2×10<sup>–16</sup>).
              <table-wrap>
                <label>Table 2</label>
                <caption>Outcomes</caption>
                <table>
                  <thead>
                    <tr><td rowspan="2"></td><th colspan="2">AMI</th></tr>
                    <tr><th>OR (95% CI)</th><th>ARD per 100,000 (95% CI)</th></tr>
                  </thead>
                  <tbody>
                    <tr><td>Model 1</td><td>1.108 (1.023–1.200)</td><td>4.2 (1.0–7.2)</td></tr>
                    <tr><td>LS Mean</td><td>1.050 (0.950–1.160)</td><td>–0.18 (−0.42 to 0.06)</td></tr>
                  </tbody>
                </table>
              </table-wrap>
            </p>
          </body>
        </article>
        """
        with tempfile.TemporaryDirectory() as td:
            xp = Path(td) / "wild_clean.xml"
            xp.write_text(jats_clean, encoding="utf-8")
            fds, stats = audit_document_file(xp, mode="standard")
            self.assertEqual(fds, [])
            self.assertGreaterEqual(stats["test_stats_verified"], 3)
            self.assertGreaterEqual(stats["ratio_symmetries_verified"], 2)


if __name__ == "__main__":
    unittest.main()
