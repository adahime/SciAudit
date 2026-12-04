"""Pure-stdlib parser for declarative YAML-subset / JSON domain axiom profiles.

Supports:
  - JSON files (`.json`)
  - YAML-subset files (`.yaml`, `.yml`):
      * nested key: value mappings
      * block sequences (`- item`, including lists of scalars and lists of mappings)
      * inline flow lists (`[a, b, c]`) and inline flow mappings (`{min: 0, max: 1}`)
      * comments (`# ...` outside quotes), quoted strings, booleans, nulls, ints, floats
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..types import ProfileSpec

_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?$")

_PROFILES_DIR = Path(__file__).resolve().parent


def _strip_comment(line: str) -> str:
    """Remove trailing `# ...` comment outside single/double quotes."""
    in_single = False
    in_double = False
    escape = False
    for idx, ch in enumerate(line):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_double:
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or line[idx - 1].isspace():
                return line[:idx]
    return line


def _split_flow_items(inner: str) -> list[str]:
    """Split comma-separated flow collection items respecting quotes and nested brackets."""
    items: list[str] = []
    buf: list[str] = []
    depth_sq = 0
    depth_cu = 0
    in_single = False
    in_double = False
    escape = False
    for ch in inner:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if ch == "\\" and in_double:
            buf.append(ch)
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
            buf.append(ch)
        elif ch == '"' and not in_single:
            in_double = not in_double
            buf.append(ch)
        elif not in_single and not in_double:
            if ch == "[":
                depth_sq += 1
                buf.append(ch)
            elif ch == "]":
                depth_sq -= 1
                buf.append(ch)
            elif ch == "{":
                depth_cu += 1
                buf.append(ch)
            elif ch == "}":
                depth_cu -= 1
                buf.append(ch)
            elif ch == "," and depth_sq == 0 and depth_cu == 0:
                token = "".join(buf).strip()
                if token:
                    items.append(token)
                buf = []
            else:
                buf.append(ch)
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _find_mapping_colon(text: str) -> int:
    """Return index of first unquoted ':' followed by whitespace or end-of-string, else -1."""
    in_single = False
    in_double = False
    depth_sq = 0
    depth_cu = 0
    escape = False
    n = len(text)
    for idx, ch in enumerate(text):
        if escape:
            escape = False
            continue
        if ch == "\\" and in_double:
            escape = True
            continue
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif not in_single and not in_double:
            if ch == "[":
                depth_sq += 1
            elif ch == "]":
                depth_sq -= 1
            elif ch == "{":
                depth_cu += 1
            elif ch == "}":
                depth_cu -= 1
            elif ch == ":" and depth_sq == 0 and depth_cu == 0:
                if idx + 1 == n or text[idx + 1].isspace():
                    return idx
    return -1


def _parse_scalar(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return None
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            return json.loads(s)
        except json.JSONDecodeError:
            return s[1:-1]
    if len(s) >= 2 and s[0] == "'" and s[-1] == "'":
        return s[1:-1].replace("''", "'")

    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar(item) for item in _split_flow_items(inner)]

    if s.startswith("{") and s.endswith("}"):
        inner = s[1:-1].strip()
        if not inner:
            return {}
        out: dict[str, Any] = {}
        for item in _split_flow_items(inner):
            c_idx = _find_mapping_colon(item)
            if c_idx == -1:
                # Fallback for compact `{min:0}` without space after colon
                c_idx = item.find(":")
            if c_idx != -1:
                k = str(_parse_scalar(item[:c_idx]))
                v = _parse_scalar(item[c_idx + 1 :])
                out[k] = v
        return out

    low = s.lower()
    if low in ("null", "~", "none"):
        return None
    if low == "true":
        return True
    if low == "false":
        return False
    if _INT_RE.match(s):
        try:
            return int(s)
        except ValueError:
            pass
    if _FLOAT_RE.match(s):
        try:
            return float(s)
        except ValueError:
            pass
    return s


def parse_yaml_subset(text: str) -> Any:
    """Parse a clean YAML-subset document (or JSON) using pure Python stdlib."""
    stripped_doc = text.lstrip()
    if stripped_doc.startswith("{") or stripped_doc.startswith("["):
        return json.loads(text)

    tokens: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        no_comment = _strip_comment(raw_line).rstrip()
        if not no_comment.strip():
            continue
        if no_comment.strip() in ("---", "..."):
            continue
        indent = len(no_comment) - len(no_comment.lstrip(" "))
        tokens.append((indent, no_comment.lstrip(" ")))

    if not tokens:
        return {}

    def _parse_block(idx: int, min_indent: int) -> tuple[Any, int]:
        if idx >= len(tokens):
            return None, idx
        cur_indent, cur_text = tokens[idx]
        if cur_indent < min_indent:
            return None, idx

        if cur_text == "-" or cur_text.startswith("- "):
            return _parse_list(idx, cur_indent)
        return _parse_dict(idx, cur_indent)

    def _parse_list(idx: int, list_indent: int) -> tuple[list[Any], int]:
        items: list[Any] = []
        n = len(tokens)
        while idx < n:
            indent, text_line = tokens[idx]
            if indent < list_indent:
                break
            if indent > list_indent:
                break
            if not (text_line == "-" or text_line.startswith("- ")):
                break

            rest = text_line[1:].lstrip(" ") if len(text_line) > 1 else ""
            idx += 1

            if not rest:
                if idx < n and tokens[idx][0] > list_indent:
                    val, idx = _parse_block(idx, tokens[idx][0])
                    items.append(val)
                else:
                    items.append(None)
                continue

            # Inline mapping item inside list: `- rule_id: X` followed by indented sibling keys
            colon_idx = _find_mapping_colon(rest)
            if colon_idx != -1 and not (rest.startswith("{") or rest.startswith("[")):
                item_dict: dict[str, Any] = {}
                key = str(_parse_scalar(rest[:colon_idx]))
                val_str = rest[colon_idx + 1 :].strip()
                item_indent = list_indent + 2
                if val_str:
                    item_dict[key] = _parse_scalar(val_str)
                else:
                    if idx < n and tokens[idx][0] > item_indent:
                        item_dict[key], idx = _parse_block(idx, tokens[idx][0])
                    else:
                        item_dict[key] = None
                # Consume additional mapping keys belonging to this list-item dict
                while idx < n and tokens[idx][0] >= item_indent:
                    sub_indent, sub_line = tokens[idx]
                    if sub_indent == list_indent and (sub_line == "-" or sub_line.startswith("- ")):
                        break
                    sub_colon = _find_mapping_colon(sub_line)
                    if sub_colon == -1:
                        break
                    sub_k = str(_parse_scalar(sub_line[:sub_colon]))
                    sub_v_str = sub_line[sub_colon + 1 :].strip()
                    idx += 1
                    if sub_v_str:
                        item_dict[sub_k] = _parse_scalar(sub_v_str)
                    else:
                        if idx < n and tokens[idx][0] > sub_indent:
                            item_dict[sub_k], idx = _parse_block(idx, tokens[idx][0])
                        else:
                            item_dict[sub_k] = None
                items.append(item_dict)
            else:
                items.append(_parse_scalar(rest))
        return items, idx

    def _parse_dict(idx: int, dict_indent: int) -> tuple[dict[str, Any], int]:
        mapping: dict[str, Any] = {}
        n = len(tokens)
        while idx < n:
            indent, text_line = tokens[idx]
            if indent < dict_indent:
                break
            if indent > dict_indent:
                break
            if text_line == "-" or text_line.startswith("- "):
                break
            colon_idx = _find_mapping_colon(text_line)
            if colon_idx == -1:
                raise ValueError(f"Invalid YAML-subset line (expected 'key: value'): {text_line!r}")
            key = str(_parse_scalar(text_line[:colon_idx]))
            val_str = text_line[colon_idx + 1 :].strip()
            idx += 1
            if val_str:
                mapping[key] = _parse_scalar(val_str)
            else:
                if idx < n and tokens[idx][0] > dict_indent:
                    val, idx = _parse_block(idx, tokens[idx][0])
                    mapping[key] = val
                elif idx < n and tokens[idx][0] == dict_indent and (
                    tokens[idx][1] == "-" or tokens[idx][1].startswith("- ")
                ):
                    # Handle YAML style where list dashes align with parent key indent
                    val, idx = _parse_list(idx, dict_indent)
                    mapping[key] = val
                else:
                    mapping[key] = None
        return mapping, idx

    parsed, _ = _parse_block(0, tokens[0][0])
    return parsed


def _as_str_list(val: Any) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val]
    if isinstance(val, (list, tuple)):
        return [str(x) for x in val if x is not None]
    return [str(val)]


def _normalize_physical_bounds(raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for col_name, spec in raw.items():
        if isinstance(spec, dict):
            out[str(col_name)] = dict(spec)
        elif isinstance(spec, (list, tuple)) and len(spec) == 2:
            out[str(col_name)] = {"min": spec[0], "max": spec[1]}
    return out


def profile_from_dict(data: dict[str, Any], source_path: str | None = None) -> ProfileSpec:
    """Validate and build a ProfileSpec from a parsed dictionary."""
    if not isinstance(data, dict):
        raise ValueError(f"Profile document must be a mapping, got {type(data).__name__}")
    name = str(data.get("name", "")).strip()
    if not name:
        raise ValueError("Profile specification missing required 'name' field")
    display_name = str(data.get("display_name") or name).strip()

    known_keys = {
        "name",
        "display_name",
        "detect_imports",
        "detect_extensions",
        "detect_columns",
        "group_keys",
        "ignore_dirs",
        "suppress_rules",
        "physical_bounds",
        "enabled_primitives",
        "domain_plugin",
        "conditional_imports",
        "signed_unbounded_columns",
        "description",
    }

    raw_suppress = data.get("suppress_rules")
    if raw_suppress is None:
        suppress_rules: list[Any] = []
    elif isinstance(raw_suppress, list):
        suppress_rules = list(raw_suppress)
    else:
        suppress_rules = [raw_suppress]

    raw_cond = data.get("conditional_imports")
    cond_imports: dict[str, list[str]] = {}
    if isinstance(raw_cond, dict):
        for pkg, kws in raw_cond.items():
            cond_imports[str(pkg)] = _as_str_list(kws)

    raw_prims = data.get("enabled_primitives")
    enabled_primitives = (
        _as_str_list(raw_prims)
        if raw_prims is not None
        else ["taint_ast", "leakage", "statcheck", "contract"]
    )

    plugin_val = data.get("domain_plugin")
    domain_plugin = str(plugin_val).strip() if plugin_val not in (None, "") else None

    extra = {k: v for k, v in data.items() if k not in known_keys}

    return ProfileSpec(
        name=name,
        display_name=display_name,
        detect_imports=_as_str_list(data.get("detect_imports")),
        detect_extensions=[
            (ext if ext.startswith(".") else f".{ext}").lower()
            for ext in _as_str_list(data.get("detect_extensions"))
        ],
        detect_columns=_as_str_list(data.get("detect_columns")),
        group_keys=_as_str_list(data.get("group_keys")),
        ignore_dirs=_as_str_list(data.get("ignore_dirs")),
        suppress_rules=suppress_rules,
        physical_bounds=_normalize_physical_bounds(data.get("physical_bounds")),
        enabled_primitives=enabled_primitives,
        domain_plugin=domain_plugin,
        conditional_imports=cond_imports,
        signed_unbounded_columns=_as_str_list(data.get("signed_unbounded_columns")),
        description=str(data.get("description") or ""),
        source_path=source_path,
        extra=extra,
    )


def load_profile(path: str | Path) -> ProfileSpec:
    """Load a declarative domain axiom profile from a .yaml, .yml, or .json file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8-sig")
    if p.suffix.lower() == ".json":
        parsed = json.loads(text)
    else:
        parsed = parse_yaml_subset(text)
    return profile_from_dict(parsed, source_path=str(p))


def default_general_ml_profile() -> ProfileSpec:
    """Built-in fallback profile when no specialized domain profile matches."""
    return ProfileSpec(
        name="general_ml",
        display_name="General Scientific ML",
        detect_imports=[],
        detect_extensions=[],
        detect_columns=[],
        group_keys=["group_id", "entity_id", "subject_id", "cluster_id"],
        ignore_dirs=[
            "tests",
            "test",
            "examples",
            "docs",
            "vendor",
            "vendored",
            "third_party",
        ],
        suppress_rules=[],
        physical_bounds={},
        enabled_primitives=["taint_ast", "leakage", "statcheck", "contract"],
        domain_plugin=None,
        description="Universal ML leakage, AST taint, statistical sanity, and Methods Contract checks.",
    )


def default_doc_axioms_profile() -> ProfileSpec:
    """Built-in profile for static PDF / JATS XML / DOCX / HTML manuscript statistical axioms."""
    return ProfileSpec(
        name="doc_axioms",
        display_name="Manuscript & Static Appendix Surface Statistical Axioms",
        detect_imports=[],
        detect_extensions=[],
        detect_columns=[],
        group_keys=[],
        ignore_dirs=["tests", "test", "vendor", "vendored", "third_party"],
        suppress_rules=[],
        physical_bounds={},
        enabled_primitives=["taint_ast", "leakage", "statcheck", "contract"],
        domain_plugin="doc_axioms",
        description="Syntax-locked CI order/containment, bounded [0,1] metrics, log-scale ratio symmetry, and integer proportion arithmetic across PDFs, JATS XMLs, DOCX, and HTML supplements.",
    )


def discover_builtin_profiles(
    extra_dirs: Sequence[Path] | None = None,
) -> dict[str, ProfileSpec]:
    """Discover all declarative profiles in `sciaudit/profiles/` plus any extra directories."""
    dirs: list[Path] = [_PROFILES_DIR]
    if extra_dirs:
        dirs.extend(Path(d) for d in extra_dirs)

    profiles: dict[str, ProfileSpec] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if p.is_file() and p.suffix.lower() in (".yaml", ".yml", ".json"):
                spec = load_profile(p)
                profiles[spec.name] = spec

    if "general_ml" not in profiles:
        profiles["general_ml"] = default_general_ml_profile()
    if "doc_axioms" not in profiles:
        profiles["doc_axioms"] = default_doc_axioms_profile()
    return profiles


def load_profile_by_name(
    name: str,
    extra_dirs: Sequence[Path] | None = None,
) -> ProfileSpec:
    """Resolve a profile by logical name or filesystem path."""
    cand_path = Path(name)
    if cand_path.is_file():
        return load_profile(cand_path)
    available = discover_builtin_profiles(extra_dirs=extra_dirs)
    if name in available:
        return available[name]
    raise ValueError(
        f"Unknown SciAudit profile {name!r}. Available profiles: {sorted(available.keys())}"
    )
