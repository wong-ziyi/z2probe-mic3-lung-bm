#!/usr/bin/env python3
# Copyright (c) 2026 Okayama University
# SPDX-License-Identifier: MIT
"""Claim lint for Challenge 1.11 submission drafts (SPEC-1.11-RD-08). Standard library only.

    python scripts/claim_lint_1_11.py [--allow-tbd] FILE...   # draft gate: open {{TBD}} slots are counted, not failed
    python scripts/claim_lint_1_11.py --strict FILE...        # release gate: any open slot fails

Input is Markdown or plain text, and optionally JSON summaries. Exit 0: clean. Exit 1: findings. Exit 2: usage error
(missing file, not UTF-8, invalid JSON).

Rules
  fg-dice-headline   rough-brush foreground Dice outside an ablation or caveat context
  disclosure         a 1.11 result without the single-specimen, dev-split and brush-reference disclosures
  unlicensed-model   PFM D0 / PFM_Segmentation claimed as ours, EM-DINO base weights claimed as MIT or bundled,
                     or EM-DINO reported without external-comparator or dual-backbone unverified-weight disclosure
  prompted-method    a brush-seeded detector (or its 0.652 score) without a prompted/seeded disclosure
  private-data       credentials, LAN addresses, private local paths, Drive ids, e-mail addresses, titled names
  placeholder        malformed {{TBD}} slots always; every open slot under --strict
  de-dev             (with --de-dev) internal dev/rule/controller IDs leaked into visible release prose
  thickness-claim    physical thickness claimed without an apparent-width or oblique-section caveat. A sentence may say
                     that the painted strokes approximate the basal lamina. A measured width compared with the strokes
                     still needs the caveat: agreement with a brush never makes it physical thickness

Context is the sentence. A table row also sees its header row and the paragraph above the table; the model, prompted
and Dice rules also see the nearest heading. The lint is a pattern check: a pass means no rule fired, not that the
text is true. It cannot recognise a bare personal name. A person still reads the draft.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

I = re.IGNORECASE


@dataclass(frozen=True)
class Finding:
    path: str
    line: int
    rule: str
    message: str
    excerpt: str


@dataclass(frozen=True)
class Unit:
    """One sentence, table row or JSON leaf with the text that may qualify it."""
    line: int
    text: str
    context: str = ''   # table header and lead-in paragraph
    heading: str = ''


# --- rule vocabulary -------------------------------------------------------------------------------------------------

NEGATION = re.compile(r"\b(?:not|never|no|nor|neither|cannot|without|isn't|don't|rather than|instead of|unlike)\b", I)

FG_DICE = re.compile(r'(?<![A-Za-z])(?:mean_)?fg[_ -]?dice|foreground[- ]dice|\bbrush[- ]dice'
                     r'|(?<![A-Za-z-])dice\b.{0,25}\bbrush\b', I)
FG_DICE_CAVEAT = re.compile(r'\b(?:ablation|diagnostics?|never|not|cannot|caveat|agreement with|misleading|memori[sz]\w*)', I)
FG_DICE_PROMOTED = re.compile(rf'(?:headline|primary|main)\b.{{0,40}}?(?:{FG_DICE.pattern})'
                              rf'|(?:{FG_DICE.pattern}).{{0,40}}?\b(?:headline|(?:primary|main) (?:metric|result|score))', I)

SPECIMEN = re.compile(r'\b(?<!not a )(?<!not )(?<!more than )(?:one|single|1)(?: human)?(?: lung)?[- ]specimen\b', I)
DEV_SPLIT = re.compile(r'\bdev(?:elopment)?[- ](?:only|split|set|cv|frames?|numbers|cross-validation)\b'
                       r'|\bgrouped (?:(?:4|four)-fold )?(?:dev )?(?:cv|cross-validation)\b', I)
BRUSH_REF = re.compile(r'\b(?:rough|raw|sparse|partial|(?:hand-)?painted)[- ](?:(?:hand-)?painted[- ])?brush'
                       r'|\bbrush[- ](?:reference|agreement|annotations?|strokes?)\b|\bagreement with .{0,30}\bbrush', I)
RESULT = re.compile(r'\bOs80_IIb|(?:\bF1\b|F1@\d+|clDice|msDice|\bAUC|\bROC|\bFBR\b|false[- _]bridge|\bASSD\b|\bdice\b)'
                    r'.{0,60}?\d\.\d', I)

MODEL = r'(?:EM-?DINO(?:v?\d)?|omniem|PFM[ _-]?(?:D0|Segmentation))'
PFM_UNLICENSED = re.compile(r'(?<![A-Za-z])PFM[ _-]?(?:D0|Segmentation)', I)
UNLICENSED = re.compile(rf'(?<![A-Za-z]){MODEL}', I)
EXTERNAL = re.compile(r'\b(?:external\w*|comparator|unlicen[sc]ed|unverified|not (?:shipped|used|bundled|loaded)|'
                      r'excluded|skipped\w*)', I)
_OURS = r'(?:primary|main|final|core|bundled|submitted|released|shipped|selected|default)'
MODEL_CLAIM = re.compile(
    rf'{MODEL}\b[^.;:]{{0,40}}?\b(?:is|as|are|becomes|remains|serves as)\b(?: [\w-]+){{0,2}}? {_OURS}\b'
    rf'|\b{_OURS}(?: [\w/-]+){{0,2}} (?:model|backbone|encoder|detector|decoder|weights)(?: is|:| uses| =|) ?(?:the |an? )?'
    rf'\(?{MODEL}'
    rf'|\b(?:we|repo(?:sitory)?|release|kit|submission)\b(?: \w+){{0,2}}? (?:bundles?|ships?|vendors?|redistributes?|'
    rf'includes?|contains?)\b[^.;:]{{0,40}}{MODEL}', I)
BUNDLE_BASE_CLAIM = re.compile(
    r'\b(?:we|repo(?:sitory)?|release|kit|submission|package)\b(?: \w+){{0,3}}? '
    r'(?:bundles?|ships?|vendors?|redistributes?)\b[^.;:]{0,50}(?:EM-?DINO|backbone_emdino)', I)
BASE_WEIGHT_MIT_CLAIM = re.compile(
    r'(?:backbone_emdino_v1\.pt|EM-?DINO(?: base| pretrained)? weights?)\b[^.;:]{0,40}?'
    r'\b(?:is|are|under|licensed(?: under| as)?)\b[^.;:]{0,20}\bMIT\b'
    r'|\bMIT[- ]licensed (?:EM-?DINO(?: base)? weights?|backbone_emdino_v1\.pt)\b', I)
DUAL_BACKBONE_UNVERIFIED = re.compile(r'\bunverified\b[^.\n]{0,80}\bweight|\bweight[^.\n]{0,40}\bunverified\b', I)
DUAL_BACKBONE_ZERO_BYTES = re.compile(r'\b(?:0|zero)\b[^.\n]{0,30}\bbytes?\b|\bnever\b[^.\n]{0,30}\b(?:bundle|redistribut)', I)
DUAL_BACKBONE_PERMISSIVE = re.compile(r'Apache-2\.0[^.\n]{0,40}DINOv2|DINOv2[^.\n]{0,40}Apache-2\.0', I)

SEEDED_NAME = re.compile(r'dual_rail_dp|biophysical_combo|member1_erf_refiner', I)
SEEDED_SCORE = re.compile(r'(?<![\d.])0\.652(?!\d)')
SEEDED_TAG = re.compile(r'(?<![\w-])(?<!not )(?<!never )(?:prompted|(?:brush-|stroke-)?seeded|semi-automatic)|prompted_diagnostics', I)
SEEDED_AS_AUTONOMOUS = re.compile(
    r'(?:dual_rail_dp|biophysical_combo|member1_erf_refiner)\w*\b[^.;:,]{0,30}?\b(?:is|as|are|runs)\b(?: [\w-]+){0,2}? '
    r'(?:autonomous|unprompted|fully automatic)'
    r'|\b(?:autonomous|unprompted|fully automatic)(?: (?!prompted|seeded|brush-seeded|and|from|vs)[\w-]+){0,2} '
    r'(?:dual_rail_dp|biophysical_combo|member1_erf_refiner)', I)

_LAYER = r'(?:basement[- ]membrane|basal[- ]lamina|lamina[- ]densa|membrane|BM|tissue)'
PHYSICAL_THICKNESS = re.compile(r'\b(?:true|physical|actual|real|absolute)\b(?: [\w-]+){0,4}? (?:thickness|width)\b', I)
NUMERIC_THICKNESS = re.compile(
    rf'\b(?:{_LAYER} )?(?:thickness|width)\b[^.;]{{0,40}}?\d+(?:\.\d+)? ?nm\b'
    rf'|\b\d+(?:\.\d+)? ?nm[- ]thick\b[^.;]{{0,30}}{_LAYER}'
    rf'|\b{_LAYER} (?:is|was|are) (?:\w+ )?\d+(?:\.\d+)? ?nm (?:thick|wide)\b', I)
# The annotator describes stroke width as roughly matching the basal lamina. A clause that says so describes the
# labels, not a measurement, and is dropped before the numeric check. A measured width beside it is still checked.
STROKE_APPROXIMATES = re.compile(
    r'\b(?:brush\w*|strokes?|painted|annotator\S*)\b[^.;]{0,60}?\b(?:approximat\w*|roughly (?:match|follow|equal)\w*)\b'
    r'[^.;]{0,60}?\b(?:thickness|width)\b(?:[^.;,]{0,20}?\d+(?:\.\d+)? ?nm\b)?', I)
OTHER_THICKNESS = re.compile(r'\b(?:section|slab|slice|brush|stroke)[- ](?:thickness|width)\b', I)
THICKNESS_CAVEAT = re.compile(r'\b(?:apparent|oblique\w*|grazing|synthetic|phantoms?|diagnostic|literature|uncalibrated|'
                              r'calibration (?:caveat|limit\w*|uncertain\w*|unresolved)|not|never|no|cannot|nor)\b', I)

_OCTET = r'(?:25[0-5]|2[0-4]\d|1?\d?\d)'
_NOT_IN_NUMBER = r'(?<![\d.])'
PRIVATE = (   # (name, pattern, allowed in test fixtures)
    ('LAN address', re.compile(rf'{_NOT_IN_NUMBER}(?:192\.168|172\.(?:1[6-9]|2\d|3[01]))(?:\.(?:{_OCTET}|x)){{2}}(?![\w])'), False),
    ('LAN address', re.compile(rf'{_NOT_IN_NUMBER}10(?:\.(?:{_OCTET}|x)){{3}}(?![\w/])'), True),
    ('private local path', re.compile(r'(?<![\w.])/(?:home|Users)/[a-z][\w.-]*|(?<![\w.])/mnt/[A-Z]\w*', 0), False),
    ('credentials file', re.compile(r'credentials\.env', I), False),
    ('secret key', re.compile(r'\bsk-[A-Za-z0-9_-]{8,}'), False),
    ('access token', re.compile(r'\b(?:gh[opsur]_|github_pat_|hf_|xox[abprs]-|AKIA)[A-Za-z0-9_-]{12,}'), False),
    ('access token', re.compile(r'\bbearer\s+[A-Za-z0-9._~+/-]{16,}', I), False),
    ('credential assignment', re.compile(r'\b\w*(?:API_?KEY|SECRET|TOKEN|PASSWORD)["\']?\s*[:=]\s*["\']?[^\s"\'{}$<]{6,}'), False),
    ('private key', re.compile(r'-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----'), False),
    ('e-mail address', re.compile(r'(?<![\w.+-])[\w.+-]+@(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}\b'), False),
    ('titled personal name', re.compile(r'\b(?:Dr|Prof|Professor|Mr|Mrs|Ms)\b\.? (?:[A-Z]\.? ?)*[A-Z][a-z]+'), False),
    ('Drive folder link', re.compile(r'drive\.google\.com/(?:drive/)?(?:u/\d+/)?(?:folders/|open\?id=)[\w-]+', I), False),
    ('Drive id', re.compile(r'(?<![\w-])1(?=[\w-]*[a-z])(?=[\w-]*[A-Z])[\w-]{32}(?![\w-])'), False),
)

TBD = re.compile(r'\{\{TBD:[A-Za-z][A-Za-z0-9_]*\}\}')
TBD_LIKE = re.compile(r'\{\{\s*TBD\b[^}\n]{0,80}(?:\}\}?)?', I)
TBD_WORD = re.compile(r'\bTBD\b')

DE_DEV = re.compile(
    r'\b(?:DEC|CSP|JAD|SPEC)-\d+[A-Za-z0-9.-]*\b'
    r'|\bRD-M\d+[a-z]?\b'
    r'|\b(?:RT|MF|SF|HB)-\d+[A-Za-z0-9.-]*\b'
    r'|\b(?:B-[1-9]|U-[1-7]|L-[1-5]|S-[1-7]|D-[1-6]|G-[1-5]|W-[1-5]|R-[1-6])\b'
    r'|\b(?:member[12]|workbench|wheel[_ -]?controller)\b'
)
_HTML_COMMENT = re.compile(r'<!--.*?-->', re.S)


# --- text to units ---------------------------------------------------------------------------------------------------

_ASCII = str.maketrans({'‐': '-', '‑': '-', '‒': '-', '−': '-', ' ': ' ', ' ': ' ',
                        ' ': ' ', '’': "'"})
_SENTENCE_END = re.compile(r'(?<!\bvs)(?<!\be\.g)(?<!\bi\.e)(?<!\bFig)(?<!\bcf)[.!?][*_)"\'`]*\s+(?=[^a-z\d\s])')
_HEADING = re.compile(r'\s*#{1,6}\s+(.*)')
_LIST_ITEM = re.compile(r'\s*(?:[-*+]|\d+[.)])\s+')
_FENCE = re.compile(r'\s*(?:```|~~~)')


def _plain(text: str) -> str:
    """Drop Markdown emphasis and code marks (identifiers keep their underscores) and collapse whitespace."""
    return re.sub(r'\s+', ' ', re.sub(r'[*`]|<!--|-->|(?<!\w)_|_(?!\w)', '', text)).strip()


def _sentences(lines: list[tuple[int, str]]) -> list[tuple[int, str]]:
    joined, starts = '', []
    for number, text in lines:
        starts.append((len(joined), number))
        joined += text + '\n'
    out, begin = [], 0
    for end in [m.end() for m in _SENTENCE_END.finditer(joined)] + [len(joined)]:
        text = _plain(joined[begin:end])
        if text:
            first = begin + len(joined[begin:end]) - len(joined[begin:end].lstrip())
            out.append((max(n for offset, n in starts if offset <= first), text))
        begin = end
    return out


def markdown_units(text: str) -> list[Unit]:
    units: list[Unit] = []
    heading = lead = header = ''
    block: list[tuple[int, str]] = []
    in_fence = False

    def flush() -> None:
        nonlocal block, lead
        if block:
            units.extend(Unit(n, s, heading=heading) for n, s in _sentences(block))
            lead = _plain(' '.join(t for _, t in block))
            block = []

    for number, raw in enumerate(text.translate(_ASCII).splitlines(), 1):
        line = re.sub(r'^\s*(?:>\s?)+', '', raw)
        if _FENCE.match(line):
            flush()
            in_fence = not in_fence
        elif in_fence:
            continue   # code is checked for private data and placeholders only
        elif line.strip().startswith('|'):
            flush()
            if not re.fullmatch(r'[\s|:-]+', line):
                row = _plain(line)
                header = header or row
                units.append(Unit(number, row, context=f'{lead} {header}', heading=heading))
        else:
            header = ''
            match = _HEADING.match(line)
            if match:
                flush()
                heading, lead = _plain(match[1]), ''
                units.append(Unit(number, heading))
            elif not line.strip():
                flush()
            else:
                if _LIST_ITEM.match(line):
                    flush()
                block.append((number, line))
    flush()
    return units


def json_units(value: object, path: str = '') -> list[Unit]:
    """Every string sentence, plus ``key path = value`` for other leaves. JSON leaves carry no line number (0)."""
    if isinstance(value, dict):
        return [u for k, v in value.items() for u in json_units(v, f'{path}.{k}' if path else str(k))]
    if isinstance(value, list):
        return [u for v in value for u in json_units(v, path)]
    if isinstance(value, str):
        value = value.translate(_ASCII)
        return [Unit(0, path, context=value)] + [Unit(0, s, heading=path) for _, s in _sentences([(0, value)])]
    return [Unit(0, f'{path} = {value}')]


# --- rules -----------------------------------------------------------------------------------------------------------

def _asserted(pattern: re.Pattern[str], text: str) -> bool:
    """True if ``pattern`` matches somewhere without a negation inside it or earlier in the same clause."""
    for match in pattern.finditer(text):
        clause = max(text.rfind(c, 0, match.start()) for c in ',;:.') + 1
        if not NEGATION.search(text[clause:match.end()]):
            return True
    return False


def claim_findings(units: list[Unit], path: str, is_json: bool = False) -> list[Finding]:
    found: list[Finding] = []
    whole = '\n'.join(u.text for u in units)
    has_dual_backbone_disclosure = bool(
        DUAL_BACKBONE_UNVERIFIED.search(whole)
        and DUAL_BACKBONE_ZERO_BYTES.search(whole)
        and DUAL_BACKBONE_PERMISSIVE.search(whole)
    )

    def add(unit: Unit, rule: str, message: str) -> None:
        found.append(Finding(path, unit.line, rule, message, unit.text[:160]))

    for unit in units:
        text, around = unit.text, f'{unit.text} {unit.context} {unit.heading}'
        if FG_DICE.search(text):
            if _asserted(FG_DICE_PROMOTED, text) or not FG_DICE_CAVEAT.search(around):
                add(unit, 'fg-dice-headline', 'brush foreground Dice needs an ablation or caveat label in the same '
                                              'sentence and is never a headline metric')
        if _asserted(BASE_WEIGHT_MIT_CLAIM, text):
            add(unit, 'unlicensed-model', 'backbone_emdino_v1.pt / EM-DINO base weights carry unverified weight terms; '
                                          'never call the base weight file MIT')
        if UNLICENSED.search(text):
            if _asserted(BUNDLE_BASE_CLAIM, text):
                add(unit, 'unlicensed-model', 'never claim the release bundles or redistributes EM-DINO base weights')
            elif PFM_UNLICENSED.search(text):
                if _asserted(MODEL_CLAIM, text):
                    add(unit, 'unlicensed-model', 'PFM D0 / PFM_Segmentation claimed as our model; repo has no licence')
                elif not EXTERNAL.search(around):
                    add(unit, 'unlicensed-model', 'tag PFM D0 / PFM_Segmentation as an external comparator')
            elif not has_dual_backbone_disclosure:
                if _asserted(MODEL_CLAIM, text):
                    add(unit, 'unlicensed-model', 'EM-DINO / PFM D0 claimed as our model; its weights have no verified licence')
                elif not EXTERNAL.search(around):
                    add(unit, 'unlicensed-model', 'tag EM-DINO / PFM D0 as an external comparator')
        # Large JSON summaries contain unrelated 0.652 values, so there only the method names are checked.
        if SEEDED_NAME.search(text) or (not is_json and SEEDED_SCORE.search(text)):
            if _asserted(SEEDED_AS_AUTONOMOUS, text) or not SEEDED_TAG.search(around):
                add(unit, 'prompted-method', 'this detector is seeded by the painted strokes; say "prompted" or '
                                             '"brush-seeded" and never call it autonomous')
        width_text = OTHER_THICKNESS.sub('', text)
        measured_text = OTHER_THICKNESS.sub('', STROKE_APPROXIMATES.sub('', text))
        if PHYSICAL_THICKNESS.search(width_text) or NUMERIC_THICKNESS.search(measured_text):
            if not THICKNESS_CAVEAT.search(f'{text} {unit.context}'):
                add(unit, 'thickness-claim', 'only apparent 2D width is measured; add the apparent-width or '
                                             'oblique-section caveat')
    return found


def disclosure_findings(units: list[Unit], path: str) -> list[Finding]:
    """Document-level: the first reported result must be covered by all three disclosures somewhere in the file."""
    trigger = next((u for u in units if RESULT.search(u.text)), None)
    if trigger is None:
        return []
    whole = '\n'.join(u.text for u in units)
    return [Finding(path, trigger.line, 'disclosure', f'results are reported but the file never states {what}',
                    trigger.text[:160])
            for pattern, what in ((SPECIMEN, 'that they come from one specimen ("single specimen")'),
                                  (DEV_SPLIT, 'the dev split ("dev only", "grouped CV")'),
                                  (BRUSH_REF, 'that the reference is a rough painted brush'))
            if not pattern.search(whole)]


def _redact(text: str) -> str:
    for _, pattern, _ in PRIVATE:
        text = pattern.sub('[redacted]', text)
    return text


def private_findings(text: str, path: str) -> list[Finding]:
    """Scan raw text, code blocks included. The matched value is never echoed."""
    in_fixture = bool({'tests', 'fixtures'} & set(Path(path).parts))
    return [Finding(path, number, 'private-data', f'{name} must not appear in a submission file', '[redacted]')
            for number, line in enumerate(text.splitlines(), 1)
            for name, pattern, fixture_ok in PRIVATE
            if pattern.search(line) and not (fixture_ok and in_fixture)]


def placeholder_findings(text: str, path: str, strict: bool) -> tuple[list[Finding], list[str]]:
    found, tokens = [], []
    for number, line in enumerate(text.splitlines(), 1):
        good = TBD.findall(line)
        tokens += good
        rest = TBD.sub('', line)
        bad = TBD_LIKE.findall(rest)
        found += [Finding(path, number, 'placeholder', 'malformed slot; write {{TBD:SOME_ID}}', b) for b in bad]
        if strict:
            found += [Finding(path, number, 'placeholder', 'open slot before release', t) for t in good]
            if not bad and TBD_WORD.search(rest):
                found.append(Finding(path, number, 'placeholder', 'bare TBD before release', line.strip()[:160]))
    return found, tokens


def de_dev_findings(text: str, path: str) -> list[Finding]:
    """Check visible release prose (PAPER:BEGIN..PAPER:END if present) for leaked internal IDs or dev jargon."""
    lines = text.splitlines()
    begin = next((i for i, ln in enumerate(lines) if '<!-- PAPER:BEGIN -->' in ln), None)
    end = next((i for i, ln in enumerate(lines) if '<!-- PAPER:END -->' in ln), None)
    if begin is not None and end is not None and begin < end:
        start_line = begin + 2
        scoped = '\n'.join(lines[begin + 1:end])
    else:
        start_line = 1
        scoped = text
    # Strip multi-line HTML comments while preserving newline line numbers, and strip {{TBD:...}} slot identifiers.
    cleaned = _HTML_COMMENT.sub(lambda m: '\n' * m.group(0).count('\n'), scoped)
    found: list[Finding] = []
    for offset, line in enumerate(cleaned.splitlines()):
        visible = TBD.sub('', line)
        for match in DE_DEV.finditer(visible):
            found.append(Finding(
                path, start_line + offset, 'de-dev',
                f'internal dev/rule identifier "{match.group(0)}" must not appear in judge-facing prose',
                visible.strip()[:160],
            ))
    return found


def lint_text(text: str, path: str = '<text>', strict: bool = False, de_dev: bool = False) -> tuple[list[Finding], list[str]]:
    """Return (findings sorted by line, every well-formed {{TBD}} slot in order). Raises ValueError on invalid JSON."""
    is_json = path.lower().endswith('.json')
    units = json_units(json.loads(text)) if is_json else markdown_units(text)
    slots, tokens = placeholder_findings(text, path, strict)
    found = (claim_findings(units, path, is_json) + disclosure_findings(units, path) + private_findings(text, path)
             + slots + (de_dev_findings(text, path) if de_dev and not is_json else []))
    found = [replace(f, excerpt=_redact(f.excerpt)) for f in dict.fromkeys(found)]
    return sorted(found, key=lambda f: (f.line, f.rule)), tokens


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Claim lint for Challenge 1.11 submission drafts (SPEC-1.11-RD-08).')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--allow-tbd', action='store_true', help='count open {{TBD}} slots without failing (default)')
    mode.add_argument('--strict', action='store_true', help='release gate: any open {{TBD}} slot fails')
    parser.add_argument('--de-dev', action='store_true', help='flag internal dev/rule/controller IDs in visible release prose')
    parser.add_argument('--json', action='store_true', help='print a machine-readable report')
    parser.add_argument('files', nargs='+', type=Path)
    args = parser.parse_args(argv)

    reports = []
    for path in args.files:
        try:
            found, tokens = lint_text(path.read_text(encoding='utf-8'), path.as_posix(), args.strict, args.de_dev)
        except (OSError, ValueError) as error:   # ValueError covers invalid UTF-8 and invalid JSON
            print(f'{path}: cannot lint: {error}', file=sys.stderr)
            return 2
        reports.append({'path': path.as_posix(), 'findings': [asdict(f) for f in found],
                        'tbd_count': len(tokens), 'tbd_unique': len(set(tokens))})

    n_findings = sum(len(r['findings']) for r in reports)
    if args.json:
        print(json.dumps({'mode': 'strict' if args.strict else 'allow-tbd', 'files': reports}, indent=2))
    else:
        for report in reports:
            for f in report['findings']:
                print(f"{f['path']}:{f['line']}: [{f['rule']}] {f['message']}\n    {f['excerpt']}")
            print(f"{report['path']}: {len(report['findings'])} findings, {report['tbd_count']} open TBD slots "
                  f"({report['tbd_unique']} unique)")
        print(f"{'FAIL' if n_findings else 'PASS'} ({'strict' if args.strict else 'allow-tbd'})")
    return 1 if n_findings else 0


if __name__ == '__main__':
    sys.exit(main())
