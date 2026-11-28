from __future__ import annotations

import re

from .model import README, Fragment

ATX = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
SETEXT = re.compile(r"^ {0,3}(=+|-+)[ \t]*$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})")
INLINE_CODE = re.compile(r"(`+)(.+?)\1")

def slugify(title: str) -> str:
    slug = re.sub(r"[^\w\- ]", "", title.lower()).strip()
    return re.sub(r"[\s]+", "-", slug) or "section"

def _headings(lines: list[str]) -> list[tuple[int, int, str]]:
    found, fence = [], None
    for i, line in enumerate(lines):
        m = FENCE.match(line)
        if m:
            marker = m.group(1)[0]
            if fence is None:
                fence = marker
            elif fence == marker:
                fence = None
            continue
        if fence is not None:
            continue
        m = ATX.match(line)
        if m:
            found.append((i, len(m.group(1)), (m.group(2) or "").strip()))
            continue

        m = SETEXT.match(line)
        prev = lines[i - 1] if i > 0 else ""
        if m and prev.strip() and not ATX.match(prev) and (not found or found[-1][0] != i - 1):
            if not FENCE.match(prev):
                found.append((i - 1, 1 if m.group(1)[0] == "=" else 2, prev.strip()))
    return found

def code_spans(text: str) -> list[str]:
    spans, fence, block = [], None, []
    for line in text.splitlines():
        m = FENCE.match(line)
        if m:
            marker = m.group(1)[0]
            if fence is None:
                fence, block = marker, []
            elif fence == marker:
                spans.append("\n".join(block))
                fence = None
            continue
        if fence is not None:
            block.append(line)
        else:
            spans.extend(m.group(2).strip() for m in INLINE_CODE.finditer(line))
    return spans

def split_sections(text: str, path: str) -> list[Fragment]:
    lines = text.splitlines()
    heads = _headings(lines)
    starts = [(0, 0, path.rsplit("/", 1)[-1])] if not heads or heads[0][0] > 0 else []
    starts += heads
    fragments, used = [], {}
    for n, (line_no, level, title) in enumerate(starts):

        end = starts[n + 1][0] if n + 1 < len(starts) else len(lines)
        body = "\n".join(lines[line_no:end]).strip()
        if not body:
            continue
        slug = slugify(title)
        used[slug] = used.get(slug, -1) + 1
        if used[slug]:
            slug = f"{slug}-{used[slug]}"
        fragments.append(Fragment(id=f"readme:{path}#{slug}", kind=README, path=path, title=title,
                                  text=body, start_line=line_no + 1, end_line=end, level=level,
                                  code_spans=code_spans(body)))
    return fragments