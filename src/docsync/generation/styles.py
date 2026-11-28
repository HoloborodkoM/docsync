from __future__ import annotations

import re
from collections import Counter

from ..parsing import Entity

REST = re.compile(r"^\s*:(param|returns?|raises?|type|rtype)\b", re.M)
GOOGLE = re.compile(r"^\s*(Args|Arguments|Returns|Raises|Yields|Attributes|Example|Examples)\s*:\s*$", re.M)
NUMPY = re.compile(r"^\s*(Parameters|Returns|Raises|Yields|Attributes|Examples)\s*\n\s*-{3,}\s*$", re.M)

STYLES = {"rest": "reST (Sphinx fields such as :param name:)",
          "google": "Google (sections such as Args:, Returns:)",
          "numpy": "NumPy (sections such as Parameters with a dashed underline)",
          "plain": "plain prose"}

def docstring_style(text: str | None) -> str | None:
    if not text:
        return None
    if NUMPY.search(text):
        return "numpy"
    if REST.search(text):
        return "rest"
    if GOOGLE.search(text):
        return "google"
    return None

def project_style(entities: list[Entity]) -> str:
    counts = Counter(s for s in (docstring_style(e.docstring) for e in entities) if s)
    return counts.most_common(1)[0][0] if counts else "plain"

def style_for(text: str | None, project: str) -> str:

    return docstring_style(text) or project