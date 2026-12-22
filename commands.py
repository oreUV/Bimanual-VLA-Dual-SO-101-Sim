"""Small, local instruction grammar for supported simulator tasks."""

import re


def parse(text):
    text = " ".join(re.findall("[a-z]+", text.lower()))
    if text in ("manual", "reset", "stop", "pause", "resume", "repeat", "replay"):
        return text
    if re.search(r"\b(not|never|don|no|without)\b", text):
        raise ValueError("Try: stow mug and leave drawer open")
    if re.fullmatch(
        r"(?:please )?(?:put|place|store|stow|move) (?:the |a )?(?:yellow |orange )?(?:cup|mug)(?: (?:in|into|inside) (?:the )?drawer)?(?: (?:beside|next to) (?:the )?plate)?(?: (?:and |then |and then )?(?:close (?:it|the drawer)|leave (?:it|the drawer|drawer) open))?",
        text,
    ):
        return "open" if text.endswith("open") else "close"
    raise ValueError("Try: put the mug in the drawer and close it")
