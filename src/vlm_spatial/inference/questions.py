"""Binary answer protocol and label-preserving prompt transforms."""

import re

SYSTEM = (
    "You answer visual multiple-choice questions. Follow the question's answer format. "
    "Your final answer must contain exactly one capital letter, A or B, "
    "with no explanation or punctuation."
)
PREFIX = (
    "Image 1 is the original image. Image 2 is a crop from the same image. "
    "Use both images to answer the question. The crop has not been rotated or flipped.\n"
)
SUFFIX = "Only answer with a single capital letter from (A, B)."
LOCATE = """Locate two objects in this image.
Target object: {target}
Reference object: {reference}
Return only a JSON object with keys "target" and "reference".
Each value must be [x_min, y_min, x_max, y_max], using coordinates from 0 to 1000.
The top-left image corner is [0, 0] and the bottom-right corner is [1000, 1000].
Draw a tight bounding box around the visible extent of each named object.
Use null if a named object is not visible. Do not describe left/right relations.
Example format: {{"target": [100, 200, 300, 500], "reference": [500, 100, 800, 400]}}"""
OPTIONS = re.compile(r"(?m)^([ ]*A\. )(.+?)(, B\. |\nB\. )(.+)$")


def relation_question(target: str, reference: str) -> str:
    return (
        f"From the viewer's perspective, is {target} on the left or right of "
        f"{reference} in the image?\n A. left, B. right\n{SUFFIX}"
    )


def names(question: str) -> tuple[str, str]:
    m = re.search(r"is (.+) on the left or right of (.+) in the image\?", question)
    if m:
        return m[1], m[2]
    m = OPTIONS.search(question)
    if m and "which object is on the" in question:
        return m[2], m[4]
    raise ValueError("Cannot extract object names from this question")


def swap_options(question: str) -> str:
    swapped, n = OPTIONS.subn(r"\g<1>\g<4>\g<3>\g<2>", question)
    if n != 1:
        raise ValueError("Expected one pair of A/B options")
    return swapped


def flip(letter: str) -> str:
    return {"A": "B", "B": "A"}[letter]


def messages(question: str, with_crop: bool) -> list[dict[str, str]]:
    content = (PREFIX if with_crop else "") + question.replace("<image>", "").strip()
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]


def parse_answer(raw: str, thinking: bool = False) -> str | None:
    if thinking or "<think>" in raw:
        _, closed, raw = raw.rpartition("</think>")
        if not closed:
            return None
    clean = raw.replace("<|im_end|>", "").replace("<|endoftext|>", "")
    m = re.fullmatch(r"\s*([AB])\s*\.?\s*", clean)
    return m[1] if m else None
