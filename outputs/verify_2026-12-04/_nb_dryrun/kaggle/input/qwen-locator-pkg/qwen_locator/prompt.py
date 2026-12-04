"""The grounding prompt sent to Qwen3-VL.

Qwen3-VL answers spatial queries with relative coordinates in 0..1000 (see
cookbooks/2d_grounding.ipynb in QwenLM/Qwen3-VL), so the prompt asks for that key
name and leaves the scale alone rather than asking for pixels.
"""

SYSTEM = (
    "You are a document-layout annotator for handwritten exam papers. You answer with "
    "JSON only - no prose, no code fences, no commentary."
)

# {extra} lets a caller append per-paper-type notes without rewriting the whole prompt.
GROUND_PROMPT = """Look at this single exam page. It is an Islamic Studies paper written in
Arabic/Urdu (right-to-left) with printed questions and ruled answer cells, plus student handwriting.

Find every ITEM boundary on the page. An item is one printed question line and its answer cell.

Return a JSON array. Each element must be exactly:
{{"bbox_2d": [x1, y1, x2, y2], "kind": "question" | "answer" | "header", "q": <item number or null>, "label": "<short id>", "text": "<printed prompt word verbatim, else empty>"}}

Rules:
- bbox_2d uses RELATIVE coordinates from 0 to 1000, measured on this image: x from the left edge, y from the top edge. Never output pixels.
- x1 < x2 and y1 < y2. The box must be the tightest rectangle that covers the region's printed ink.
- "question" = the printed prompt (the printed Arabic/Urdu word, number, or instruction). Do NOT include the student's handwriting in a question box.
- "answer" = the ruled cell or blank space the student writes the answer in, bounded by the printed rules. Include writing that overflows slightly outside the rules.
- "header" = the student name / roll number / date / marks strip at the top of the page. Include it once; it is never graded as an answer.
- "text" = transcribe only PRINTED characters verbatim in their original script. Never translate, never add English glosses in parentheses, leave "" if nothing is printed.
- One question box and one answer box per item, ordered top to bottom as they appear on the page.
- Ignore anything that is not printed page furniture or a printed question: ignore stamps, folds, and stray marks.
- If the page has a two-column table, emit boxes for both columns.

Output the JSON array now and nothing else.{extra}"""


def build_prompt(extra=""):
    tail = ("\n\nAdditional notes for this paper:\n" + extra.strip()) if extra else ""
    return GROUND_PROMPT.format(extra=tail)


# Used by `refine`: re-ask for one region at a time when a box is contested.
FOCUS_PROMPT = """This is a crop of one row from an exam page, widened to show its neighbours.

Report the tightest box that covers ONLY the student's answer area in this row (printed rules and the
neighbouring rows may be visible - exclude them). Same format as before:
{{"bbox_2d": [x1, y1, x2, y2], "kind": "answer", "label": "{label}"}}
Relative coordinates 0..1000 measured on THIS image. JSON only."""
