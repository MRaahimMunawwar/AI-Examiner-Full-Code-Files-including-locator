# Qwen3-VL locator layer (cloud side)

Turns one exam page image into the `boxes.json` that the C++ engine in this repo already crops with.
Nothing here writes to the dataset; it writes only into the `-o` directory you name.

```
page image ──Qwen3-VL──▶ bbox_2d (relative 0..1000) ──▶ pixel boxes ──snap──▶ boxes.json ──▶ imgproc --crop-boxes
   cloud                     cloud                       cloud          rules      cloud           laptop, no GPU
```

## Why this half lives in the cloud

Qwen3-VL-8B in bf16 needs about 18 GB of GPU memory. The working laptop has Intel UHD graphics,
a 2-core i3-1115G4 and 8 GB RAM, so it cannot serve the model. It runs here once per **blank form**,
and its output is a template you approve. Per-student work (warp, crop) stays on the laptop.

## Layout

| file | role |
|---|---|
| `qwen_locator/boxes.py` | 0-1000 → pixel conversion, id sanitising, the C++ JSON schema, schema checker |
| `qwen_locator/prompt.py` | the grounding prompt |
| `qwen_locator/backends.py` | `hf` (local weights), `api` (OpenAI-compatible), `dryrun` (no model) |
| `qwen_locator/rules.py` | printed-rule detection, edge snapping, multi-pass voting |
| `qwen_locator/render.py` | 1:1 overlay + text report |
| `qwen_locator/cli.py` | `propose` / `snap` / `validate` / `render` / `package` |
| `qwen_locator_colab.ipynb` | the Colab runbook, one cell per step |
| `selftest.py` | ~50 assertions over the whole loop with `dryrun` - coords, parsing, rules, snapping, voting, the C++ schema |

## Quick start

```bash
pip install -r requirements-cloud.txt

# no GPU, no key - proves the plumbing on any machine.
# Draws a synthetic ruled form, then, if a page is given, repeats every check on it.
# When it can find imgproc (IMGPROC=/path/to/imgproc.exe or ../build-msvc/imgproc.exe)
# it also runs the real crop and compares the crops against the boxes.
python selftest.py                      # exits 0 when every check passes
python selftest.py /path/to/page.jpg

# on a GPU notebook
python -m qwen_locator propose page.jpg -o out --backend hf --model Qwen/Qwen3-VL-8B-Instruct \
    --passes 2 --vote --kinds question,answer

# hosted Qwen instead of local weights
export DASHSCOPE_API_KEY=...
python -m qwen_locator propose page.jpg -o out --backend api --model qwen3-vl-plus

# snap onto the printed rules the C++ engine extracted
imgproc --ops gray,morph_h:len=201 page.jpg rules_h.png
imgproc --ops gray,morph_v:len=121 page.jpg rules_v.png
python -m qwen_locator snap out/page/boxes.json --hlines rules_h.png --vlines rules_v.png \
    --page page.jpg -o out/page/boxes_snapped.json --overlay out/page/overlay_snapped.png

# crop, on the laptop
imgproc.exe --crop-boxes out/page/boxes_snapped.json --crop-out crops \
    --crop-vert-frac 0.5 --crop-vert-cap 80 --crop-horiz-pad 50 page.jpg
```

## Output of `propose`

One directory per page:

| file | what it is |
|---|---|
| `boxes.json` | the template. `imgproc --crop-boxes` reads it directly |
| `raw_passN.txt` | the model's verbatim reply - the only way to audit a wrong box |
| `overlay.png` | every box drawn on the page at 1:1 |
| `report.txt` | per-box width, height and flags (`tiny`, `touches-top`, `snapped:right`, `votes=2`) |

`boxes.json` carries `kind`, `q`, `label` and `question` alongside the coordinates. The C++ parser
(`src/crop.cpp:174`) only looks up `id`, `x1`, `y1`, `x2`, `y2`, `gap` and ignores the rest, so one file
serves both the crop engine and the marking layer.

## Backends

| `--backend` | needs | notes |
|---|---|---|
| `hf` | CUDA GPU, `transformers>=4.57` | `Qwen3-VL-4B-Instruct` fits a 16 GB T4, `8B` wants ~18 GB, `32B` a 48 GB card |
| `api` | an OpenAI-compatible endpoint + key | DashScope (`qwen3-vl-plus`), a self-hosted `vllm serve Qwen/Qwen3-VL-8B-Instruct`, or anything else with `/v1/chat/completions` |
| `dryrun` | nothing | emits a synthetic table grid, or replays saved replies via `--replay` |

Keys are read from the environment only - `DASHSCOPE_API_KEY`, `QWEN_API_KEY`, `OPENAI_API_KEY`,
or `--api-key-env NAME`. Never paste a key into a notebook that gets shared.

## Coordinates

Qwen3-VL answers with **relative** coordinates in 0..1000, not pixels (Qwen2.5-VL used absolute pixels;
see `cookbooks/2d_grounding.ipynb` in QwenLM/Qwen3-VL). `boxes.rel_to_px` scales by the page size and
still recognises 0..1 and raw-pixel replies, so an older model or a gateway that rescales does not
silently produce a page-sized box.

## Options that actually matter

| flag | default | why |
|---|---|---|
| `--passes` + `--vote` | 1 | two independent proposals and a consensus merge catches a pass where the model skipped an item. At `--vote-keep 0.5` a box must appear in **both** passes, so an item only one pass saw is dropped (see it in `report.txt`) |
| `--kinds` | all | `answer` alone when you only want writing cells; keep `header` out of the crop set |
| `--snap-tol` | 26 px | how far an edge may travel to reach a rule. Larger values snap onto the wrong row |
| `--rule-span` | 0.35 | min fraction of page **width** a horizontal rule must cover |
| `--col-span` | 0.06 | min fraction of page **height** a vertical divider must cover - a divider only spans one row |
| `--max-side` | 1568 | longest image side sent to the model. 0 sends native resolution; grounding gets worse above ~2000 |
| `--drop-contained` | 0.85 | a box 85% inside a bigger one is a double detection, not a real item |

## Limits

- The VLM proposes; a human approves. Nothing here marks or grades.
- Rule snapping needs the printed table rules to survive `morph_h`/`morph_v`, and the kernel has to be
  sized to the page: `len` around 6% of the axis the line runs along (201 px on a 3112 px wide page,
  121 px on a 4152 px tall one). `len` must be a positive odd number.
- A page photographed at an angle must be warped first (`--warp H.txt`) or deskewed, because a 1 degree
  skew drags a 3000 px rule across ~50 scan lines and the morph output smears it. Measured on the Mid-2
  scans: the straight page `c01_p001` gives 15 horizontal rules at any kernel length, while `c01_p005`
  and `c01_p009` give 2-3 until rotated back by roughly +0.5 to +2 degrees. `selftest.py <page>` prints a
  rotation sweep whenever it finds fewer than 6 rules.
- `--backend hf` loads the model per process. For a folder of pages, one process over all of them beats
  one process per page.
- Handwriting that overflows the printed cell is included by the prompt but is only as good as the model's
  grounding on that page. Check the overlay at 1:1.
