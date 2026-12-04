"""Three interchangeable Qwen3-VL backends behind one call signature.

  hf     - transformers + Qwen3-VL weights on a CUDA/ROCm/XPU device (Colab, Kaggle, lab GPU)
  api    - any OpenAI-compatible /chat/completions endpoint (DashScope, vLLM, OpenRouter,
           Cloudflare Workers AI) using only urllib, so no SDK is required in the notebook
  dryrun - replays a saved model reply, or emits a synthetic grid, so the plumbing can be
           tested on a machine with no GPU and no key

Each backend returns the raw text of the model reply; parsing lives in boxes.py.
"""
import base64
import io
import json
import os
import random
import time
import urllib.error
import urllib.request

from .prompt import SYSTEM

DEFAULT_MODELS = {
    "hf": "Qwen/Qwen3-VL-8B-Instruct",
    "api": "qwen3-vl-plus",
}

# DashScope's international region. China-region callers override with --base-url.
DASHSCOPE_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"


class BackendError(RuntimeError):
    pass


def _encode(image_path, max_side, quality=90):
    """Return (jpeg_bytes, b64, W, H). W/H are the ORIGINAL pixel size, not the resized one."""
    from PIL import Image
    with Image.open(image_path) as im:
        W, H = im.size
        im = im.convert("RGB")
        if max_side and max(W, H) > max_side:
            s = max_side / float(max(W, H))
            im = im.resize((max(1, int(round(W * s))), max(1, int(round(H * s)))),
                           Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=quality)
    raw = buf.getvalue()
    return raw, base64.b64encode(raw).decode(), W, H


class BaseBackend:
    name = "base"

    def __init__(self, max_side=1568, quality=90):
        self.max_side = max_side
        self.quality = quality

    def size(self, image_path):
        from PIL import Image
        with Image.open(image_path) as im:
            return im.size

    def ask(self, image_path, prompt):
        raise NotImplementedError


class HfBackend(BaseBackend):
    name = "hf"

    def __init__(self, model=None, max_side=1568, quality=90, dtype="auto",
                 device=None, max_new_tokens=4096, gradient_checkpointing=False):
        super().__init__(max_side, quality)
        self.model_id = model or DEFAULT_MODELS["hf"]
        self.max_new_tokens = max_new_tokens
        self.dtype = dtype
        self.device = device
        self._ckpt = gradient_checkpointing
        self._loaded = False

    def load(self):
        if self._loaded:
            return self._model, self._processor
        import torch
        try:
            from transformers import Qwen3VLForConditionalGeneration as ModelCls
        except ImportError:
            from transformers import AutoModelForCausalLM as ModelCls
        from transformers import AutoProcessor
        print("[hf] loading %s (transformers >= 4.57 required)" % self.model_id, flush=True)
        t0 = time.time()
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = ModelCls.from_pretrained(
            self.model_id, dtype=self.dtype, device_map="auto" if not self.device else self.device,
            attn_implementation="sdpa")
        self._model.eval()
        if self._ckpt:
            self._model.gradient_checkpointing_enable()
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            print("[hf] loaded in %.0fs, GPU free %.1f/%.1f GB"
                  % (time.time() - t0, free / 1e9, total / 1e9), flush=True)
        else:
            print("[hf] loaded in %.0fs, no CUDA device visible" % (time.time() - t0), flush=True)
        self._loaded = True
        return self._model, self._processor

    def ask(self, image_path, prompt):
        import torch
        from PIL import Image
        model, processor = self.load()
        raw, _, _, _ = _encode(image_path, self.max_side, self.quality)
        with Image.open(io.BytesIO(raw)) as im:
            im = im.convert("RGB")
        messages = [{"role": "user", "content": [
            {"type": "image", "image": im},
            {"type": "text", "text": prompt},
        ]}]
        if processor.__class__.__name__.lower().startswith("qwen3"):
            # generate() wants the tensors as top-level kwargs; wrapping them under
            # inputs= hands generate a BatchFeature whose .shape raises a bare AttributeError.
            kw = processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                return_dict=True, return_tensors="pt")
        else:
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            kw = processor(images=[im], text=[text], return_tensors="pt", padding=True)
            kw["prompt"] = kw["input_ids"]
        # apply_chat_template(return_dict=True) yields a plain dict, which has no .to();
        # the processor(...) path yields a BatchEncoding, which does.
        if hasattr(kw, "to"):
            kw = kw.to(model.device)
        else:
            kw = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in kw.items()}
        with torch.inference_mode():
            out = model.generate(**kw, max_new_tokens=self.max_new_tokens, do_sample=False)
        gen = out[0][kw["input_ids"].shape[-1]:]
        return processor.decode(gen, skip_special_tokens=True)


class ApiBackend(BaseBackend):
    name = "api"

    def __init__(self, model=None, base_url=None, api_key=None, api_key_env=None,
                 max_side=1568, quality=88, timeout=180, retries=4, temperature=0.0,
                 max_tokens=4096):
        super().__init__(max_side, quality)
        self.model_id = model or DEFAULT_MODELS["api"]
        env_base = os.environ.get("QWEN_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
        self.base_url = (base_url or env_base or os.environ.get("DASHSCOPE_BASE_URL")
                         or DASHSCOPE_BASE_URL).rstrip("/")
        if api_key_env:
            api_key = os.environ.get(api_key_env)
            if not api_key:
                raise BackendError("environment variable %s is not set" % api_key_env)
        key = api_key or os.environ.get("QWEN_API_KEY") or os.environ.get("OPENAI_API_KEY") \
            or os.environ.get("DASHSCOPE_API_KEY")
        if not key and "CF_ACCOUNT_ID" in os.environ:
            acct = os.environ["CF_ACCOUNT_ID"]
            self.base_url = "https://api.cloudflare.com/client/v4/accounts/%s/ai/v1" % acct
            key = os.environ.get("CF_API_TOKEN")
        if not key:
            raise BackendError(
                "no API key: set DASHSCOPE_API_KEY / QWEN_API_KEY / OPENAI_API_KEY "
                "(or CF_ACCOUNT_ID + CF_API_TOKEN), or pass --api-key-env NAME")
        self.api_key = key
        self.timeout = timeout
        self.retries = retries
        self.temperature = temperature
        self.max_tokens = max_tokens

    def ask(self, image_path, prompt):
        _, b64, _, _ = _encode(image_path, self.max_side, self.quality)
        url = self.base_url + "/chat/completions"
        body = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + b64}},
                ]},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json",
                     "Authorization": "Bearer " + self.api_key})
        last = None
        for attempt in range(self.retries):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    doc = json.loads(r.read())
            except urllib.error.HTTPError as e:
                last = "HTTP %d: %s" % (e.code, e.read()[:300].decode("utf-8", "replace"))
                if e.code in (408, 409, 429, 500, 502, 503, 504):
                    time.sleep(min(60, 3 * 2 ** attempt))
                    continue
                raise BackendError(last)
            except Exception as e:
                last = "%s: %s" % (type(e).__name__, e)
                time.sleep(min(60, 3 * 2 ** attempt))
                continue
            try:
                choice = doc["choices"][0]
                content = choice["message"]["content"]
            except Exception:
                raise BackendError("unexpected reply shape: %s" % json.dumps(doc)[:400])
            if isinstance(content, list):  # some gateways return content parts
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            return content
        raise BackendError("retries exhausted, last error: %s" % last)


class DryRunBackend(BaseBackend):
    """No model. --replay FILE feeds a stored reply; otherwise a synthetic table grid is emitted."""

    name = "dryrun"

    def __init__(self, replay=None, rows=6, margin=0.06, seed=7, max_side=0, **kw):
        super().__init__(max_side or 0, kw.get("quality", 90))
        self.replay = replay
        self.rows = rows
        self.margin = margin
        self.seed = seed

    def ask(self, image_path, prompt):
        if self.replay:
            path = self.replay
            if os.path.isdir(path):
                files = sorted(os.path.join(path, f) for f in os.listdir(path)
                               if f.endswith((".json", ".txt")))
                if not files:
                    raise BackendError("--replay dir %s has no .json/.txt files" % path)
                stable = sum(os.path.basename(image_path).encode("utf-8"))
                path = files[random.Random(self.seed + stable).randrange(len(files))]
            with open(path, encoding="utf-8") as fh:
                return fh.read()
        W, H = self.size(image_path)
        m = int(self.margin * W)
        top, bottom = int(0.11 * H), int(0.95 * H)
        step = (bottom - top) / self.rows
        out = [{"bbox_2d": [int(m / W * 1000), int(top / H * 1000),
                            int((W - m) / W * 1000), int((top + 0.45 * step) / H * 1000)],
                "kind": "header", "q": None, "label": "header", "text": "name roll date"}]
        for i in range(self.rows):
            y0 = top + i * step
            out.append({"bbox_2d": [int((W - m - 420) / W * 1000), int((y0 + 0.10 * step) / H * 1000),
                                    int((W - m) / W * 1000), int((y0 + 0.55 * step) / H * 1000)],
                        "kind": "question", "q": i + 1, "label": "q%02d" % (i + 1), "text": ""})
            out.append({"bbox_2d": [int(m / W * 1000), int((y0 + 0.05 * step) / H * 1000),
                                    int((W - m - 430) / W * 1000), int((y0 + 0.95 * step) / H * 1000)],
                        "kind": "answer", "q": i + 1, "label": "a%02d" % (i + 1), "text": ""})
        return json.dumps(out)


def make_backend(kind, **kw):
    kind = (kind or "hf").lower()
    if kind == "hf":
        return HfBackend(**kw)
    if kind == "api":
        return ApiBackend(**kw)
    if kind in ("dryrun", "dry", "fake"):
        return DryRunBackend(**kw)
    raise BackendError("unknown backend %r (use hf, api or dryrun)" % kind)
