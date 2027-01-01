"""Translate bubbles with any OpenAI-compatible chat API: online with your key, or a model on this PC."""
import base64
import io
import json
import re
import urllib.error
import urllib.request

from .ocr import _ocr_crop

PRESETS = {"Gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
           "OpenAI": "https://api.openai.com/v1", "OpenRouter": "https://openrouter.ai/api/v1",
           "Ollama (this PC)": "http://localhost:11434/v1", "LM Studio (this PC)": "http://localhost:1234/v1"}
SOURCES = ["Japanese", "Korean", "Chinese"]
TARGETS = ["English", "Hinglish", "Spanish", "French", "German", "Italian", "Portuguese", "Indonesian",
           "Russian", "Polish", "Turkish", "Vietnamese"]
PROMPT = ("Translate these {source} comic bubbles into natural {target}. They are from one page, in reading "
          "order, so keep names and tone consistent. Give the original text (without furigana) and the translation. "
          'Reply with JSON only: {{"1": {{"original": "...", "translation": "..."}}}}')


def _call(url, key, path, body=None):
    headers = {"Content-Type": "application/json", "User-Agent": "mangatool"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    req = urllib.request.Request(url.rstrip("/") + path, json.dumps(body).encode() if body else None, headers)
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"The service answered {e.code}: {e.read()[:300].decode('utf-8', 'replace')}")
    except urllib.error.URLError as e:
        raise RuntimeError(f"Cannot reach {url}: {e.reason}")


def models(url, key):
    return sorted(m["id"].removeprefix("models/") for m in _call(url, key, "/models")["data"])


def translate(img, bubbles, url, key, model, context="", source="Japanese", target="English"):
    """Fill 'en' (and 'jp' if missing) of bubbles that have no English yet. Returns how many."""
    todo = [b for b in bubbles if b.get("active", True) and not b.get("en")]
    if not todo:
        return 0
    content = [{"type": "text", "text": PROMPT.format(source=source, target=target) + (f"\nPrevious page, for context:\n{context}" if context else "")}]
    for b in todo:
        known = b.get("jp", "") if source == "Japanese" else ""  # the installed reader only knows Japanese
        content.append({"type": "text", "text": f"Bubble {b['id']}: {known}"})
        if not known:  # no reader installed: the model reads the picture itself
            buf = io.BytesIO()
            _ocr_crop(img, b).save(buf, "PNG")
            data = base64.b64encode(buf.getvalue()).decode()
            content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}})
    if all(c["type"] == "text" for c in content):  # plain string: works with text-only models
        content = "\n".join(c["text"] for c in content)
    reply = _call(url, key, "/chat/completions", {"model": model, "messages": [{"role": "user", "content": content}]})
    text = reply["choices"][0]["message"]["content"] or ""
    found = re.search(r"\{.*\}", text, re.S)
    try:
        answers = json.loads(found.group())
    except (AttributeError, ValueError):
        raise RuntimeError("The model did not reply in the expected format. Try another model.")
    done = 0
    for b in todo:
        a = answers.get(str(b["id"]))
        if isinstance(a, dict) and a.get("translation"):
            b["en"], done = str(a["translation"]), done + 1
            if source != "Japanese" or not b.get("jp"):
                b["jp"] = str(a.get("original", ""))
    if not done:
        raise RuntimeError("The model returned no translations.")
    return done
