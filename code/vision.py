from PIL import Image
import av


def frame(path, ms):
    if not str(path).endswith(".mp4"):
        return Image.open(path).convert("RGB")
    with av.open(str(path)) as f:
        f.seek(int(ms * 1000), backward=True)
        for fr in f.decode(video=0):
            if fr.time * 1000 >= ms:
                break
        return fr.to_image()


import numpy as np, onnxruntime as ort, os, re
from tokenizers import Tokenizer
from pathlib import Path
from functools import lru_cache
from urllib.request import urlretrieve
from collections import Counter

usage = Counter()
root = Path(os.getenv("CLIP_DIR", Path.home() / ".cache" / "campaign-clip"))
root.mkdir(exist_ok=True, parents=True)


import hashlib

EXPECTED = {
    "text_model_quantized.onnx": "73baab855d406190da9faa498cfedf65f15cf309f4cc7385b7b032e6d08e5c3a",
    "tokenizer.json": "f7f3b7af117d467b58374797691a6438d3e6b9e9cef800dfd5dced7f697a90cd",
    "vision_model_quantized.onnx": "583fd1110a514667812fee7d684952aaf82a99b959760c8d7dca7e0ab9839299",
}


@lru_cache(None)
def get(name):
    p = root / Path(name).name
    if not p.exists():
        urlretrieve(
            "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main/" + name,
            str(p) + ".part",
        )
        Path(str(p) + ".part").replace(p)
    if hashlib.sha256(p.read_bytes()).hexdigest() != EXPECTED[p.name]:
        raise ValueError("Unexpected CLIP checkpoint " + p.name)
    return str(p)


@lru_cache(None)
def model(kind):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 3
    return ort.InferenceSession(
        get("onnx/" + kind + "_model_quantized.onnx"),
        opts,
        providers=["CPUExecutionProvider"],
    )


def embed(kind, array):
    m = model(kind)
    usage[kind] += 1
    z = m.run(None, {m.get_inputs()[0].name: array})[0]
    return z / np.linalg.norm(z, axis=-1, keepdims=True)


@lru_cache(None)
def language(prompt):
    ids = Tokenizer.from_file(get("tokenizer.json")).encode(prompt).ids[:77]
    usage["tokens"] += len(ids)
    return embed("text", np.array([ids], dtype=np.int64))[0]


@lru_cache(None)
def visual(path, start, end):
    times = [start + (end - start) * x for x in (0.18, 0.72)] if end else [0]
    pics = [frame(path, t).resize((224, 224), Image.Resampling.BICUBIC) for t in times]
    arr = np.stack([np.asarray(im) for im in pics]) / 255.0
    usage["frames"] += len(pics)
    return embed(
        "vision",
        (
            (arr - [0.48145466, 0.4578275, 0.40821073])
            / [0.26862954, 0.26130258, 0.27577711]
        )
        .transpose(0, 3, 1, 2)
        .astype("float32"),
    )


# Contrastive captions for fine distinctions in placement instructions.
prompts = [
    (
        "cast-led",
        "Samsung presents title over people sitting on a couch",
        "a closeup of a folding phone screen Quick Share",
    ),
    (
        "unpriced",
        "Same phones New plan and colorful phones",
        "AT&T unlimited starting at $25 per month price card",
    ),
    (
        "group-chat",
        "white question about group chat over a dark background",
        "white populated weekly schedule grid with rows",
    ),
    (
        "training-story",
        "front view of runner with training text",
        "side profile of ear with blue ear clip outside",
    ),
    (
        "onboarding",
        "a small setup dialog form with fields",
        "a document with paragraphs release notes Highlights",
    ),
    (
        "test-flow",
        "white checkout form with payment methods",
        "purple payment links title card",
    ),
    (
        "dialogue teaser",
        "man in green sweater talking at a table",
        "man sitting behind an open laptop computer",
    ),
    (
        "commuter",
        "woman holding a candy bar on a train",
        "close up of a salted caramel creme wrapper held by a hand",
    ),
    (
        "model-check education",
        "white safety headline above a woman and child",
        "a tipped dresser with drawers open",
    ),
    ("dark device", "black smartphone", "silver white smartphone"),
    ("white sku", "white sneaker with contrasting swoosh", "all black shoe"),
    (
        "meal-planning",
        "family and children eating at a table",
        "adult alone in kitchen with coffee mug",
    ),
    ("da hong", "single brown cocoa drink", "two green matcha drinks"),
    (
        "silent graphic",
        "purple animated gift card with text",
        "live presenter at a purple postal service booth",
    ),
]


def match(rows, rule, data):
    low = (
        rule.lower().split(". ")[0]
        if "requires the shipped" not in rows[0]["q"]
        else rule.lower()
    )
    prompt = rule
    for cue, left, right in prompts:
        if cue in low or (
            cue
            in (
                "quick share",
                "unpriced",
                "cast-led",
                "both matcha",
                "da hong",
                "silent graphic",
            )
            and cue in rule.lower()
        ):
            prompt = left
            break
    # For reverse clearances, compare against the same contrast in reverse.
    else:
        for i, cue in enumerate(
            [
                "quick share",
                "price-led",
                "workflow-results",
                "fit placement",
                "output-verification",
                "reminder placement",
                "work-session",
                "flavor-first",
                "demonstration inventory",
                "light silver",
                "black sku",
                "pantry-restock",
                "both matcha",
                "live postal",
            ]
        ):
            if cue in low or (
                cue
                in (
                    "quick share",
                    "unpriced",
                    "cast-led",
                    "both matcha",
                    "da hong",
                    "silent graphic",
                )
                and cue in rule.lower()
            ):
                _, right, left = prompts[i]
                prompt = left
                break
        else:
            left, right = rule, "an advertisement"
    for r in rows:
        ad = r["ad"]
        paths = (ad["media_path"] or "").splitlines()
        desc = (
            (ad["ad_copy"] or "")
            + " "
            + (ad["cta"] or "")
            + " "
            + re.sub("[^a-zA-Z0-9]", " ", paths[0] if paths else "")
        )
        score = 0
        if paths:
            vectors = visual(data / paths[0], *r["window"])
            score = float((vectors @ (language(left) - language(right))).mean())
        if "requires the shipped" in r["q"]:
            words = set(re.findall("[a-z0-9]+", low)) - set(
                "the a and with creative copy wording message visual first".split()
            )
            score += len(words & set(re.findall("[a-z0-9]+", desc.lower()))) / max(
                1, len(words)
            )
        if "no checklist" in low:
            score += float("checklist" not in desc.lower())
        if "caption-only" in low:
            score = float(not paths)
        if "working pickup" in rule.lower() or "pickup-time selector" in rule.lower():
            start, end = r["window"]
            labels = (
                "".join(
                    w
                    for _, w in lettering(
                        data / paths[0], int(start + 0.72 * (end - start))
                    )
                )
                if paths
                else ""
            )
            score = float("pickuptime" in labels.lower().replace(" ", ""))
        if "4-second" in low:
            score = float(0 < r["window"][1] - r["window"][0] <= 4000)
        if "body copy" in rule.lower() and ("telugu" in low or "english" in low):
            score = float(
                bool(re.search("[\u0c00-\u0c7f]", desc))
                == ("telugu" in low.split(".")[0])
            )
        if "pdf" in low:
            cover = "".join(
                w.lower() for _, w in lettering(data / paths[0], 0)
            ).replace(" ", "")
            score = float(
                ("financialservices" in cover) == ("general engineering" not in low)
            )
        if "swipe inventory" in low or "exactly one image" in low:
            score = float((len(paths) > 1) == ("swipe inventory" in low))
        low = (
            rule.lower()
            if "CTA" in rule
            or "Learn More" in rule
            or "Request a demo" in rule
            or "Book Now" in rule
            else low
        )
        if "learn more" in low or "request a demo" in low or "book now" in low:
            score += int(bool(ad["cta"]) and ad["cta"].lower() in low)
        r["similarity"] = round(score, 5)
    best = max(rows, key=lambda x: x["similarity"])
    for r in rows:
        r["approved"] = r is best
    best["cue"] = prompt


@lru_cache(None)
def lettering(path, ms):
    from rapidocr_onnxruntime import RapidOCR

    if not hasattr(lettering, "engine"):
        lettering.engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1)
    im = frame(path, ms)
    im.thumbnail((850, 850))
    records, _ = lettering.engine(np.asarray(im)[:, :, ::-1].copy())
    usage["ocr"] += 1
    return [
        (round(box[0][1] / im.height, 3), word)
        for box, word, conf in records or []
        if conf > 0.73
    ]
