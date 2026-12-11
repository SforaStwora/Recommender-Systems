"""Loading the TV dataset and turning raw listings into cleaned fields.

The modelID is only used to build the gold labels (`Dataset.labels`); no other field derived here uses it.
"""
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# the dataset as stored in this repository (data/ next to the dupdetect/ package)
DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "TVs-all-merged.json"


def load_products(path):
    """Flatten {modelID: [listing, ...]} into one list of listings (order as in the JSON file)."""
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    return [listing for listings in raw.values() for listing in listings]


# ----------------------------------------------------------------------------------------------------------------
# Titles
# ----------------------------------------------------------------------------------------------------------------
def clean_title(title):
    """Lower-case, strip shop boilerplate, normalise inch/Hz, drop punctuation.

    Known limitation: dropping punctuation also removes decimal points, so '54.6"' becomes the token '546inch'.
    """
    t = title.lower()
    t = re.sub(r"^newegg\.com\s*-\s*", " ", t)
    t = re.sub(r"\s*-\s*newegg\.com\s*$", " ", t)
    t = re.sub(r"\s*-\s*best buy\s*$", " ", t)
    t = re.sub(r"\s*-\s*lcd tvs\s*-.*thenerds\.net\s*$", " ", t)
    t = re.sub(r"refurbished:?|open box:?", " ", t)
    t = re.sub(r"\((black|white|silver|gray|grey)\)", " ", t)
    t = re.sub(r"\(20\d\d model\)", " ", t)
    t = re.sub(r"(\d)\s*(\"|”|''|-inch|inches|inch|in\b)", r"\1inch", t)
    t = re.sub(r"(\d)\s*-?\s*hz\b", r"\1hz", t)
    t = re.sub(r"[^a-z0-9 ]", "", t)
    return re.sub(r"\s+", " ", t).strip()


UNIT_RE = re.compile(r"^\d+(inch|hz|p|i|k|cmr|ms|w|cdm2|mm|lbs|nits|x)$|^\dd[a-z]+$")


def model_codes(cleaned_title, min_length=5):
    """Title words that look like model numbers: >= min_length characters, letters and digits, not a unit."""
    return {w for w in cleaned_title.split()
            if len(w) >= min_length and re.search(r"[a-z]", w) and re.search(r"\d", w) and not UNIT_RE.match(w)}


def title_size(raw_title):
    """First screen size mentioned in the raw title, rounded to whole inches (None if absent)."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:\"|”|''|-inch|inches|inch|in\b)", raw_title.lower())
    return math.floor(float(m.group(1)) + 0.5) if m else None


# ----------------------------------------------------------------------------------------------------------------
# Key-value attributes, mapped by hand from each shop's own key names
# ----------------------------------------------------------------------------------------------------------------
def _num(s):
    for frac, dec in (("-1/2", ".5"), ("-1/4", ".25"), ("-3/4", ".75"), ("-5/8", ".625"),
                      ("-3/8", ".375"), ("-7/8", ".875"), ("-1/8", ".125")):
        s = s.replace(frac, dec)
    m = re.search(r"\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def _resolution(v):
    v = v.lower()
    if "4k" in v or "2160" in v:
        return "2160"
    m = re.search(r"\d+\s*x\s*(\d+)", v)
    if m:
        h = int(m.group(1))
        return "720" if h in (720, 768) else str(h)
    m = re.search(r"(\d+)[pi]", v)
    return m.group(1) if m else None


def _panel_type(v):
    v = v.lower()
    for t in ("oled", "plasma", "dlp", "projector", "led", "lcd"):
        if t in v:
            return "dlp" if t == "projector" else t
    return None


def attributes(product):
    """Brand, size, refresh rate, resolution and panel type from the key-value pairs (missing keys are left out)."""
    f, out = product["featuresMap"], {}
    b = f.get("Brand") or f.get("Brand Name") or f.get("Brand Name:")
    if b:
        out["brand"] = b.lower().split()[0].strip(",")
    s = (f.get("Screen Size Class") or f.get("Screen Size") or f.get("Display Size")
         or f.get("Screen Size:") or f.get("Screen Size (Measured Diagonally)"))
    if s and _num(s):
        out["size"] = str(math.floor(_num(s) + 0.5))
    hz = [_num(f[k]) for k in ("Screen Refresh Rate", "Refresh Rate", "Enhanced Refresh Rate:", "Standard Refresh Rate:")
          if k in f and _num(f[k])]
    if hz:
        out["hz"] = str(int(max(hz)))
    for k in ("Vertical Resolution", "Recommended Resolution", "Maximum Resolution", "Maximum Resolution:", "Resolution"):
        if k in f and _resolution(f[k]):
            out["res"] = _resolution(f[k])
            break
    for k in ("TV Type", "Display Technology", "Product Type:"):
        if k in f and _panel_type(f[k]):
            out["type"] = _panel_type(f[k])
            break
    if "type" not in out:
        if "LED Technology" in f:
            out["type"] = "led"
        elif "Plasma Panel" in f:
            out["type"] = "plasma"
    return out


# ----------------------------------------------------------------------------------------------------------------
@dataclass
class Dataset:
    products: list
    titles: list            # cleaned titles
    attrs: list             # mapped key-value attributes (dicts)
    codes: list             # model-code sets from titles
    first_word: list        # first word of the cleaned title (used as brand feature)
    brand: np.ndarray       # brand for the brand filter: first title word, else key-value brand, '' if unknown
    size: np.ndarray        # size for the size filter: title size, else key-value size, -1 if unknown
    shop: np.ndarray
    labels: np.ndarray      # gold labels: modelID as given, or lower-cased without punctuation ('cleaned')
    min_code_length: int = 5

    @property
    def n(self):
        return len(self.products)


def prepare(products, label_mode="given", min_code_length=5):
    titles = [clean_title(p["title"]) for p in products]
    attrs = [attributes(p) for p in products]
    first_word = [t.split()[0] if t else "" for t in titles]
    brand = []
    for w, a in zip(first_word, attrs):
        title_brand = None if (not w or w[0].isdigit()) else w
        brand.append(title_brand or a.get("brand") or "")
    size = []
    for p, a in zip(products, attrs):
        s = title_size(p["title"])
        size.append(s if s is not None else (int(a["size"]) if "size" in a else -1))
    if label_mode == "given":
        labels = [p["modelID"] for p in products]
    elif label_mode == "cleaned":
        labels = [re.sub(r"[^a-z0-9]", "", p["modelID"].lower()) for p in products]
    else:
        raise ValueError("label_mode must be 'given' or 'cleaned'")
    return Dataset(products=products, titles=titles, attrs=attrs,
                   codes=[model_codes(t, min_code_length) for t in titles],
                   first_word=first_word, brand=np.array(brand, dtype=object), size=np.array(size, dtype=float),
                   shop=np.array([p["shop"] for p in products]), labels=np.array(labels),
                   min_code_length=min_code_length)
