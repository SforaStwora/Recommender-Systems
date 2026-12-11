"""Product representations fed to LSH: ours, the codes+attrs extension, and the MSMP / MSMP+ baselines.

The "shingles only" extension is `ours(..., use_attributes=False)`; it is wired up in evaluation.py."""
import collections
import re

from .lsh import shingles

FREQUENT_CUTOFF = 0.20   # title words in more than 20% of training titles are dropped (chosen by tune.py)


def frequent_words(ds, train_idx, frequent_cutoff):
    """Title words that occur in more than `frequent_cutoff` of the titles in `train_idx`."""
    df = collections.Counter(w for i in train_idx for w in set(ds.titles[i].split()))
    return {w for w, c in df.items() if c / len(train_idx) > frequent_cutoff}


def attribute_tokens(attrs):
    """One token per mapped attribute, e.g. '#size=55'."""
    return {f"#{key}={val}" for key, val in attrs.items()}


def ours(ds, train_idx, k=3, frequent_cutoff=FREQUENT_CUTOFF, use_attributes=True):
    """Character k-shingles of the cleaned title without frequent words, plus mapped attribute tokens.

    Frequent words (in more than `frequent_cutoff` of the titles) are determined on `train_idx` only;
    frequent_cutoff >= 1 keeps all words. Returns one set per product (all products).
    """
    frequent = frequent_words(ds, train_idx, frequent_cutoff)
    sets = []
    for title, attrs in zip(ds.titles, ds.attrs):
        text = " ".join(w for w in title.split() if w not in frequent)
        s = shingles(text, k)
        if use_attributes:
            s |= attribute_tokens(attrs)
        sets.append(s)
    return sets


# ---------------------------------------------------------------------------------------------------------------
# Extension (appendix): no title text at all.
# ---------------------------------------------------------------------------------------------------------------
def codes_attributes(ds):
    """Only the model codes found in the title (as in the code features) plus the mapped attribute tokens."""
    return [set(codes) | attribute_tokens(attrs) for codes, attrs in zip(ds.codes, ds.attrs)]


# ---------------------------------------------------------------------------------------------------------------
# Baselines, following the definitions printed in the papers:
#   MSMP  (van Dam et al., SAC 2016): model words from the title.
#   MSMP+ (Hartveld et al., CAiSE 2018): cleaned title model words + numeric model words from key-value values,
#          and title model words that appear in the values.
# Details the papers leave open were filled in literally (see README).
# ---------------------------------------------------------------------------------------------------------------
MW_TITLE = re.compile(r"[a-zA-Z0-9]*(([0-9]+[^0-9, ]+)|([^0-9, ]+[0-9]+))[a-zA-Z0-9]*")
MW_VALUE = re.compile(r"^\d+(\.\d+)?[a-zA-Z]+$|^\d+(\.\d+)?$")


def title_model_words(s):
    return {m.group(0) for m in MW_TITLE.finditer(s)}


def msmp_plus_clean(s):
    """MSMP+ cleaning: unit variants -> 'inch' / 'hz', lower case, remove spaces/non-alphanumerics before units."""
    s = s.lower()
    s = s.replace('"', "inch")
    s = re.sub(r"-?inches|-?inch", "inch", s)
    s = re.sub(r"hertz|-hz", "hz", s)
    s = re.sub(r"[^a-z0-9]+(?=(inch|hz)\b)", "", s)
    return s


def msmp(ds):
    """MSMP: model words of the raw title (the paper describes no cleaning). One set per product."""
    return [title_model_words(p["title"]) for p in ds.products]


class MSMPPlus:
    """MSMP+: depends on the sample, because title model words are looked up in values across the whole sample."""

    def __init__(self, ds):
        self.title_mw = [title_model_words(msmp_plus_clean(p["title"])) for p in ds.products]
        values = [[msmp_plus_clean(str(v)) for v in p["featuresMap"].values()] for p in ds.products]
        self.value_tokens = [{tok for v in vals for tok in v.split()} for vals in values]
        self.value_mw = [{"v:" + re.match(r"\d+(\.\d+)?", tok).group(0) for tok in toks if MW_VALUE.match(tok)}
                         for toks in self.value_tokens]

    def sets_for(self, idx):
        vocab_title = set().union(*[self.title_mw[i] for i in idx])
        return [self.title_mw[i] | (vocab_title & self.value_tokens[i]) | self.value_mw[i] for i in idx]
