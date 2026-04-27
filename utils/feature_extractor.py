import re
import math
import string
from collections import Counter
from utils.preprocessor import TextPreprocessor

EN_FREQ = {
    'E': 12.70, 'T': 9.06, 'A': 8.17, 'O': 7.51, 'I': 6.97,
    'N': 6.75, 'S': 6.33, 'H': 6.09, 'R': 5.99, 'D': 4.25,
    'L': 4.03, 'C': 2.78, 'U': 2.76, 'M': 2.41, 'W': 2.36,
    'F': 2.23, 'G': 2.02, 'Y': 1.97, 'P': 1.93, 'B': 1.49,
    'V': 0.98, 'K': 0.77, 'J': 0.15, 'X': 0.15, 'Q': 0.10, 'Z': 0.07
}

BASE64_CHARS  = set(string.ascii_letters + string.digits + "+/=")
HEX_CHARS     = set("0123456789abcdefABCDEF")
MORSE_CHARS   = set(".-/ \n")
BINARY_CHARS  = set("01 \n")
ALPHA_CHARS   = set(string.ascii_letters + " .,!?'\"-\n")

class FeatureExtractor:

    def __init__(self):
        self.pre = TextPreprocessor()

    def extract(self, text: str) -> dict:

        features = {}
        features["_raw"] = text
        features["_ns"] = self.pre.no_spaces(text)
        features.update(self._entropy_features(text))
        features.update(self._frequency_features(text))
        features.update(self._structural_features(text))
        features.update(self._linguistic_features(text))
        return features

    def to_vector(self, features: dict) -> list:

        return [float(features[k]) for k in self.feature_names() if k in features]

    def feature_names(self) -> list:

        return [

            "shannon_entropy", "char_entropy", "bigram_entropy",

            "index_of_coincidence", "chi_squared_english",
            "freq_top1", "freq_top3_ratio",
            "letter_freq_score", "unique_char_ratio",

            "alpha_ratio", "digit_ratio", "space_ratio",
            "uppercase_ratio", "special_char_ratio",
            "base64_char_ratio", "hex_char_ratio",
            "morse_char_ratio", "binary_char_ratio",
            "has_equals_padding", "has_plus_slash",
            "length_mod4", "length_mod2",
            "avg_token_length", "token_count",

            "english_bigram_score", "vowel_consonant_ratio",
            "common_word_score",
        ]

    def _entropy_features(self, text: str) -> dict:
        return {
            "shannon_entropy" : self._shannon(text),
            "char_entropy"    : self._shannon(self.pre.no_spaces(text)),
            "bigram_entropy"  : self._bigram_entropy(text),
        }

    def _shannon(self, s: str) -> float:
        if not s:
            return 0.0
        freq = Counter(s)
        n = len(s)
        return -sum((c / n) * math.log2(c / n) for c in freq.values())

    def _bigram_entropy(self, s: str) -> float:
        s = s.replace(" ", "")
        if len(s) < 2:
            return 0.0
        bigrams = [s[i:i+2] for i in range(len(s) - 1)]
        return self._shannon("".join(bigrams))

    def _frequency_features(self, text: str) -> dict:
        alpha = self.pre.alpha_only(text)
        n = len(alpha)

        if n == 0:
            return {k: 0.0 for k in [
                "index_of_coincidence", "chi_squared_english",
                "freq_top1", "freq_top3_ratio", "letter_freq_score",
                "unique_char_ratio"
            ]}

        freq = Counter(alpha)

        ioc = sum(c * (c - 1) for c in freq.values()) / (n * (n - 1)) if n > 1 else 0.0

        chi2 = sum(
            ((freq.get(c, 0) / n * 100 - EN_FREQ.get(c, 0)) ** 2) / (EN_FREQ.get(c, 0.001))
            for c in string.ascii_uppercase
        )

        mc = freq.most_common(3)
        top1      = mc[0][1] / n if mc else 0.0
        top3_ratio = sum(c for _, c in mc[:3]) / n if mc else 0.0

        lf_score = self._letter_freq_score(freq, n)

        ns = self.pre.no_spaces(text)
        ucr = len(set(ns)) / len(ns) if ns else 0.0

        return {
            "index_of_coincidence" : ioc,
            "chi_squared_english"  : min(chi2, 9999.0),
            "freq_top1"            : top1,
            "freq_top3_ratio"      : top3_ratio,
            "letter_freq_score"    : lf_score,
            "unique_char_ratio"    : ucr,
        }

    def _letter_freq_score(self, freq: Counter, n: int) -> float:

        score = 0.0
        for c, expected in EN_FREQ.items():
            actual = (freq.get(c, 0) / n) * 100
            score += max(0, 10 - abs(actual - expected))
        return score / len(EN_FREQ)

    def _structural_features(self, text: str) -> dict:
        ns    = self.pre.no_spaces(text)
        n     = len(ns) if ns else 1
        total = len(text) if text else 1

        alpha_c   = sum(1 for c in ns if c.isalpha())
        digit_c   = sum(1 for c in ns if c.isdigit())
        upper_c   = sum(1 for c in ns if c.isupper())
        space_c   = sum(1 for c in text if c in " \t\n")
        special_c = sum(1 for c in ns if not c.isalnum())
        b64_c     = sum(1 for c in ns if c in BASE64_CHARS)
        hex_c     = sum(1 for c in ns if c in HEX_CHARS)
        morse_c   = sum(1 for c in text if c in MORSE_CHARS)
        bin_c     = sum(1 for c in text if c in BINARY_CHARS)

        tokens   = text.split()
        avg_tokl = sum(len(t) for t in tokens) / len(tokens) if tokens else 0.0

        return {
            "alpha_ratio"       : alpha_c / n,
            "digit_ratio"       : digit_c / n,
            "space_ratio"       : space_c / total,
            "uppercase_ratio"   : upper_c / max(alpha_c, 1),
            "special_char_ratio": special_c / n,
            "base64_char_ratio" : b64_c / n,
            "hex_char_ratio"    : hex_c / n,
            "morse_char_ratio"  : morse_c / total,
            "binary_char_ratio" : bin_c / total,
            "has_equals_padding": float("=" in text),
            "has_plus_slash"    : float("+" in text or "/" in text),
            "length_mod4"       : float(len(ns) % 4 == 0),
            "length_mod2"       : float(len(ns) % 2 == 0),
            "avg_token_length"  : avg_tokl,
            "token_count"       : float(len(tokens)),
        }

    COMMON_EN = {
        "the","be","to","of","and","a","in","that","have","it",
        "for","not","on","with","he","as","you","do","at","this",
        "but","his","by","from","they","we","say","her","she","or"
    }

    EN_BIGRAMS = {
        "TH":0.0356,"HE":0.0307,"IN":0.0243,"ER":0.0205,"AN":0.0199,
        "RE":0.0185,"ON":0.0176,"AT":0.0149,"EN":0.0145,"ND":0.0135,
        "TI":0.0134,"ES":0.0134,"OR":0.0128,"TE":0.0120,"OF":0.0117,
    }

    def _linguistic_features(self, text: str) -> dict:
        alpha = self.pre.alpha_only(text)
        words = re.findall(r"[a-zA-Z]+", text.lower())

        bg_score = 0.0
        if len(alpha) >= 2:
            bigrams = [alpha[i:i+2] for i in range(len(alpha) - 1)]
            hits = sum(self.EN_BIGRAMS.get(bg, 0) for bg in bigrams)
            bg_score = hits / len(bigrams) if bigrams else 0.0

        vowels    = sum(1 for c in alpha if c in "AEIOU")
        consonants = len(alpha) - vowels
        vc_ratio   = vowels / max(consonants, 1)

        word_score = sum(1 for w in words if w in self.COMMON_EN) / max(len(words), 1)

        return {
            "english_bigram_score"  : bg_score,
            "vowel_consonant_ratio" : vc_ratio,
            "common_word_score"     : word_score,
        }
