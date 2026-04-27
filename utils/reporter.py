import json
import hashlib
import datetime

class ForensicReporter:

    def generate(
        self,
        original_text : str,
        cleaned_text  : str,
        features      : dict,
        result        : dict,
        verbose       : bool = False,
    ) -> dict:
        ts = datetime.datetime.utcnow().isoformat() + "Z"
        text_hash = hashlib.sha256(original_text.encode()).hexdigest()

        report = {
            "tool"             : "Automatic Cipher Pattern Recognizer v1.0",
            "timestamp"        : ts,
            "input_sha256"     : text_hash,
            "input_length"     : len(original_text),
            "verdict"          : result["verdict"],
            "confidence"       : result["confidence"],
            "confidence_level" : result["confidence_level"],
            "description"      : result["description"],
            "candidates"       : result["candidates"],
            "features"         : {
                "shannon_entropy"       : round(features["shannon_entropy"], 4),
                "index_of_coincidence"  : round(features["index_of_coincidence"], 4),
                "charset_type"          : self._infer_charset(features),
                "text_length"           : int(features["token_count"] * features["avg_token_length"]),
                "alpha_ratio"           : round(features["alpha_ratio"], 4),
                "unique_char_ratio"     : round(features["unique_char_ratio"], 4),
                "letter_freq_score"     : round(features["letter_freq_score"], 4),
                "english_bigram_score"  : round(features["english_bigram_score"], 6),
            },
        }

        if verbose:
            clean_features = {}

            for k, v in features.items():
                try:

                    if isinstance(v, (int, float)):
                        clean_features[k] = round(float(v), 6)
                except:
                    continue
            report["all_features"] = clean_features

        return report

    def _infer_charset(self, f: dict) -> str:

        if f["binary_char_ratio"] > 0.90:
            return "binary [01]"
        if f["morse_char_ratio"] > 0.88:
            return "morse [.-/]"
        if f["hex_char_ratio"] > 0.96 and f["alpha_ratio"] < 0.6:
            return "hexadecimal [0-9A-F]"
        if f["base64_char_ratio"] > 0.94 and f["has_equals_padding"]:
            return "base64 [A-Za-z0-9+/=]"
        if f["alpha_ratio"] > 0.85:
            return "alphabetic [A-Za-z]"
        return "mixed / unknown"

    def to_json(self, report: dict, indent: int = 2) -> str:
        return json.dumps(report, indent=indent)

    def save(self, report: dict, path: str):
        with open(path, "w") as fh:
            fh.write(self.to_json(report))
