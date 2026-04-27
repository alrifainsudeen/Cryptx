import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flask import Flask, render_template, request, jsonify
from pathlib import Path
from utils.feature_extractor import FeatureExtractor
from utils.preprocessor import TextPreprocessor
from models.classifier import CipherClassifier
app = Flask(__name__)
classifier  = CipherClassifier()
model_path  = Path("models/cipher_model.pkl")
if model_path.exists():
    classifier.load(); print("[+] Model loaded.")
else:
    print("[*] Training..."); classifier.train(verbose=False); print("[+] Done.")
extractor    = FeatureExtractor()
preprocessor = TextPreprocessor()
CATEGORY = {
    "Plaintext (English)" : "plain",
    "Base64"              : "encoded",
    "Hex Encoding"        : "encoded",
    "Morse Code"          : "encoded",
    "Binary Encoding"     : "encoded",
    "Caesar Cipher"       : "encrypted",
    "Shifted Text"        : "encrypted",
    "Vigenere Cipher"     : "encrypted",
    "ROT13"               : "encrypted",
    "Atbash"              : "encrypted",
    "Transposition Cipher": "transposed",
    "Rail Fence Cipher"   : "transposed",
    "Random / Mixed Noise": "noise",
}
CATEGORY_LABEL = {
    "plain"     : "Plain Text",
    "encoded"   : "Encoded",
    "encrypted" : "Encrypted",
    "transposed": "Transposition",
    "noise"     : "Random / Noise",
}
CATEGORY_DESC = {
    "plain"     : "Normal readable English. No encoding or encryption detected.",
    "encoded"   : "Encoded with a reversible scheme. No secret key needed — can be decoded directly.",
    "encrypted" : "Encrypted with a substitution cipher. A key or known shift pattern is required to decrypt.",
    "transposed": "Letters rearranged without substitution (transposition). Letter frequencies match English perfectly.",
    "noise"     : "Random or mixed noise — passwords, hash output, tokens, or garbled data. No recognizable cipher pattern.",
}
@app.route("/")
def index():
    return render_template("index.html")
@app.route("/analyze", methods=["POST"])
def analyze():
    data = request.get_json()
    text = data.get("text","").strip()
    if not text:
        return jsonify({"error": "No text provided"}), 400
    cleaned    = preprocessor.clean(text)
    features   = extractor.extract(cleaned)
    result     = classifier.predict(features)
    verdict  = result["verdict"]
    category = CATEGORY.get(verdict, "encrypted")
    return jsonify({
        "verdict"          : verdict,
        "category"         : category,
        "category_label"   : CATEGORY_LABEL[category],
        "category_desc"    : CATEGORY_DESC[category],
        "confidence"       : result["confidence"],
        "confidence_level" : result["confidence_level"],
        "description"      : result["description"],
        "features"         : {
            "shannon_entropy"      : round(features["shannon_entropy"], 4),
            "index_of_coincidence" : round(features["index_of_coincidence"], 4),
            "charset_type"         : _infer_charset(features),
            "alpha_ratio"          : round(features["alpha_ratio"], 4),
            "unique_char_ratio"    : round(features["unique_char_ratio"], 4),
            "letter_freq_score"    : round(features["letter_freq_score"], 4),
        },
    })
def _infer_charset(f):
    if f["binary_char_ratio"] > 0.88: return "binary [01]"
    if f["morse_char_ratio"]  > 0.86: return "morse [.-/]"
    if f["hex_char_ratio"]    > 0.96 and f["alpha_ratio"] < 0.6: return "hexadecimal [0-9A-F]"
    if f["base64_char_ratio"] > 0.94 and f["has_equals_padding"]: return "base64 [A-Za-z0-9+/=]"
    if f["alpha_ratio"]       > 0.85: return "alphabetic [A-Za-z]"
    return "mixed / unknown"
if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
