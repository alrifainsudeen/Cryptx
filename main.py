import argparse
import json
import sys
from pathlib import Path
from utils.feature_extractor import FeatureExtractor
from utils.preprocessor import TextPreprocessor
from models.classifier import CipherClassifier
from utils.reporter import ForensicReporter
def analyze_text(text: str, classifier: CipherClassifier, verbose: bool = False) -> dict:
    preprocessor = TextPreprocessor()
    extractor    = FeatureExtractor()
    reporter     = ForensicReporter()
    cleaned  = preprocessor.clean(text)
    features = extractor.extract(cleaned)
    result   = classifier.predict(features)
    report = reporter.generate(
        original_text = text,
        cleaned_text  = cleaned,
        features      = features,
        result        = result,
        verbose       = verbose
    )
    return report
def main():
    parser = argparse.ArgumentParser(
        description="Automatic Cipher Pattern Recognizer — Forensic Analysis Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --text "SGVsbG8gV29ybGQ="
  python main.py --file secret.txt --verbose
  python main.py --train
  python main.py --demo
        """
    )
    parser.add_argument("--text",    type=str,  help="Text string to analyze")
    parser.add_argument("--file",    type=str,  help="Path to text file to analyze")
    parser.add_argument("--verbose", action="store_true", help="Show detailed feature breakdown")
    parser.add_argument("--json",    action="store_true", help="Output as JSON")
    parser.add_argument("--train",   action="store_true", help="Retrain the classifier model")
    parser.add_argument("--demo",    action="store_true", help="Run demo with sample ciphers")
    args = parser.parse_args()
    print("\n" + "="*60)
    print("  AUTOMATIC CIPHER PATTERN RECOGNIZER  v1.0")
    print("  Forensic Pre-processing Tool")
    print("="*60 + "\n")
    classifier = CipherClassifier()
    if args.train:
        print("[*] Training classifier on synthetic corpus...")
        classifier.train()
        print("[+] Model trained and saved.\n")
        return
    model_path = Path("models/cipher_model.pkl")
    if model_path.exists():
        classifier.load()
        print("[+] Model loaded from disk.\n")
    else:
        print("[*] No saved model found — training now...")
        classifier.train()
        print("[+] Training complete.\n")
    if args.demo:
        run_demo(classifier, args.verbose)
        return
    if args.text:
        text = args.text
    elif args.file:
        text = Path(args.file).read_text(encoding="utf-8")
    else:
        print("Enter text to analyze (Ctrl+D / Ctrl+Z to submit):\n")
        text = sys.stdin.read()
    report = analyze_text(text, classifier, verbose=args.verbose)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print_report(report, args.verbose)
def print_report(report: dict, verbose: bool):
    r = report
    w = 60
    print("─" * w)
    print(f"  VERDICT     : {r['verdict']}")
    print(f"  CONFIDENCE  : {r['confidence']:.1f}%  [{r['confidence_level'].upper()}]")
    print(f"  DESCRIPTION : {r['description']}")
    print("─" * w)
    print(f"  Entropy          : {r['features']['shannon_entropy']:.4f} bits")
    print(f"  Index of Coinc.  : {r['features']['index_of_coincidence']:.4f}")
    print(f"  Charset Type     : {r['features']['charset_type']}")
    print(f"  Text Length      : {r['features']['text_length']} chars")
    print("─" * w)
    print("  TOP CANDIDATES:")
    for name, score in r["candidates"][:5]:
        bar = "█" * int(score / 5) + "░" * (20 - int(score / 5))
        print(f"    {name:<25} {bar}  {score:.1f}%")
    print("─" * w)
    if verbose and "all_features" in r:
        print("\n  FULL FEATURE VECTOR:")
        for k, v in r["all_features"].items():
            print(f"    {k:<35}: {v}")
        print("─" * w)
    print()
def run_demo(classifier: CipherClassifier, verbose: bool):
    samples = [
        ("Base64",           "SGVsbG8gV29ybGQhIFRoaXMgaXMgQmFzZTY0IGVuY29kZWQu"),
        ("Caesar Shift-3",   "Khoor Zruog! Wklv lv d Fdhvdu flskhu phvvdjh."),
        ("Hex Encoding",     "48656c6c6f20576f726c6421"),
        ("Vigenere",         "Lxfopv ef rnhr Pbln Bwtvb!"),
        ("ROT13",            "Uryyb Jbeyq! Guvf vf EBG13."),
        ("Atbash",           "Svool Dliow! Gsvhv zia zgyzhsw."),
        ("Morse Code",       ".... . .-.. .-.. --- / .-- --- .-. .-.. -.."),
        ("Binary Encoding",  "01001000 01100101 01101100 01101100 01101111"),
        ("English Plaintext","The quick brown fox jumps over the lazy dog near the river."),
    ]
    print(f"{'─'*60}")
    print(f"  DEMO MODE — Analyzing {len(samples)} sample cipher types")
    print(f"{'─'*60}\n")
    for true_label, text in samples:
        report = analyze_text(text, classifier, verbose=False)
        status = "✓" if true_label.split()[0].lower() in report["verdict"].lower() or \
                        report["verdict"].lower() in true_label.lower() else "~"
        print(f"  [{status}] True: {true_label:<22} → Predicted: {report['verdict']:<25} ({report['confidence']:.0f}%)")
    print(f"\n{'─'*60}\n")
if __name__ == "__main__":
    main()
