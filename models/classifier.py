import pickle, re
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import classification_report

from utils.feature_extractor import FeatureExtractor
from utils.preprocessor import TextPreprocessor
from data.corpus_generator import CorpusGenerator

MODEL_PATH = Path("models/cipher_model.pkl")

CIPHER_LABELS = [
    "Base64",
    "Hex Encoding",
    "Caesar Cipher",
    "Vigenere Cipher",
    "ROT13",
    "Atbash",
    "Morse Code",
    "Binary Encoding",
    "Plaintext (English)",
    "Random / Mixed Noise",
    "Transposition Cipher",
]

DESCRIPTIONS = {
    "Base64"             : "Base64-encoded text. Decode with base64.b64decode().",
    "Hex Encoding"       : "Hex-encoded bytes. Each pair represents one ASCII character.",
    "Caesar Cipher"      : "Monoalphabetic shift cipher. Brute-force all 25 shifts to find the key.",
    "Shifted Text"       : "Likely Caesar-style shifted text (small shift, commonly 1-3).",
    "Vigenere Cipher"    : "Polyalphabetic keyword cipher. Use Kasiski/Friedman to find key length.",
    "ROT13"              : "Caesar with shift=13 (self-inverse). Apply ROT13 again to decode.",
    "Atbash"             : "Mirror alphabet (A↔Z). Apply same transform to decode.",
    "Morse Code"         : "Dot-dash encoding. Split on space for letters, '/' for words.",
    "Binary Encoding"    : "8-bit ASCII binary groups. Split on spaces and convert each to chr().",
    "Plaintext (English)": "No encoding or encryption detected. This is natural English text.",
    "Random / Mixed Noise": "Random or mixed noise — passwords, hash output, or garbled data. No recognizable cipher pattern.",
    "Transposition Cipher": "Letters rearranged (not substituted). Includes columnar transposition and rail fence variants. Letter frequencies match English.",
    "Rail Fence Cipher"   : "Zig-zag transposition across rails. Letters are rearranged without substitution.",
}
EN_WORDS = set([
    'THE','AND','FOR','ARE','BUT','NOT','YOU','ALL','ANY','CAN','CAT','HER','WAS','ONE',
    'OUR','OUT','DAY','GET','HAS','HIM','HIS','HOW','MAN','NEW','NOW','OLD','SEE',
    'TWO','WAY','WHO','BOY','DID','ITS','LET','PUT','SAY','SHE','TOO','USE',
    'HELLO','WORLD','COMPUTER','SCIENCE','ATTACK','DAWN','SECRET','MEETING',
    'THIS','THAT','WITH','HAVE','FROM','THEY','WILL','BEEN','WHEN','WHAT',
    'WERE','THERE','THEIR','SAID','EACH','WHICH','DO','AN','AS','AT','BE',
    'BY','GO','HE','IF','IN','IS','IT','ME','MY','NO','OF','ON','OR','SO',
    'TO','UP','US','WE','QUICK','BROWN','FOX','JUMPS','OVER','LAZY','DOG',
    'CODE','DATA','SAFE','OPEN','DARK','FIRE','GOLD','KING','TIME','LIFE',
    'LOVE','GOOD','JUST','KNOW','LIKE','MAKE','MOST','MOVE','MUCH','NEED',
    'ONLY','SAME','SEEM','SHOW','SUCH','TAKE','TELL','THAN','THEM','THEN',
    'VERY','WANT','WELL','WENT','INTO','ALSO','BACK','CALL','COME','DOWN',
    'EVEN','FIND','GIVE','HAND','HERE','HIGH','KEEP','KIND','LAST','LEFT',
    'LONG','LOOK','MADE','MANY','MORE','MUST','NAME','NEXT','PART','PLAY',
    'REAL','SOME','STILL','SURE','THINK','THOSE','THREE','THROUGH','PLACE',
    'NEVER','EVERY','COULD','WOULD','SHOULD','MIGHT','ABOUT','AFTER','AGAIN',
    'ALONG','AMONG','BELOW','BETWEEN','DURING','BEFORE','AROUND','WHILE',
    'WHERE','WITHIN','WITHOUT','ACROSS','BEHIND','THOUGH','UNTIL','UNDER',
    'ABOVE','AGAINST','TOWARD','UPON','MESSAGE','HIDDEN','CIPHER','PLAIN',
    'TEXT','ENCODE','DECODE','CRYPTO','FORENSIC','ANALYST','SYSTEM','SIGNAL',
    'NETWORK','PACKET','BUFFER','INFORMATION','SECURITY','DIGITAL','BINARY',
    'LETTER','WORD','SENTENCE','PARAGRAPH','DOCUMENT','FILE','RANDOM','KEY',
    'PASS','LOCK','HASH','SALT','DATA','SEND','RECEIVE','TRANSMIT','DETECT',
    'FOUND','SEEN','KNOWN','USED','MADE','CAME','WENT','TOOK','GAVE','KEPT',
    'LED','SET','LET','PUT','RAN','SAW','WON','WAR','BOX','CAR','BAR','FAR',
    'HAD','HIT','HOT','HUG','JOY','LAW','LAY','LIE','LIT','MAP','MET','MIX',
    'MOB','MOD','MOO','MOP','MUD','NAP','NAY','NET','NIL','NOD','ODD','OFT',
    'OIL','OWN','PAD','PAL','PAN','PAY','PEG','PEN','PET','PIE','PIG','PIN',
    'PIT','PLY','POD','POP','POT','PRY','PUB','PUN','PUP','PUS','RAG','RAM',
    'RAP','RAT','RAW','RIB','RID','RIG','RIM','RIP','ROB','ROD','ROT','ROW',
    'RUB','RUG','RUM','RUN','SAC','SAD','SAG','SAP','SAT','SAW','SEA','SET',
    'SEW','SIN','SIP','SIR','SIT','SIX','SKI','SKY','SLY','SOB','SOD','SON',
    'SOP','SOW','SOY','SPA','SPY','STY','SUB','SUM','SUN','SUP','TAB','TAD',
    'TAG','TAN','TAP','TAR','TAX','TEA','TEN','TIE','TIN','TIP','TOE','TON',
    'TOP','TOT','TOW','TUB','TUG','TUN','TUP','URN','VAN','VAR','VAT','VET',
    'VIA','VIE','VOW','WAD','WAG','WAX','WEB','WED','WEE','WIG','WIN','WIT',
    'WOE','WOK','WON','WOO','YAK','YAM','YAP','YAW','YEA','YES','YEW','YIN',
])

EN_FREQ = {
    'E':12.70,'T':9.06,'A':8.17,'O':7.51,'I':6.97,'N':6.75,'S':6.33,
    'H':6.09,'R':5.99,'D':4.25,'L':4.03,'C':2.78,'U':2.76,'M':2.41,
    'W':2.36,'F':2.23,'G':2.02,'Y':1.97,'P':1.93,'B':1.49,'V':0.98,
    'K':0.77,'J':0.15,'X':0.15,'Q':0.10,'Z':0.07
}

VIGENERE_KEYS = [
    "LEMON","KEY","SECRET","CIPHER","CRYPTO","FLAG","PASSWORD","CODE","FORENSIC",
    "PYTHON","SIGNAL","ALPHA","BETA","DELTA","OMEGA","HACK","LOCK","SAFE","DATA",
    "INFO","MAGIC","KING","QUEEN","FIRE","GOLD","BLUE","RED","ACE","TOP","GUN",
    "MOON","STAR","WORD","BOOK","ZERO","OPEN","DARK","LIGHT","STORM","SNAKE",
    "EAGLE","TIGER","LION","BEAR","FOX","CAT","DOG","SUN","SKY","SEA","WIND",
    "ROCK","SAND","SNOW","RAIN","ROSE","JADE","RUBY","OPAL","JAVA","RUST",
    "A","B","C","D","E","F","G","H","I","J","K","L","M",
    "N","O","P","Q","R","S","T","U","V","W","X","Y","Z",
    "AB","AC","AD","AE","BC","BD","BE","CD","CE","DE",
    "ABC","ACE","ADE","BCD","CDE","DEF","EFG","FGH","GHI","HIJ",
    "THE","AND","FOR","ARE","BUT","NOT","YOU","ALL","ANY","CAN",
    "ONE","TWO","GOD","MAN","WAR","NET","WEB","HIT","MAP","RUN",
    "TEST","PASS","USER","ADMIN","ROOT","HOST","PING","HASH","SALT",
    "MASK","WRAP","KEYS","LOCK","DOOR","TIME","LIFE","LOVE","HOPE",
]

class CipherClassifier:

    def __init__(self):
        self.extractor = FeatureExtractor()
        self.pre       = TextPreprocessor()
        self.pipeline  = None
        self.encoder   = LabelEncoder()
        self.encoder.fit(CIPHER_LABELS)
        self._build_pipeline()

    def _build_pipeline(self):
        rf  = RandomForestClassifier(n_estimators=400, max_features="sqrt",
                                     class_weight="balanced", random_state=42, n_jobs=-1)
        gb  = GradientBoostingClassifier(n_estimators=250, learning_rate=0.07,
                                          max_depth=6, random_state=42)
        svc = SVC(kernel="rbf", C=15, gamma="scale", probability=True,
                  class_weight="balanced", random_state=42)
        ensemble = VotingClassifier(
            estimators=[("rf",rf),("gb",gb),("svc",svc)],
            voting="soft", weights=[3,2,1])
        self.pipeline = Pipeline([("scaler",StandardScaler()),("classifier",ensemble)])

    def train(self, verbose=True):
        gen = CorpusGenerator(samples_per_class=800)
        texts, labels = gen.generate()
        X = np.array([self.extractor.to_vector(self.extractor.extract(t)) for t in texts])
        y = self.encoder.transform(labels)
        if verbose:
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            scores = cross_val_score(self.pipeline, X, y, cv=cv, scoring="f1_macro", n_jobs=-1)
            print(f"    Cross-val F1: {scores.mean():.3f} ± {scores.std():.3f}")
        self.pipeline.fit(X, y)
        if verbose:
            print("\n" + classification_report(y, self.pipeline.predict(X),
                  target_names=self.encoder.classes_, zero_division=0))
        self.save()
    def predict(self, features: dict) -> dict:
        raw_text = features.get("_raw", "").strip().upper()
        tokens = re.findall(r'[A-Z]{2,}', raw_text)
        if tokens:
            known_words = [t for t in tokens if t in EN_WORDS]
            if (len(tokens) == 1 and raw_text in EN_WORDS) or (len(known_words) == len(tokens)):
                return self._result("Plaintext (English)", 99.0, self._make_scores("Plaintext (English)", 99.0))
            elif len(tokens) > 1 and (len(known_words) / len(tokens) >= 0.6):
                return self._result("Plaintext (English)", 85.0, self._make_scores("Plaintext (English)", 85.0))

        compact = re.sub(r'[^A-Z]', '', raw_text)
        if compact and len(compact) >= 12:
            compact_ratio = len(compact) / max(len(raw_text), 1)
            compact_score = self._substring_word_score(compact)
            ioc = features.get("index_of_coincidence", 0.0)
            if compact_ratio >= 0.95 and compact_score >= 0.18 and ioc >= 0.045:
                return self._result(
                    "Plaintext (English)",
                    88.0,
                    self._make_scores("Plaintext (English)", 88.0),
                )

        s1 = self._stage1_structural(features)
        if s1: return self._result(*s1)

        s2 = self._stage2_transposition(features)
        if s2: return self._result(*s2)

        s3 = self._stage3_oracle(features)
        if s3: return self._result(*s3)

        s4 = self._stage4_ioc_fallback(features)
        if s4: return self._result(*s4)

        try:
            vec = np.array(self.extractor.to_vector(features)).reshape(1,-1)
            proba = self.pipeline.predict_proba(vec)[0]
            scores = {l: round(proba[i]*100, 2) for i,l in enumerate(self.encoder.classes_)}
            verdict = max(scores, key=scores.get)
            return self._result(verdict, scores[verdict], scores)
        except:
            return self._result("Plaintext (English)", 10.0, self._make_scores("Plaintext (English)", 10.0))

    def _stage1_structural(self, f):
        b64r   = f["base64_char_ratio"]
        hexr   = f["hex_char_ratio"]
        morsec = f["morse_char_ratio"]
        binc   = f["binary_char_ratio"]
        pad    = f["has_equals_padding"]
        mod4   = f["length_mod4"]
        mod2   = f["length_mod2"]
        alphar = f["alpha_ratio"]
        digitr = f["digit_ratio"]
        atl    = f["avg_token_length"]
        tokc   = f["token_count"]
        ioc    = f["index_of_coincidence"]
        spec   = f["special_char_ratio"]
        raw    = f.get("_raw","")

        if binc > 0.88 and 7.5 <= atl <= 8.5 and tokc >= 2:
            return "Binary Encoding", 97, self._make_scores("Binary Encoding", 97)

        if morsec > 0.88 and tokc >= 3 and alphar < 0.05:
            return "Morse Code", 97, self._make_scores("Morse Code", 97)

        if hexr > 0.97 and mod2 and digitr > 0.08 and alphar < 0.62:
            return "Hex Encoding", 96, self._make_scores("Hex Encoding", 96)

        if b64r > 0.95 and mod4 and pad:
            return "Base64", 96, self._make_scores("Base64", 96)

        if b64r > 0.97 and mod4 and len(f.get("_ns","")) > 10 and digitr > 0.08:
            return "Base64", 91, self._make_scores("Base64", 91)

        special_ratio = sum(1 for c in raw if not c.isalnum() and c not in ' \t\n') / max(len(raw),1)
        if special_ratio > 0.18 and alphar < 0.75:
            return "Random / Mixed Noise", 90, self._make_scores("Random / Mixed Noise", 90)
        if digitr > 0.18 and alphar < 0.82 and ioc < 0.018:
            return "Random / Mixed Noise", 85, self._make_scores("Random / Mixed Noise", 85)

        return None

    def _stage2_transposition(self, f):

        alphar = f["alpha_ratio"]
        ioc    = f["index_of_coincidence"]
        lfs    = f["letter_freq_score"]
        raw    = f.get("_raw","")

        if alphar < 0.75 or len(raw) < 8:
            return None

        if self._word_score(raw) >= 0.25:
            return None

        if ioc >= 0.055 and lfs >= 5.5:

            rf_best = 0.0
            letters = re.sub(r'[^A-Za-z]', '', raw)
            for rails in range(2, 7):
                decoded = self._rail_fence_decode(letters, rails)
                ws = self._decoded_text_score(decoded)
                if ws > rf_best:
                    rf_best = ws

            col_best = 0.0
            for ncols in range(3, 10):
                decoded = self._columnar_decode(letters, ncols)
                ws = self._decoded_text_score(decoded)
                if ws > col_best:
                    col_best = ws
            best = max(rf_best, col_best)
            if best >= 0.20:
                conf = min(round(best * 90, 1), 84.0)
                if rf_best >= 0.20 and rf_best >= (col_best + 0.05):
                    return "Rail Fence Cipher", conf, self._make_scores("Rail Fence Cipher", conf)
                return "Transposition Cipher", conf, self._make_scores("Transposition Cipher", conf)
            if ioc >= 0.062 and lfs >= 6.5:
                conf = min(round(ioc * 900, 1), 72.0)
                return "Transposition Cipher", conf, self._make_scores("Transposition Cipher", conf)

        return None
    def _decoded_text_score(self, text):
        spaced_score = self._word_score(text)
        nospace = re.sub(r'[^A-Za-z]', '', text).upper()
        compact_score = self._substring_word_score(nospace)
        return max(spaced_score, compact_score)

    def _substring_word_score(self, text):
        if not text:
            return 0.0
        words = [w for w in EN_WORDS if len(w) >= 3]
        covered = 0
        for w in words:
            if w in text:
                covered += len(w)
        return min(covered / max(len(text) * 2.0, 1.0), 1.0)
    def _rail_fence_decode(self, text, rails):
        n = len(text)
        if rails == 1 or rails >= n:
            return text
        pattern = []
        rail, direction = 0, 1
        for _ in range(n):
            pattern.append(rail)
            if rail == 0: direction = 1
            elif rail == rails - 1: direction = -1
            rail += direction
        rail_lengths = [0] * rails
        for r in pattern:
            rail_lengths[r] += 1
        rails_data, idx = [], 0
        for length in rail_lengths:
            rails_data.append(list(text[idx:idx+length]))
            idx += length
        rail_idx = [0] * rails
        result = []
        for r in pattern:
            result.append(rails_data[r][rail_idx[r]])
            rail_idx[r] += 1
        return "".join(result)
    def _columnar_decode(self, text, ncols):
        n = len(text)
        if n < ncols:
            return text
        nrows = n // ncols
        remainder = n % ncols
        cols = []
        idx = 0
        for c in range(ncols):
            col_len = nrows + (1 if c < remainder else 0)
            cols.append(list(text[idx:idx+col_len]))
            idx += col_len
        result = []
        for r in range(nrows + (1 if remainder else 0)):
            for c in range(ncols):
                if r < len(cols[c]):
                    result.append(cols[c][r])
        return "".join(result)
    def _stage3_oracle(self, f):
        alphar = f["alpha_ratio"]
        if alphar < 0.68:
            return None
        raw = f.get("_raw","")
        if not raw or len(raw.replace(" ","")) < 4:
            return None
        scores = {}
        scores["ROT13"] = self._word_score(self._rot13(raw))
        scores["Atbash"] = self._word_score(self._atbash(raw))
        scores["Plaintext (English)"] = self._word_score(raw) * 1.2
        best_caesar, best_shift = 0.0, 3
        for shift in range(1, 26):
            ws = self._word_score(self._caesar(raw, shift))
            if ws > best_caesar:
                best_caesar, best_shift = ws, shift
        scores["Caesar Cipher"] = best_caesar
        best_vig = 0.0
        for key in VIGENERE_KEYS:
            ws = self._word_score(self._vigenere(raw, key))
            if ws > best_vig:
                best_vig = ws
        scores["Vigenere Cipher"] = best_vig

        winner = max(scores, key=scores.get)
        best   = scores[winner]
        if best < 0.22:
            return None
        if winner == "Caesar Cipher" and best_shift == 13:
            winner = "ROT13"
        if winner == "Caesar Cipher" and best_shift == 1:
            winner = "Shifted Text"
        if winner == "Vigenere Cipher" and scores.get("Caesar Cipher",0) > best * 0.75:
            ioc = f["index_of_coincidence"]
            if ioc > 0.060:
                winner = "Caesar Cipher"
                best = scores["Caesar Cipher"]

        conf = min(round(best * 95, 1), 97.0)
        return winner, conf, self._make_scores(winner, conf)
    def _stage4_ioc_fallback(self, f):
        alphar  = f["alpha_ratio"]
        ioc     = f["index_of_coincidence"]
        entropy = f["shannon_entropy"]
        lfs     = f["letter_freq_score"]

        if alphar < 0.68:
            return None

        if ioc >= 0.060:
            if lfs >= 6.5:
                return "Transposition Cipher", min(round(ioc*700,1),70.0), self._make_scores("Transposition Cipher", 65.0)
            return "Caesar Cipher", min(round(ioc*800,1),75.0), self._make_scores("Caesar Cipher", min(round(ioc*800,1),75.0))

        if 0.030 <= ioc < 0.060 and entropy > 2.5:
            conf = min(round((0.060-ioc)*1500+40,1), 72.0)
            return "Vigenere Cipher", conf, self._make_scores("Vigenere Cipher", conf)

        if ioc < 0.030 and alphar > 0.85:
            return "Vigenere Cipher", 40.0, self._make_scores("Vigenere Cipher", 40.0)

        return None
    def _rot13(self, t):
        return t.translate(str.maketrans(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
            "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm"))

    def _atbash(self, t):
        r=[]
        for c in t:
            if c.isupper(): r.append(chr(ord('Z')-(ord(c)-ord('A'))))
            elif c.islower(): r.append(chr(ord('z')-(ord(c)-ord('a'))))
            else: r.append(c)
        return "".join(r)

    def _caesar(self, t, shift):
        r=[]
        for c in t:
            if c.isalpha():
                base=ord('A') if c.isupper() else ord('a')
                r.append(chr((ord(c)-base-shift)%26+base))
            else: r.append(c)
        return "".join(r)

    def _vigenere(self, t, key):
        r,ki=[],0
        for c in t:
            if c.isalpha():
                shift=ord(key[ki%len(key)].upper())-ord('A')
                base=ord('A') if c.isupper() else ord('a')
                r.append(chr((ord(c)-base-shift)%26+base))
                ki+=1
            else: r.append(c)
        return "".join(r)
    def _word_score(self, text):
        words = re.findall(r'[A-Z]{2,}', text.upper())
        if not words:
            return 0.0
        hits = sum(1 for w in words if w in EN_WORDS)
        return hits / len(words)
    def _make_scores(self, winner, conf):
        other = round((100-conf)/(len(CIPHER_LABELS)-1), 2)
        scores = {l: other for l in CIPHER_LABELS}
        scores[winner] = round(conf, 2)
        return self._normalize(scores)

    def _normalize(self, scores):
        total = sum(scores.values())
        if total <= 0: return scores
        return {k: round(v/total*100, 2) for k,v in scores.items()}

    def _result(self, verdict, confidence, scores):
        candidates = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        level = "high" if confidence >= 70 else ("medium" if confidence >= 45 else "low")
        return {
            "verdict"         : verdict,
            "confidence"      : round(confidence, 1),
            "confidence_level": level,
            "candidates"      : candidates,
            "description"     : DESCRIPTIONS.get(verdict,"Unknown cipher pattern."),
        }

    def save(self):
        MODEL_PATH.parent.mkdir(exist_ok=True)
        with open(MODEL_PATH,"wb") as fh:
            pickle.dump({"pipeline":self.pipeline,"encoder":self.encoder}, fh)
        print(f"    Model saved -> {MODEL_PATH}")

    def load(self):
        with open(MODEL_PATH,"rb") as fh:
            data=pickle.load(fh)
        self.pipeline=data["pipeline"]
        self.encoder=data["encoder"]
