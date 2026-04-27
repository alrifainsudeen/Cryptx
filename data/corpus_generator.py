import random
import string
import base64
import re
from itertools import cycle

SENTENCES = [
    "The quick brown fox jumps over the lazy dog near the riverside",
    "Forensic analysts discovered encrypted communication in the network traffic",
    "The secret message was hidden inside an ordinary looking document",
    "Scientists have made a breakthrough discovery in quantum computing",
    "The president signed the new cybersecurity bill into law today",
    "Investigators found suspicious files on the suspect hard drive",
    "The algorithm efficiently processes large datasets in real time",
    "She carefully examined the evidence collected at the crime scene",
    "The encryption key was stored in an insecure location on the server",
    "He decoded the message using a frequency analysis technique",
    "The intelligence agency intercepted a series of encoded transmissions",
    "Modern cryptography relies on mathematical problems that are hard to solve",
    "The detective noticed unusual patterns in the financial transactions",
    "Information security is essential for protecting sensitive data",
    "The analyst used statistical methods to identify the cipher type",
    "Ancient civilizations used simple substitution ciphers for secret communication",
    "The network packet contained encrypted payload data",
    "Binary data can represent any type of information in digital systems",
    "The Vigenere cipher was once considered unbreakable by cryptanalysts",
    "Caesar used a simple shift cipher to send military orders",
    "Public key cryptography revolutionized secure communication on the internet",
    "The hash function produces a fixed length output from any input",
    "Steganography hides messages inside ordinary looking files or images",
    "The random number generator is critical for cryptographic security",
    "Buffer overflow vulnerabilities can lead to arbitrary code execution",
    "She walked into the room and sat down at the wooden table",
    "The sun was setting over the mountains when they arrived at camp",
    "Every morning the dog would bark at the mailman without fail",
    "He opened the old book and began reading from the first chapter",
    "The children played in the park until it was time for dinner",
]

class CorpusGenerator:
    def __init__(self, samples_per_class: int = 800):
        self.n = samples_per_class
        self.rng = random.Random(42)

    def generate(self):
        texts, labels = [], []
        generators = {
            "Base64"              : self._gen_base64,
            "Hex Encoding"        : self._gen_hex,
            "Caesar Cipher"       : self._gen_caesar,
            "Vigenere Cipher"     : self._gen_vigenere,
            "ROT13"               : self._gen_rot13,
            "Atbash"              : self._gen_atbash,
            "Morse Code"          : self._gen_morse,
            "Binary Encoding"     : self._gen_binary,
            "Plaintext (English)" : self._gen_plaintext,
            "Random / Mixed Noise": self._gen_random,
            "Transposition Cipher": self._gen_transposition,
        }
        for label, fn in generators.items():
            for _ in range(self.n):
                texts.append(fn())
                labels.append(label)
        return texts, labels

    def _sentence(self):
        n = self.rng.randint(1, 3)
        return " ".join(self.rng.choices(SENTENCES, k=n))

    def _words(self, n=None):
        n = n or self.rng.randint(4, 14)
        pool = " ".join(SENTENCES).split()
        return " ".join(self.rng.choices(pool, k=n))

    def _gen_plaintext(self):
        return self._sentence()

    def _gen_base64(self):
        encoded = base64.b64encode(self._sentence().encode()).decode()
        if self.rng.random() > 0.65:
            encoded = "\n".join(encoded[i:i+76] for i in range(0, len(encoded), 76))
        return encoded

    def _gen_hex(self):
        h = self._sentence().encode().hex()
        if self.rng.random() > 0.45: h = h.upper()
        if self.rng.random() > 0.55: h = " ".join(h[i:i+2] for i in range(0, len(h), 2))
        return h

    def _gen_caesar(self):
        shift = self.rng.randint(1, 25)
        return self._caesar_enc(self._sentence(), shift)

    def _caesar_enc(self, text, shift):
        r=[]
        for c in text:
            if c.isalpha():
                base=ord('A') if c.isupper() else ord('a')
                r.append(chr((ord(c)-base+shift)%26+base))
            else: r.append(c)
        return "".join(r)

    def _gen_vigenere(self):
        key = self.rng.choice(["SECRET","CIPHER","CRYPTO","KEY","FORENSIC","PYTHON","SIGNAL",
                                "LEMON","DELTA","OMEGA","ALPHA","STORM","EAGLE","MAGIC"])
        return self._vigenere_enc(self._sentence(), key)

    def _vigenere_enc(self, text, key):
        r,ki=[],0
        for c in text:
            if c.isalpha():
                shift=ord(key[ki%len(key)].upper())-ord('A')
                base=ord('A') if c.isupper() else ord('a')
                r.append(chr((ord(c)-base+shift)%26+base))
                ki+=1
            else: r.append(c)
        return "".join(r)

    def _gen_rot13(self):
        return self._sentence().translate(str.maketrans(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
            "NOPQRSTUVWXYZABCDEFGHIJKLMnopqrstuvwxyzabcdefghijklm"))

    def _gen_atbash(self):
        r=[]
        for c in self._sentence():
            if c.isupper(): r.append(chr(ord('Z')-(ord(c)-ord('A'))))
            elif c.islower(): r.append(chr(ord('z')-(ord(c)-ord('a'))))
            else: r.append(c)
        return "".join(r)

    MORSE_TABLE = {
        'A':'.-','B':'-...','C':'-.-.','D':'-..','E':'.','F':'..-.','G':'--.','H':'....',
        'I':'..','J':'.---','K':'-.-','L':'.-..','M':'--','N':'-.','O':'---','P':'.--.','Q':'--.-',
        'R':'.-.','S':'...','T':'-','U':'..-','V':'...-','W':'.--','X':'-..-','Y':'-.--','Z':'--..',
        '0':'-----','1':'.----','2':'..---','3':'...--','4':'....-','5':'.....','6':'-....','7':'--...',
        '8':'---..','9':'----.',' ':'/'
    }

    def _gen_morse(self):
        parts=[]
        for c in self._words(self.rng.randint(4,12)).upper():
            if c in self.MORSE_TABLE: parts.append(self.MORSE_TABLE[c])
        return " ".join(parts)

    def _gen_binary(self):
        return " ".join(format(ord(c),'08b') for c in self._words(self.rng.randint(4,10)))

    def _gen_random(self):

        mode = self.rng.randint(0, 3)
        if mode == 0:

            chars = string.ascii_letters + string.digits + string.punctuation
            return "".join(self.rng.choices(chars, k=self.rng.randint(14,50)))
        elif mode == 1:

            chars = string.ascii_letters + string.digits + "!@#$%^&*_+-"
            return "".join(self.rng.choices(chars, k=self.rng.randint(24,48)))
        elif mode == 2:

            chars = [chr(i) for i in range(33, 127)]
            return "".join(self.rng.choices(chars, k=self.rng.randint(20,55)))
        else:

            chars = string.ascii_letters + string.digits + "_-."
            return "".join(self.rng.choices(chars, k=self.rng.randint(20,40)))

    def _gen_transposition(self):

        if self.rng.random() < 0.5:
            return self._columnar(self._sentence())
        else:
            return self._railfence(self._sentence())

    def _columnar(self, text):
        letters = re.sub(r'[^A-Za-z]', '', text).upper()
        if len(letters) < 8: letters += "XPADDING"
        ncols = self.rng.randint(3, 8)
        pad = (ncols - len(letters) % ncols) % ncols
        padded = letters + "X" * pad
        nrows = len(padded) // ncols
        grid = [padded[i*ncols:(i+1)*ncols] for i in range(nrows)]
        order = list(range(ncols)); self.rng.shuffle(order)
        result = "".join("".join(row[c] for row in grid) for c in order)
        return " ".join(result[i:i+5] for i in range(0, len(result), 5))

    def _railfence(self, text):
        letters = re.sub(r'[^A-Za-z]', '', text).upper()
        if len(letters) < 8: letters += "XPADDING"
        rails = self.rng.randint(2, 5)
        fence = [[] for _ in range(rails)]
        rail, direction = 0, 1
        for c in letters:
            fence[rail].append(c)
            if rail == 0: direction = 1
            elif rail == rails-1: direction = -1
            rail += direction
        encoded = "".join("".join(r) for r in fence)
        return " ".join(encoded[i:i+5] for i in range(0, len(encoded), 5))
