from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

from paisa_parse import amount_to_words_en_in, parse_amount

URGENCY_SYSTEM_HINT = (
    "The caller is in a hurry. Keep your reply brief, direct, and brisk: "
    "no filler, no apologies, no long explanations—give only the essential answer."
)

_NEGATION_GUARD_RE = re.compile(
    r"\b("
    r"not in a rush|not in a hurry|no hurry|no rush|"
    r"not driving|take your time|don't rush|do not rush"
    r")\b",
    re.IGNORECASE,
)

_RELAXATION_RESET_RE = re.compile(
    r"\b("
    r"not in a rush|not in a hurry|no hurry|no rush|not driving|"
    r"take your time|don't rush|do not rush|parked|"
    r"full details|full policy|explain everything|walk me through|tell me everything"
    r")\b",
    re.IGNORECASE,
)

_TAG_RE = re.compile(r"\[(pause:\d+ms|pace:(?:slow|normal|fast))\]", re.IGNORECASE)
_UNCLOSED_TAG_RE = re.compile(r"\[(?:pause|pace)[^\]]*$", re.IGNORECASE)

_CURRENCY_RE = re.compile(
    r"(?:₹|Rs\.?|INR)\s*(?:\d[\d,]*(?:\.\d{1,2})?)(?:/-)?",
    re.IGNORECASE,
)

_ORDINAL_OR_UNIT_RE = re.compile(r"^\d+(?:st|nd|rd|th|am|pm|k|m|cr|lakh|lakhs|crore|crores)$", re.IGNORECASE)
_NON_ID_PATTERNS = re.compile(
    r"^(?:"
    r"\d{1,2}-(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*(?:-\d{2,4})?|"
    r"fy\d{2,4}|q[1-4](?:-\d{2,4})?|24x7|"
    r"[a-z]{4,}-\d{1,2}[a-z]?"
    r")$",
    re.IGNORECASE,
)

_ONES = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]

_TENS = [
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
]


@dataclass(frozen=True)
class DeliveryProfile:
    """Turn-level speech delivery configuration (Layer 1, provider-agnostic)."""

    mode: str = "normal"
    speed: float = 1.0
    suppress_pauses: bool = False
    tone: str = "neutral"


@dataclass(frozen=True)
class AdaptedProsody:
    """Provider-specific prosody payload produced by Layer 2 adapters."""

    text: str
    speed: float | None = None
    stability: float | None = None
    style: float | None = None
    volume: float | None = None
    ssml_style: str | None = None
    instructions: str | None = None
    native_pauses_handled: bool = False


@dataclass
class ProsodySegment:
    """A speakable unit emitted by StreamingProsodyProcessor."""

    spoken_text: str
    transcript_text: str
    speed: float = 1.0
    pause_before_ms: int = 0
    pause_after_ms: int = 0
    mode: str = "normal"


@dataclass(frozen=True)
class IntentResult:
    """Output of the caller delivery intent classifier."""

    mode: str
    confidence: float
    profile: DeliveryProfile


_BRISK_PROTOTYPES = (
    "i am driving make it quick",
    "i'm driving right now keep it short",
    "i only have 30 seconds",
    "only have a minute give me the bottom line",
    "about to enter a meeting keep it brief",
    "i am in a rush please hurry",
    "running late tell me fast",
    "skip the intro just give me the amount",
    "short version please no time",
    "boarding a flight be quick",
    "abhi driving kar raha hoon jaldi batao",
    "meeting mein hoon short mein batao",
    "time kam hai jaldi bolo",
)

_NORMAL_PROTOTYPES = (
    "hi there how are you",
    "what is my refund status",
    "can you walk me through the full policy details",
    "tell me everything about my loan repayment options",
    "i am not in a rush take your time",
    "no hurry at all please explain everything clearly",
    "i am parked now go ahead",
    "not driving anymore tell me the full details",
    "please check my booking and share all the details",
    "haan ji bill mila hai samjha dijiye",
)


class DeliveryIntentClassifier:
    """Fast (<1ms) word+char n-gram cosine+prototype classifier for caller delivery intent."""

    def __init__(self, threshold: float = 0.54, margin: float = 0.03):
        self.threshold = threshold
        self.margin = margin
        self._idf: dict[str, float] = {}
        self._brisk_vecs: list[dict[str, float]] = []
        self._normal_vecs: list[dict[str, float]] = []
        self._brisk_centroid: dict[str, float] = {}
        self._normal_centroid: dict[str, float] = {}
        self._fit()

    @staticmethod
    def _extract_features(text: str) -> Counter:
        cleaned = re.sub(r"[^a-z0-9\s]", " ", text.lower())
        words = [w for w in cleaned.split() if w]
        feats: Counter = Counter()
        for w in words:
            feats[f"w:{w}"] += 1.0
            padded = f"<{w}>"
            for n in (3, 4, 5):
                if len(padded) >= n:
                    for i in range(len(padded) - n + 1):
                        feats[f"c:{padded[i : i + n]}"] += 0.5
        for i in range(len(words) - 1):
            feats[f"bg:{words[i]}_{words[i + 1]}"] += 1.5
        return feats

    @staticmethod
    def _normalize(vec: dict[str, float]) -> dict[str, float]:
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm <= 0.0:
            return {}
        return {k: v / norm for k, v in vec.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        if len(a) > len(b):
            a, b = b, a
        return sum(v * b.get(k, 0.0) for k, v in a.items())

    def _vectorize(self, text: str) -> dict[str, float]:
        raw = self._extract_features(text)
        weighted = {k: cnt * self._idf.get(k, 1.0) for k, cnt in raw.items()}
        return self._normalize(weighted)

    def _fit(self) -> None:
        all_docs = list(_BRISK_PROTOTYPES) + list(_NORMAL_PROTOTYPES)
        df: Counter = Counter()
        for doc in all_docs:
            for feat in self._extract_features(doc).keys():
                df[feat] += 1
        n_docs = len(all_docs)
        self._idf = {k: math.log((n_docs + 1) / (cnt + 1)) + 1.0 for k, cnt in df.items()}

        self._brisk_vecs = [self._vectorize(d) for d in _BRISK_PROTOTYPES]
        self._normal_vecs = [self._vectorize(d) for d in _NORMAL_PROTOTYPES]

        def _centroid(vecs: list[dict[str, float]]) -> dict[str, float]:
            acc: Counter = Counter()
            for v in vecs:
                for k, val in v.items():
                    acc[k] += val
            return self._normalize(dict(acc))

        self._brisk_centroid = _centroid(self._brisk_vecs)
        self._normal_centroid = _centroid(self._normal_vecs)

    def classify(self, text: str) -> IntentResult:
        if not text or not text.strip():
            return IntentResult(mode="normal", confidence=1.0, profile=DeliveryProfile())

        if _NEGATION_GUARD_RE.search(text):
            return IntentResult(mode="normal", confidence=0.95, profile=DeliveryProfile())

        vec = self._vectorize(text)
        brisk_max = max((self._cosine(vec, p) for p in self._brisk_vecs), default=0.0)
        normal_max = max((self._cosine(vec, p) for p in self._normal_vecs), default=0.0)
        brisk_score = 0.55 * self._cosine(vec, self._brisk_centroid) + 0.45 * brisk_max
        normal_score = 0.55 * self._cosine(vec, self._normal_centroid) + 0.45 * normal_max

        # Calibrated softmax-like confidence over score margin
        delta = brisk_score - normal_score
        confidence = 1.0 / (1.0 + math.exp(-8.0 * delta))

        if delta > self.margin and confidence >= self.threshold:
            return IntentResult(
                mode="brisk",
                confidence=round(confidence, 4),
                profile=DeliveryProfile(mode="brisk", speed=1.14, suppress_pauses=True, tone="brisk"),
            )
        return IntentResult(
            mode="normal",
            confidence=round(1.0 - confidence, 4),
            profile=DeliveryProfile(),
        )


DEFAULT_INTENT_CLASSIFIER = DeliveryIntentClassifier()


def classify_caller_delivery_mode(
    messages: list[dict],
    classifier: DeliveryIntentClassifier | None = None,
    sticky_turns: int = 3,
) -> IntentResult:
    """Classify caller delivery intent with sticky urgency carry-over and explicit relaxation reset."""
    if not messages:
        return IntentResult(mode="normal", confidence=1.0, profile=DeliveryProfile())

    user_texts = [
        msg["content"]
        for msg in messages
        if isinstance(msg, dict) and msg.get("role") == "user" and isinstance(msg.get("content"), str)
    ]
    if not user_texts:
        return IntentResult(mode="normal", confidence=1.0, profile=DeliveryProfile())

    clf = classifier or DEFAULT_INTENT_CLASSIFIER
    latest_text = user_texts[-1]
    latest_res = clf.classify(latest_text)
    if latest_res.mode == "brisk":
        return latest_res
    if _RELAXATION_RESET_RE.search(latest_text):
        return latest_res

    # Carry brisk mode across up to `sticky_turns` neutral follow-up turns unless relaxed
    prior_window = user_texts[:-1][-sticky_turns:] if sticky_turns > 0 else []
    for prev_text in reversed(prior_window):
        if _RELAXATION_RESET_RE.search(prev_text):
            break
        prev_res = clf.classify(prev_text)
        if prev_res.mode == "brisk":
            return prev_res

    return latest_res


def detect_caller_delivery_mode(
    messages: list[dict],
    classifier: DeliveryIntentClassifier | None = None,
) -> DeliveryProfile:
    """Inspect the latest user utterance via DeliveryIntentClassifier and return a turn-scoped DeliveryProfile."""
    return classify_caller_delivery_mode(messages, classifier=classifier).profile


def _two_digits_to_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    if ones == 0:
        return _TENS[tens]
    return f"{_TENS[tens]}-{_ONES[ones]}"


def _three_digits_to_words(n: int) -> str:
    hundreds, rem = divmod(n, 100)
    parts = []
    if hundreds:
        parts.append(f"{_ONES[hundreds]} hundred")
    if rem:
        parts.append(_two_digits_to_words(rem))
    return " ".join(parts) if parts else "zero"


def indian_number_to_words(n: int) -> str:
    """Convert a non-negative integer into English words using the Indian numbering system."""
    if n < 0:
        return f"minus {indian_number_to_words(-n)}"
    if n == 0:
        return "zero"

    parts: list[str] = []
    crores, rem = divmod(n, 10_000_000)
    if crores:
        parts.append(f"{indian_number_to_words(crores)} crore")

    lakhs, rem = divmod(rem, 100_000)
    if lakhs:
        parts.append(f"{_two_digits_to_words(lakhs)} lakh")

    thousands, rem = divmod(rem, 1_000)
    if thousands:
        parts.append(f"{_two_digits_to_words(thousands)} thousand")

    if rem:
        parts.append(_three_digits_to_words(rem))

    return " ".join(parts)


def indian_amount_to_words(raw: str, phrase_commas: bool = False) -> str:
    """Convert an Indian currency string (e.g. '₹1,24,500.50', 'Rs. 8,500/-') to spoken words via paisa-parse."""
    normalized_raw = re.sub(r"/-$", "", raw.strip())
    entities = parse_amount(normalized_raw)
    if entities:
        words = amount_to_words_en_in(entities[0].value)
        if phrase_commas:
            # Add light breathing commas after Indian place-value groups when followed by more words
            words = re.sub(r"\b(crore|lakh|thousand)\s+(?!rupees?\b|paise?\b|and\b)", r"\1, ", words)
        return words

    cleaned = re.sub(r"^(?:₹|Rs\.?|INR)\s*", "", normalized_raw, flags=re.IGNORECASE).replace(",", "")
    if not cleaned:
        return raw

    if "." in cleaned:
        rupee_str, paisa_str = cleaned.split(".", 1)
        rupee_val = int(rupee_str) if rupee_str else 0
        paisa_val = int(paisa_str[:2].ljust(2, "0")) if paisa_str else 0
    else:
        rupee_val = int(cleaned)
        paisa_val = 0

    if rupee_val == 0 and paisa_val > 0:
        paisa_unit = "paisa" if paisa_val == 1 else "paise"
        return f"{indian_number_to_words(paisa_val)} {paisa_unit}"

    rupee_unit = "rupee" if rupee_val == 1 else "rupees"
    rupee_words = f"{indian_number_to_words(rupee_val)} {rupee_unit}"

    if paisa_val > 0:
        paisa_unit = "paisa" if paisa_val == 1 else "paise"
        return f"{rupee_words} and {indian_number_to_words(paisa_val)} {paisa_unit}"

    return rupee_words


def is_booking_id(token: str) -> bool:
    """Return True if token looks like an alphanumeric booking/reference ID (e.g. AB492K, BK-4928-K7)."""
    if not token or len(token) < 4:
        return False
    if _ORDINAL_OR_UNIT_RE.match(token) or _NON_ID_PATTERNS.match(token):
        return False
    if not re.fullmatch(r"[A-Za-z0-9-]+", token):
        return False
    compact = token.replace("-", "")
    if len(compact) < 4:
        return False
    has_letter = any(c.isalpha() for c in compact)
    has_digit = any(c.isdigit() for c in compact)
    if not (has_letter and has_digit):
        return False
    # Require uppercase letter or hyphenation so lowercase prose like "covid19" isn't over-chunked
    return "-" in token or any(c.isupper() for c in compact)


def _split_id_transcript(token: str, groups: list[str]) -> list[str]:
    """Distribute raw ID characters (including hyphens) across spoken groups for accurate mid-ID interruptions."""
    group_sizes = [len(re.sub(r"[^A-Za-z0-9]", "", g)) for g in groups]
    parts: list[str] = []
    idx = 0
    for g_idx, needed in enumerate(group_sizes):
        buf: list[str] = []
        alnum_count = 0
        while idx < len(token) and alnum_count < needed:
            ch = token[idx]
            buf.append(ch)
            if ch != "-":
                alnum_count += 1
            idx += 1
        # Attach any trailing hyphen directly to the current group so nothing is dropped
        while g_idx == len(group_sizes) - 1 and idx < len(token):
            buf.append(token[idx])
            idx += 1
        parts.append("".join(buf))
    return parts


_SPOKEN_ACRONYMS_RE = re.compile(r"\b(EMI|UPI|OTP|KYC|PNR|IFSC)\b")


def _normalize_acronyms_for_speech(text: str) -> str:
    """Spell Indian fintech acronyms with periods (e.g. 'EMI' -> 'E.M.I.') so TTS never says 'ami'."""
    return _SPOKEN_ACRONYMS_RE.sub(lambda m: ".".join(m.group(1)) + ".", text)


def format_booking_id_groups(token: str) -> list[str]:
    """Split an ID into short 2-3 char comma-separated groups (e.g. 'A, B, 4', '9, 2, K').

    Uses commas instead of hyphens so TTS never reads '9-2' as 'nine to two' (extra '2')
    and never reads standalone 'A' as 'uh'.
    """
    compact = token.replace("-", "").upper()
    if len(compact) <= 3:
        return [", ".join(compact)]
    if len(compact) == 4:
        return [", ".join(compact[:2]), ", ".join(compact[2:])]

    groups: list[str] = []
    i = 0
    while i < len(compact):
        remaining = len(compact) - i
        if remaining == 4:
            groups.append(", ".join(compact[i : i + 2]))
            groups.append(", ".join(compact[i + 2 : i + 4]))
            break
        size = 3 if remaining >= 3 else remaining
        groups.append(", ".join(compact[i : i + size]))
        i += size
    return groups


def strip_prosody_markup(text: str) -> str:
    """Remove any inline prosody tags (including unclosed trailing tags) for clean transcripts/history."""
    if not text:
        return ""
    cleaned = _TAG_RE.sub("", text)
    cleaned = _UNCLOSED_TAG_RE.sub("", cleaned)
    return re.sub(r" {2,}", " ", cleaned).strip()


def generate_silence_pcm(duration_ms: int, sample_rate: int = 8000, audio_format: str = "pcm") -> bytes:
    """Generate deterministic silence audio bytes for real pause injection."""
    if duration_ms <= 0:
        return b""
    num_samples = max(1, int(round(sample_rate * (duration_ms / 1000.0))))
    fmt = (audio_format or "pcm").lower()
    if fmt in ("ulaw", "mulaw", "mu-law"):
        # ITU-T G.711 mu-law silence byte is 0xFF
        return b"\xff" * num_samples
    # Linear PCM 16-bit signed little-endian: 2 zero bytes per sample
    return b"\x00\x00" * num_samples


def render_ssml_text(segments: list[ProsodySegment]) -> str:
    """Render ProsodySegments into one continuous SSML-tagged string with native <break> pauses."""
    parts: list[str] = []
    for seg in segments:
        if seg.pause_before_ms > 0:
            sec = round(seg.pause_before_ms / 1000.0, 2)
            parts.append(f' <break time="{sec}s" /> ')
        if seg.spoken_text:
            parts.append(seg.spoken_text)
        if seg.pause_after_ms > 0:
            sec = round(seg.pause_after_ms / 1000.0, 2)
            parts.append(f' <break time="{sec}s" /> ')
    return re.sub(r" {2,}", " ", "".join(parts)).strip()


# ---------------------------------------------------------------------------
# Layer 2: Provider-Specific Prosody Adapters
# ---------------------------------------------------------------------------

_ELEVENLABS_V3_TONE_TAGS = {
    "brisk": "[briskly]",
    "empathetic": "[gently]",
    "cheerful": "[warmly]",
    "clear": "[clearly]",
}

_AZURE_SSML_STYLES = {
    "empathetic": "empathetic",
    "cheerful": "cheerful",
    "brisk": "customerservice",
}

_OPENAI_TONE_INSTRUCTIONS = {
    "brisk": "Speak briskly, crisply, and directly with no filler.",
    "empathetic": "Speak softly, calmly, and empathetically with unhurried pacing.",
    "cheerful": "Speak warmly with light, genuine energy.",
    "clear": "Speak clearly and steadily, articulating numbers and codes carefully.",
}


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def adapt_for_provider(
    provider: str,
    model: str | None,
    text: str,
    prosody: dict | None,
    default_speed: float = 1.0,
) -> AdaptedProsody:
    """Layer 2 adapter: map provider-agnostic Layer 1 `prosody` onto native TTS controls.

    Guarantees:
    - Provider-specific tags/SSML are injected ONLY at the synthesizer boundary, never in transcripts.
    - Unsupported providers receive clean text untouched and fall back to Layer 1 PCM silence.
    """
    if not prosody or not isinstance(prosody, dict):
        return AdaptedProsody(text=text, speed=default_speed, native_pauses_handled=False)

    prov = (provider or "").lower()
    mdl = (model or "").lower()
    raw_speed = prosody.get("speed")
    speed = float(raw_speed) if raw_speed is not None else float(default_speed)
    tone = (prosody.get("tone") or prosody.get("mode") or "neutral").lower()
    if tone == "normal":
        tone = "clear" if speed < 1.0 else "neutral"
    pause_before = int(prosody.get("pause_before_ms") or 0)
    pause_after = int(prosody.get("pause_after_ms") or 0)

    if prov == "elevenlabs":
        clamped_speed = _clamp(speed, 0.7, 1.2)
        if mdl.startswith("eleven_v3") or mdl.startswith("eleven_v4"):
            prefix_parts: list[str] = []
            if pause_before > 0:
                prefix_parts.append("[short pause]")
            tag = _ELEVENLABS_V3_TONE_TAGS.get(tone)
            if tag:
                prefix_parts.append(tag)
            out_text = f"{' '.join(prefix_parts)} {text}".strip() if prefix_parts else text
            if pause_after > 0:
                out_text = f"{out_text} [short pause]"
            return AdaptedProsody(text=out_text, speed=clamped_speed, native_pauses_handled=True)

        # eleven_turbo_v2_5 / v2 models: SSML <break> + voice_settings (stability/style/speed)
        out_text = text
        if pause_before > 0:
            out_text = f'<break time="{round(pause_before / 1000.0, 2)}s" /> {out_text}'
        if pause_after > 0:
            out_text = f'{out_text} <break time="{round(pause_after / 1000.0, 2)}s" />'
        stability = 0.70 if tone == "brisk" else (0.55 if tone in ("clear", "empathetic") else None)
        style = 0.20 if tone == "brisk" else (0.15 if tone == "cheerful" else None)
        return AdaptedProsody(
            text=out_text,
            speed=clamped_speed,
            stability=stability,
            style=style,
            native_pauses_handled=True,
        )

    if prov in ("azure", "azuretts"):
        clamped_speed = _clamp(speed, 0.5, 2.0)
        return AdaptedProsody(
            text=text,
            speed=clamped_speed,
            ssml_style=_AZURE_SSML_STYLES.get(tone),
            native_pauses_handled=True,
        )

    if prov == "cartesia":
        clamped_speed = _clamp(speed, 0.5, 2.0)
        volume = 0.90 if ("sonic-3" in mdl and tone == "empathetic") else None
        return AdaptedProsody(
            text=text,
            speed=clamped_speed,
            volume=volume,
            native_pauses_handled=False,
        )

    if prov == "openai":
        clamped_speed = _clamp(speed, 0.25, 4.0)
        instructions = _OPENAI_TONE_INSTRUCTIONS.get(tone) if "gpt-4o-mini-tts" in mdl else None
        return AdaptedProsody(
            text=text,
            speed=clamped_speed,
            instructions=instructions,
            native_pauses_handled=False,
        )

    if prov == "sarvam":
        lo, hi = (0.5, 2.0) if "v3" in mdl else (0.3, 3.0)
        return AdaptedProsody(
            text=text,
            speed=_clamp(speed, lo, hi),
            native_pauses_handled=False,
        )

    return AdaptedProsody(text=text, speed=speed, native_pauses_handled=False)


class StreamingProsodyProcessor:
    """Stream-safe prosody parser and structured readout normalizer.

    Guarantees:
    - Zero first-word latency for ordinary text: words flush as soon as a boundary is seen.
    - Arbitrary chunk-split invariance for inline tags, Indian currency amounts, and booking IDs.
    - Clean separation between TTS spoken text and transcript/history text.
    """

    def __init__(self, profile: DeliveryProfile | None = None):
        self.profile = profile or DeliveryProfile()
        self._buffer = ""
        self._current_speed = self.profile.speed
        self._pending_pause_ms = 0
        self._transcript_parts: list[str] = []

    @property
    def clean_transcript(self) -> str:
        raw = "".join(self._transcript_parts)
        return re.sub(r" {2,}", " ", raw).strip()

    def _effective_pause(self, pause_ms: int) -> int:
        if self.profile.suppress_pauses:
            return 0
        return max(0, pause_ms)

    def _hold_boundary(self, buf: str) -> int:
        """Return index in `buf` where an incomplete tag, currency, or ID token starts (or len(buf))."""
        # 1. Potential unclosed inline tag '['
        last_open = buf.rfind("[")
        if last_open != -1 and "]" not in buf[last_open:]:
            return last_open

        # 2. Trailing potential currency or alphanumeric token without a delimiter yet
        # Find the start of the last whitespace-delimited token
        m = re.search(r"\S+$", buf)
        if not m:
            return len(buf)
        tail = m.group(0)
        start = m.start()

        # Currency prefixes that might be split before digits (e.g. "₹", "Rs", "Rs.", "INR")
        if re.fullmatch(r"(?:₹|R|Rs\.?|I|IN|INR)", tail, re.IGNORECASE):
            return start

        # Currency + partial digits/commas/decimal (e.g. "₹1,24,500." or "Rs. 8,")
        # Also check if preceding token was Rs/Rs./INR/₹ + space + digits
        prev_currency = re.search(r"(?:₹|Rs\.?|INR)\s+\S*$", buf, re.IGNORECASE)
        if prev_currency:
            return prev_currency.start()

        if re.match(r"^(?:₹|Rs\.?|INR)", tail, re.IGNORECASE):
            return start

        # Potential booking ID or trailing punctuation-less alphanumeric token
        if re.fullmatch(r"[A-Za-z0-9-]+", tail):
            return start

        # Token ending in trailing sentence punctuation might still have decimal continuation? No,
        # e.g. "1,24,500." could be end of sentence OR followed by "50", so hold if preceded by currency.
        return len(buf)

    def _emit_text_segment(self, spoken: str, transcript: str, speed: float | None = None,
                           pause_before_ms: int = 0, pause_after_ms: int = 0) -> ProsodySegment:
        has_speech = bool(spoken and spoken.strip())
        if has_speech:
            before = self._effective_pause(self._pending_pause_ms + pause_before_ms)
            self._pending_pause_ms = 0
        else:
            before = self._effective_pause(pause_before_ms)
        after = self._effective_pause(pause_after_ms)
        seg_speed = self.profile.speed if self.profile.suppress_pauses else (speed if speed is not None else self._current_speed)
        if transcript:
            self._transcript_parts.append(transcript)
        return ProsodySegment(
            spoken_text=spoken,
            transcript_text=transcript,
            speed=seg_speed,
            pause_before_ms=before,
            pause_after_ms=after,
            mode=self.profile.mode,
        )

    def _process_complete_text(self, text: str) -> list[ProsodySegment]:
        segments: list[ProsodySegment] = []
        pos = 0

        # Tokenize by inline tags first
        for tag_match in _TAG_RE.finditer(text):
            if tag_match.start() > pos:
                segments.extend(self._process_plain_text(text[pos : tag_match.start()]))
            directive = tag_match.group(1).lower()
            if directive.startswith("pause:"):
                ms = int(directive[len("pause:") : -2])
                self._pending_pause_ms += ms
            elif directive.startswith("pace:"):
                pace = directive[len("pace:") :]
                if pace == "slow":
                    self._current_speed = 0.94
                elif pace == "fast":
                    self._current_speed = 1.14
                else:
                    self._current_speed = 1.0
            pos = tag_match.end()

        if pos < len(text):
            segments.extend(self._process_plain_text(text[pos:]))

        return segments

    def _process_plain_text(self, text: str) -> list[ProsodySegment]:
        if not text:
            return []

        segments: list[ProsodySegment] = []
        # Find currency matches and booking IDs in order
        pos = 0
        # Combine currency regex with word-boundary booking ID detection
        # First pass: split around currency expressions
        for cm in _CURRENCY_RE.finditer(text):
            if cm.start() > pos:
                segments.extend(self._process_ids_in_text(text[pos : cm.start()]))
            raw_currency = cm.group(0)
            spoken_currency = indian_amount_to_words(raw_currency, phrase_commas=not self.profile.suppress_pauses)
            segments.append(
                self._emit_text_segment(
                    spoken=spoken_currency,
                    transcript=raw_currency,
                    speed=0.94 if not self.profile.suppress_pauses else self.profile.speed,
                    pause_before_ms=0,
                    pause_after_ms=0,
                )
            )
            pos = cm.end()

        if pos < len(text):
            segments.extend(self._process_ids_in_text(text[pos:]))

        return segments

    def _process_ids_in_text(self, text: str) -> list[ProsodySegment]:
        if not text:
            return []

        segments: list[ProsodySegment] = []
        pos = 0
        # Match candidate alphanumeric tokens (with optional internal hyphens)
        for tm in re.finditer(r"(?<![A-Za-z0-9-])[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*(?![A-Za-z0-9-])", text):
            token = tm.group(0)
            if not is_booking_id(token):
                continue
            if tm.start() > pos:
                plain = text[pos : tm.start()]
                if plain:
                    segments.append(
                        self._emit_text_segment(spoken=_normalize_acronyms_for_speech(plain), transcript=plain)
                    )

            groups = format_booking_id_groups(token)
            transcript_parts = _split_id_transcript(token, groups)
            for idx, (grp, t_part) in enumerate(zip(groups, transcript_parts)):
                is_first = idx == 0
                if self.profile.suppress_pauses:
                    # Even in brisk mode, keep ID codes intelligible with a tight 180ms group beat at 1.0x
                    self._transcript_parts.append(t_part)
                    segments.append(
                        ProsodySegment(
                            spoken_text=grp,
                            transcript_text=t_part,
                            speed=1.0,
                            pause_before_ms=0 if is_first else 180,
                            pause_after_ms=0,
                            mode=self.profile.mode,
                        )
                    )
                else:
                    segments.append(
                        self._emit_text_segment(
                            spoken=grp,
                            transcript=t_part,
                            speed=0.94,
                            pause_before_ms=0 if is_first else 300,
                            pause_after_ms=0,
                        )
                    )
            pos = tm.end()

        if pos < len(text):
            tail = text[pos:]
            if tail:
                segments.append(
                    self._emit_text_segment(spoken=_normalize_acronyms_for_speech(tail), transcript=tail)
                )

        return segments

    @staticmethod
    def _coalesce_segments(segments: list[ProsodySegment]) -> list[ProsodySegment]:
        """Merge adjacent plain-prose segments with identical speed/mode and no intervening pauses."""
        if len(segments) <= 1:
            return segments
        merged: list[ProsodySegment] = [segments[0]]
        for curr in segments[1:]:
            prev = merged[-1]
            if (
                prev.speed == curr.speed
                and prev.mode == curr.mode
                and prev.pause_after_ms == 0
                and curr.pause_before_ms == 0
            ):
                merged[-1] = ProsodySegment(
                    spoken_text=prev.spoken_text + curr.spoken_text,
                    transcript_text=prev.transcript_text + curr.transcript_text,
                    speed=prev.speed,
                    pause_before_ms=prev.pause_before_ms,
                    pause_after_ms=curr.pause_after_ms,
                    mode=prev.mode,
                )
            else:
                merged.append(curr)
        return merged

    def feed(self, chunk: str, end_of_stream: bool = False) -> list[ProsodySegment]:
        """Feed a streaming LLM text chunk and return ready ProsodySegments."""
        if chunk:
            self._buffer += chunk

        if not self._buffer:
            return []

        if end_of_stream:
            # Strip any malformed/unclosed trailing prosody tag so raw markup is never spoken
            ready = _UNCLOSED_TAG_RE.sub("", self._buffer)
            self._buffer = ""
            return self._coalesce_segments(self._process_complete_text(ready))

        split_idx = self._hold_boundary(self._buffer)
        if split_idx == 0:
            return []

        ready = self._buffer[:split_idx]
        self._buffer = self._buffer[split_idx:]
        return self._coalesce_segments(self._process_complete_text(ready))
