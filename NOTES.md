# Natural-Sounding Bolna Voice Agents — Engineering Notes

## 1. Moments Picked & Why
I chose two contrasting moments that test opposite ends of prosodic control inside Bolna's real call pipeline:

1. **Caller-Driven Urgency (`"I'm driving, make it quick."`)**
   - **Why**: Today a Bolna agent replies at the same 1.0x pace with polite filler even when the caller explicitly asks for speed.
   - **Behavior**: Detects urgency cues on the latest user turn via `DeliveryIntentClassifier`, injects a turn-scoped system hint (not saved to history) so the LLM drops filler, speeds TTS up to `1.14x` (with firmer `stability=0.70, style=0.20`), and suppresses artificial pauses. Resets back to `1.0x` on the next normal turn.
2. **Agent-Driven Structured Readout (`₹1,24,500` / `₹1,24,500.50` + Booking ID `AB492K`)**
   - **Why**: Financial amounts and alphanumeric IDs are where voice agents most often sound robotic or get misheard—reading `₹1,24,500` flatly or rushing `AB492K` forces callers to ask *"what?"*.
   - **Behavior**: Currency expressions are parsed deterministically via `paisa-parse` into Indian English with natural place-value phrasing commas (`"one lakh, twenty four thousand, five hundred rupees"`) inline at `0.94x`. Alphanumeric IDs are hyphenated for crisp letter pronunciation (`"A-B-4"` → `300ms` native `<break>` → `"9-2-K"`, avoiding TTS reading `"A"` as `"uh"`) inside a single continuous TTS generation.

Normal turns emit zero prosody overrides and pass through unchanged.

---

## 2. How It Works: Two-Layer Architecture in the Real Call Pipeline

### Layer 1 — Provider-Agnostic Prosody Core (`bolna/helpers/prosody.py` + `bolna/agent_manager/task_manager.py`)
- **`DeliveryIntentClassifier`**: sub-millisecond word+char n-gram cosine/prototype classifier with hard-negative negation guards (*"not in a rush"*, *"no hurry"*) and sticky carry-over across up to 3 neutral follow-up turns (resetting immediately when the caller relaxes, e.g., *"I'm parked now"* or *"full details"*).
- **`indian_amount_to_words()`**: uses my own PyPI library `paisa-parse` (`parse_amount` + `amount_to_words_en_in`) for Indian lakhs/crores + paise (including `Rs. 1,24,500/-` suffixes) with light place-value phrasing commas.
- **`StreamingProsodyProcessor`** in `TaskManager.__do_llm_generation_impl`:
  - **Zero first-word latency**: ordinary words flush as soon as a boundary arrives; only holds trailing tokens when a chunk ends inside an unclosed `[` tag, currency prefix (`₹`, `Rs`, `INR`), or alphanumeric ID (excluding false positives like `COVID-19`, `Section-80C`, `15-Aug`, `FY2025`, `24X7`).
  - **Dual stream & partial-ID interruption**: sends `spoken_text` + `prosody` metadata to TTS while distributing ID `transcript_text` per group (`"AB4"` / `"92K"`) so even a mid-ID interruption records only what the caller heard. In brisk mode, prose stays `1.14x` while ID codes keep a tight `180ms` beat at `1.0x`.
- **Interruption & Fallback Silence (`__enqueue_synthesized`)**: stamps clean `text_synthesized` so barge-in trims `ConversationHistory` to only what the caller heard, and injects PCM/mu-law silence (`text_synthesized=""`) only when `native_pauses_handled` is False.

### Layer 2 — Provider-Specific Prosody Adapters (`adapt_for_provider()` + `bolna/synthesizer/*.py`)
Translates Layer 1's `meta_info["prosody"]` into native TTS controls right at the synthesizer boundary (so provider tags/SSML never leak into transcripts, history, or fallback providers):
- **ElevenLabs**: `eleven_turbo_v2_5` uses SSML `<break>` + `speed`/`stability`/`style`; `eleven_v3`/`v4` uses inline `[briskly]`/`[gently]`/`[short pause]` tags.
- **Azure Speech**: SSML `<prosody rate="...">` + `<break>` + `<mstts:express-as style="...">`.
- **Cartesia**: per-chunk `generation_config` (`speed` + softer `volume` on Sonic-3 empathetic tone).
- **OpenAI**: per-request `speed` + natural-language `instructions` on `gpt-4o-mini-tts`.
- **Sarvam**: per-request `pace` clamped to `bulbul:v2`/`bulbul:v3` limits for Indian English & Hinglish.

---

## 3. What Didn't Work & What Changed (Audio Iteration v1 → v4)

| Version | Moment 2 After (vs Before) | What Happened | What We Changed |
| :--- | :--- | :--- | :--- |
| **v1** | 12.62s (vs 5.99s) | Robotic & sluggish: `0.84x`/`0.82x`, 8 fragmented 1-word calls, 1.1s dead silence | Coalesced adjacent prose (`_coalesce_segments`), dialed speeds to `0.92x`/`0.90x` |
| **v2** | 9.20s, **23% silence** | Measured WAVs: 6 separate HTTP calls stacked ~360ms lead/trail padding on top of PCM silence → 420–480ms dead gaps | Switched to single-clause synthesis + native ElevenLabs `<break>` (`native_pauses_handled=True`) |
| **v3** | 6.54s, **9% silence** | Smooth & 0ms digital cuts, but `"A B 4"` risked reading `"A"` as `"uh"` and large amounts ran together | Added Indian place-value commas (`"one lakh, twenty four thousand, five hundred rupees"`), hyphenated `A-B-4` / `9-2-K` with `300ms` `<break>`, `1.14x` brisk |
| **v4** | **7.56s, 5% silence** (Moment 1: 4.82s vs 10.62s) | Caught two TTS pronunciation artifacts by ear: `9-2-K` hyphen read as *"nine **to** two K"* (extra "2") and `EMI` read as *"ami"* | Switched ID groups to comma-separated `A, B, 4` / `9, 2, K` and normalized spoken acronyms (`EMI` → `E.M.I.`, `UPI` → `U.P.I.`) in TTS stream only |

- **Regex keyword matching → `DeliveryIntentClassifier`**: Keyword regexes missed paraphrases (*"I only have 30 seconds, give me the bottom line"*) and false-triggered on negations (*"I'm not in a rush"*). Replaced with a <1ms word+char n-gram cosine/prototype classifier (`DeliveryIntentClassifier`) with calibrated margin thresholds and negation guards.
- **Whitespace consuming pauses on small chunk splits**: When streaming 1–7 char chunks, a whitespace segment right after `[pause:350ms]` consumed `_pending_pause_ms`. Fixed `_emit_text_segment` so only non-whitespace segments consume `_pending_pause_ms`.
- **Multi-chunk trailing silence duplication**: Guarded trailing silence with a local `should_inject_after` flag in `__enqueue_synthesized`.
- **Offline `litellm` DNS retry**: Importing `TaskManager` offline triggered a ~2-minute `litellm` cost-map retry loop until `LITELLM_LOCAL_MODEL_COST_MAP=True` was set.

---

## 4. What's Still Unsolved (Next With More Time)
- **Acoustic cues**: Moment 1 currently detects urgency from transcript words, not speaking rate/pitch/hesitation in caller audio.
- **Mid-turn ElevenLabs WS context switching**: Opening a fresh WS context only when `speed` changes mid-turn so streaming WS keeps full per-segment speed control.
- **Hinglish currency/ID code-switching**: Adding Hindi number words (*"ek lakh chaubis hazar"*) when `detected_language` is `hi`.

---

## 5. AI Tooling & Verification
I used an AI coding assistant to explore `task_manager.py`, draft `prosody.py`, wire synthesizer hooks, and scaffold tests. Every line was verified against Bolna's actual `StreamSynthesizer` / `BaseSynthesizer` / `TaskManager` codepaths, and validated with deterministic unit + integration tests (including 1/2/3/7-char chunk splits and mid-turn interruption).

## 6. Run Tests & Audio Generation
```powershell
# Single command to run all prosody & pipeline tests
pytest tests/test_prosody_pipeline.py -v

# Generate before/after audio clips + INTERRUPTED_TURN.md
python scripts/generate_demo_audio.py --provider edge        # zero-key neural TTS
python scripts/generate_demo_audio.py --provider elevenlabs  # requires ELEVENLABS_API_KEY in .env
```
