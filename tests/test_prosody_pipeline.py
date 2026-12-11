import asyncio
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.helpers.prosody import (
    URGENCY_SYSTEM_HINT,
    DeliveryIntentClassifier,
    DeliveryProfile,
    StreamingProsodyProcessor,
    adapt_for_provider,
    classify_caller_delivery_mode,
    detect_caller_delivery_mode,
    format_booking_id_groups,
    generate_silence_pcm,
    indian_amount_to_words,
    is_booking_id,
    render_ssml_text,
    strip_prosody_markup,
)
from bolna.output_handlers.default import DefaultOutputHandler


# ---------------------------------------------------------------------------
# 1. Indian Currency + Paisa & Booking ID Unit Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("₹1,24,500", "one lakh twenty four thousand five hundred rupees"),
        ("₹1,24,500.50", "one lakh twenty four thousand five hundred rupees and fifty paise"),
        ("₹1,24,500.00", "one lakh twenty four thousand five hundred rupees"),
        ("₹0.75", "seventy five paise"),
        ("₹1", "one rupee"),
        ("₹0.01", "one paisa"),
        ("₹1,05,00,000.05", "one crore five lakh rupees and five paise"),
        ("Rs. 8,500", "eight thousand five hundred rupees"),
    ],
)
def test_indian_amount_to_words(raw, expected):
    assert indian_amount_to_words(raw) == expected


@pytest.mark.parametrize(
    "token,expected",
    [
        ("AB492K", True),
        ("BK-4928-K7", True),
        ("PNR1234", True),
        ("15th", False),
        ("3pm", False),
        ("hello", False),
        ("12345", False),
    ],
)
def test_is_booking_id(token, expected):
    assert is_booking_id(token) is expected


def test_format_booking_id_groups():
    assert format_booking_id_groups("AB492K") == ["A, B, 4", "9, 2, K"]
    assert format_booking_id_groups("BK-4928-K7") == ["B, K, 4", "9, 2, 8", "K, 7"]
    assert format_booking_id_groups("A1B2") == ["A, 1", "B, 2"]


# ---------------------------------------------------------------------------
# 2. StreamingProsodyProcessor: Split Chunks, First-Word Latency, Malformed Tags
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 100])
def test_split_chunk_invariance(chunk_size):
    text = "Your refund of ₹1,24,500.50 for booking BK-4928-K7 is processed. [pause:350ms] Thank you."
    proc = StreamingProsodyProcessor()
    segments = []
    for i in range(0, len(text), chunk_size):
        piece = text[i : i + chunk_size]
        is_end = i + chunk_size >= len(text)
        segments.extend(proc.feed(piece, end_of_stream=is_end))

    spoken_joined = " ".join(s.spoken_text.strip() for s in segments if s.spoken_text.strip())
    assert "one lakh, twenty four thousand, five hundred rupees and fifty paise" in spoken_joined
    assert "B, K, 4" in spoken_joined
    assert "9, 2, 8" in spoken_joined
    assert "K, 7" in spoken_joined
    assert "[pause:" not in spoken_joined

    assert proc.clean_transcript == "Your refund of ₹1,24,500.50 for booking BK-4928-K7 is processed. Thank you."
    assert "[pause:" not in proc.clean_transcript

    # Verify pause_before_ms on "Thank" after [pause:350ms]
    thank_segs = [s for s in segments if "Thank" in s.spoken_text]
    assert thank_segs and thank_segs[0].pause_before_ms >= 350


def test_zero_first_word_latency():
    proc = StreamingProsodyProcessor()
    # First chunk ends with a space after "Sure," -> must emit immediately without waiting for ₹1,24,500
    first_segments = proc.feed("Sure, ", end_of_stream=False)
    assert len(first_segments) == 1
    assert first_segments[0].spoken_text == "Sure, "

    # Partial currency split across chunks stays buffered while preceding words flush immediately
    proc2 = StreamingProsodyProcessor()
    s1 = proc2.feed("Sure, your total is ₹1,2", end_of_stream=False)
    assert "".join(s.spoken_text for s in s1) == "Sure, your total is "
    s2 = proc2.feed("4,500.", end_of_stream=True)
    assert any("one lakh, twenty four thousand, five hundred rupees" in s.spoken_text for s in s2)


def test_malformed_unclosed_tag_never_spoken():
    proc = StreamingProsodyProcessor()
    segs = proc.feed("Hello there [pause:300", end_of_stream=True)
    spoken = "".join(s.spoken_text for s in segs)
    assert "[" not in spoken
    assert "pause" not in spoken
    assert proc.clean_transcript == "Hello there"


def test_urgency_detection_and_reset():
    brisk = detect_caller_delivery_mode([{"role": "user", "content": "I'm driving, make it quick."}])
    assert brisk == DeliveryProfile(mode="brisk", speed=1.14, suppress_pauses=True, tone="brisk")

    normal = detect_caller_delivery_mode(
        [
            {"role": "user", "content": "I'm driving, make it quick."},
            {"role": "assistant", "content": "EMI is ₹8,500 due 15th."},
            {"role": "user", "content": "Okay thanks, now tell me the full policy details."},
        ]
    )
    assert normal == DeliveryProfile(mode="normal", speed=1.0, suppress_pauses=False)

    # In brisk mode, pauses are suppressed and speed is 1.14
    proc = StreamingProsodyProcessor(profile=brisk)
    segs = proc.feed("[pause:400ms] Your EMI is ₹8,500.", end_of_stream=True)
    assert all(s.pause_before_ms == 0 and s.pause_after_ms == 0 for s in segs)
    assert all(s.speed == pytest.approx(1.14) for s in segs)


@pytest.mark.parametrize(
    "utterance,expected_mode",
    [
        ("I'm driving, make it quick.", "brisk"),
        ("I only have 30 seconds, give me the bottom line.", "brisk"),
        ("About to enter a meeting, keep it brief.", "brisk"),
        ("Abhi meeting mein hoon, short mein batao.", "brisk"),
        ("I'm not in a rush, take your time.", "normal"),
        ("I'm parked now, no hurry at all.", "normal"),
        ("Can you walk me through the full policy details?", "normal"),
    ],
)
def test_delivery_intent_classifier_paraphrases_and_negations(utterance, expected_mode):
    clf = DeliveryIntentClassifier()
    res = classify_caller_delivery_mode([{"role": "user", "content": utterance}], classifier=clf)
    assert res.mode == expected_mode
    if expected_mode == "brisk":
        assert res.profile.speed == pytest.approx(1.14)
        assert res.profile.suppress_pauses is True
    else:
        assert res.profile.speed == 1.0
        assert res.profile.suppress_pauses is False


def test_generate_silence_pcm_formats():
    pcm = generate_silence_pcm(250, sample_rate=8000, audio_format="pcm")
    assert len(pcm) == 2000 * 2  # 0.25s * 8000 samples * 2 bytes
    assert pcm == b"\x00" * 4000

    ulaw = generate_silence_pcm(250, sample_rate=8000, audio_format="mulaw")
    assert len(ulaw) == 2000
    assert ulaw == b"\xff" * 2000


# ---------------------------------------------------------------------------
# 3. Full TaskManager Real-Pipeline Integration Tests
# ---------------------------------------------------------------------------


class _FakeSocket:
    def __init__(self):
        self.sent = []

    async def send_text(self, payload):
        self.sent.append(payload)

    async def send_json(self, payload):
        self.sent.append(payload)

    async def send_bytes(self, payload):
        self.sent.append(payload)


class _ChunkedStubLLM:
    def __init__(self, chunks):
        self.chunks = chunks
        self.seen_messages = None

    async def generate(self, messages, synthesize=True, meta_info=None):
        self.seen_messages = list(messages)
        for idx, chunk in enumerate(self.chunks):
            yield SimpleNamespace(
                data=chunk,
                end_of_stream=(idx == len(self.chunks) - 1),
                latency=None,
                is_function_call=False,
                function_name=None,
                function_message=None,
                input_tokens=None,
                output_tokens=None,
                reasoning_tokens=None,
                cached_tokens=None,
                overflowed=False,
                reasoning_content=None,
            )


class _StubSynthesizer:
    def __init__(self):
        self.received = []  # list of (text, meta_info)
        self.queue = asyncio.Queue()

    def get_engine(self):
        return "stub-tts"

    def get_sleep_time(self):
        return 0.0

    async def push(self, message):
        text = message["data"]
        meta = dict(message["meta_info"])
        self.received.append((text, meta))
        if text:
            out_meta = dict(meta)
            out_meta["format"] = "pcm"
            out_meta["text"] = text
            out_meta["text_synthesized"] = f"{text} "
            out_meta["mark_id"] = f"mark-{len(self.received)}"
            out_meta["is_first_chunk"] = True
            out_meta["end_of_synthesizer_stream"] = bool(meta.get("end_of_llm_stream", False))
            await self.queue.put({"data": b"\x01\x02" * 400, "meta_info": out_meta})

    async def generate(self):
        while not self.queue.empty():
            yield await self.queue.get()

    async def cleanup(self):
        pass


def _build_test_tm(llm_chunks, enable_prosody=True):
    tm = TaskManager.__new__(TaskManager)
    tm.enable_prosody = enable_prosody
    tm.stream = True
    tm.turn_based_conversation = False
    tm.hangup_triggered = False
    tm.conversation_ended = False
    tm.language = "en"
    tm.run_id = "test-run"
    tm.task_id = 0
    tm.sampling_rate = 8000
    tm.yield_chunks = False
    tm.output_chunk_size = 4096
    tm.should_record = False
    tm.synthesizer_provider = "cartesia"
    tm.synthesizer_characters = 0
    tm.llm_config = {"model": "stub-llm"}
    tm.llm_latencies = SimpleNamespace(turn_latencies=[])
    tm.rag_latencies = {"turn_latencies": []}
    tm.conversation_start_init_ts = 0.0
    tm._turn_audio_flushed = asyncio.Event()
    tm._turn_eos_forwarded = False
    tm._usage_tasks = set()
    tm._pending_assistant_history = {}
    tm._pending_user_input = None
    tm._sent_audio_sequences = set()
    tm._committed_assistant_sequences = set()
    tm._rendered_before_failure = {}
    tm._blocked_sequences = set()
    tm._last_spoken_assistant = None
    tm._last_spoken_user_input = None
    tm._turn_msg_map = {}
    tm.conversation_history = ConversationHistory()
    tm.history = []
    tm.synthesizer_tasks = []
    tm.buffered_output_queue = asyncio.Queue()
    tm.output_task = None
    tm.response_in_pipeline = False
    tm._synthesis_awaiting_first_audio = False

    tm.mark_event_meta_data = MarkEventMetaData()
    output = DefaultOutputHandler(
        websocket=_FakeSocket(),
        is_web_based_call=True,
        mark_event_meta_data=tm.mark_event_meta_data,
        sampling_rate=8000,
    )
    input_handler = MagicMock()
    input_handler.welcome_message_played.return_value = True
    input_handler.get_mark_event_meta_data_obj.return_value = tm.mark_event_meta_data
    synth = _StubSynthesizer()
    llm = _ChunkedStubLLM(llm_chunks)

    tm.tools = {"input": input_handler, "output": output, "synthesizer": synth, "llm_agent": llm}
    tm.interruption_manager = MagicMock()
    tm.interruption_manager.is_valid_sequence.return_value = True
    tm.interruption_manager.should_delay_output.return_value = (False, 0)
    tm.interruption_manager.get_audio_send_status.return_value = "SEND"

    # Minimal helper stubs used inside __do_llm_generation_impl
    tm.graph_node = lambda: None
    tm._inject_language_instruction = lambda msgs: msgs
    tm.prompt_transcript_due = lambda: False
    tm._TaskManager__process_stop_words = lambda data, meta: data
    tm._TaskManager__replay_cached_reply = lambda text, meta: asyncio.sleep(0, result=False)
    tm.claim_turn_audio_flush = lambda: tm._turn_audio_flushed.clear()
    tm._stage_assistant_history = lambda meta, text: tm._pending_assistant_history.__setitem__(
        meta.get("sequence_id"), {"turn_id": meta.get("turn_id"), "response_uid": meta.get("response_uid"), "text": text}
    )
    return tm, llm, synth


@pytest.mark.asyncio
async def test_pipeline_normal_turn_unchanged():
    tm, _, synth = _build_test_tm(["Hello, ", "how can I help you today?"])
    messages = [{"role": "user", "content": "Hi there"}]
    meta = {"sequence_id": 1, "turn_id": 1, "response_uid": "r1", "llm_start_time": 0.0}

    await tm._TaskManager__do_llm_generation_impl(messages, meta, next_step="synthesizer")
    if tm.synthesizer_tasks:
        await asyncio.gather(*tm.synthesizer_tasks)

    assert len(synth.received) >= 1
    assert all(m["prosody"]["speed"] == 1.0 for _, m in synth.received)
    assert all(m["prosody"]["pause_before_ms"] == 0 for _, m in synth.received)
    assert tm._pending_assistant_history[1]["text"] == "Hello, how can I help you today?"
    assert tm.conversation_history._interim[-1]["content"] == "Hello, how can I help you today?"


@pytest.mark.asyncio
async def test_pipeline_moment1_urgency_turn_and_reset():
    tm, llm, synth = _build_test_tm(["Your EMI is ₹8,500 due on the 15th."])
    messages = [{"role": "user", "content": "I'm driving, make it quick."}]
    meta = {"sequence_id": 2, "turn_id": 2, "response_uid": "r2", "llm_start_time": 0.0}

    await tm._TaskManager__do_llm_generation_impl(messages, meta, next_step="synthesizer")
    if tm.synthesizer_tasks:
        await asyncio.gather(*tm.synthesizer_tasks)

    # Hint injected into LLM prompt only, never stored in staged/interim conversation history
    assert llm.seen_messages[0]["role"] == "system"
    assert llm.seen_messages[0]["content"] == URGENCY_SYSTEM_HINT
    assert all(m.get("content") != URGENCY_SYSTEM_HINT for m in tm.conversation_history._interim)
    assert all(m.get("content") != URGENCY_SYSTEM_HINT for m in tm.conversation_history.get_copy())

    # Brisk speed & zero pauses
    assert all(m["prosody"]["speed"] == pytest.approx(1.14) for _, m in synth.received)
    assert all(m["prosody"]["pause_before_ms"] == 0 and m["prosody"]["pause_after_ms"] == 0 for _, m in synth.received)


@pytest.mark.asyncio
async def test_pipeline_moment2_split_chunks_currency_and_booking_id_with_interruption():
    # LLM streams a reply split arbitrarily across currency and booking ID
    chunks = [
        "Your refund of ₹1,2",
        "4,500.50 for ",
        "booking BK-49",
        "28-K7 is processed.",
    ]
    tm, _, synth = _build_test_tm(chunks)
    messages = [{"role": "user", "content": "What is my refund status?"}]
    meta = {"sequence_id": 3, "turn_id": 3, "response_uid": "r3", "llm_start_time": 0.0}

    await tm._TaskManager__do_llm_generation_impl(messages, meta, next_step="synthesizer")
    if tm.synthesizer_tasks:
        await asyncio.gather(*tm.synthesizer_tasks)

    # 1. What TTS received: Indian currency + paisa words + chunked ID, slowed down
    tts_texts = [t for t, _ in synth.received]
    assert any("one lakh, twenty four thousand, five hundred rupees and fifty paise" in t for t in tts_texts)
    assert any("B, K, 4" == t for t in tts_texts)

    # Enqueue synthesizer output through real __enqueue_synthesized (injects silence PCM frames)
    async for pkt in synth.generate():
        tm._TaskManager__enqueue_synthesized(pkt)

    queued = []
    while not tm.buffered_output_queue.empty():
        queued.append(tm.buffered_output_queue.get_nowait())

    # Real silence frames were injected between ID groups with empty text_synthesized
    silence_frames = [q for q in queued if q["meta_info"].get("is_silence_pause")]
    assert len(silence_frames) >= 1
    assert all(q["meta_info"]["text_synthesized"] == "" for q in silence_frames)
    assert all(q["data"] == b"\x00" * len(q["data"]) for q in silence_frames)

    # 2. Simulate interruption after the caller heard ONLY up to "₹1,24,500.50"
    # Clean staged/interim transcript/history before interruption
    full_clean_history = tm._pending_assistant_history[3]["text"]
    assert full_clean_history == "Your refund of ₹1,24,500.50 for booking BK-4928-K7 is processed."
    assert tm.conversation_history._interim[-1]["content"] == full_clean_history
    assert "[pause:" not in full_clean_history

    # Record marks in MarkEventMetaData for all queued packets, ACK only up to "₹1,24,500.50",
    # and verify MarkEventMetaData + ConversationHistory commit only the clean heard prefix.
    spoken_queued = [q for q in queued if not q["meta_info"].get("is_silence_pause")]
    for q in queued:
        tm.mark_event_meta_data.update_data(q["meta_info"]["mark_id"], dict(q["meta_info"]))
    # Simulate caller hearing only the first two spoken segments (+ any silence frame), then barging in
    heard_cutoff_ids = {q["meta_info"]["mark_id"] for q in spoken_queued[:2]}
    for q in queued:
        m = q["meta_info"]
        if m["mark_id"] in heard_cutoff_ids or m.get("is_silence_pause"):
            tm.mark_event_meta_data.record_heard_text(m, m["text_synthesized"])

    heard_clean = tm.mark_event_meta_data.get_heard_text_for_turn(3)
    tm.conversation_history.append_assistant(strip_prosody_markup(heard_clean), turn_id=3, response_uid="r3")

    committed = tm.conversation_history.get_copy()[-1]["content"]
    assert "₹1,24,500.50" in committed
    assert "BK-4928-K7" not in committed
    assert "one lakh" not in committed
    assert "[pause:" not in committed
    assert strip_prosody_markup(committed) == committed

    # Contrast: without prosody (enable_prosody=False), raw currency/ID are sent unchanged at 1.0x
    tm_off, _, synth_off = _build_test_tm(chunks, enable_prosody=False)
    await tm_off._TaskManager__do_llm_generation_impl(
        [{"role": "user", "content": "What is my refund status?"}],
        {"sequence_id": 4, "turn_id": 4, "response_uid": "r4", "llm_start_time": 0.0},
        next_step="synthesizer",
    )
    if tm_off.synthesizer_tasks:
        await asyncio.gather(*tm_off.synthesizer_tasks)
    assert not any("one lakh" in t for t, _ in synth_off.received)


def test_synthesizers_honor_per_segment_speed():
    from bolna.synthesizer.azure_synthesizer import AzureSynthesizer
    from bolna.synthesizer.cartesia_synthesizer import CartesiaSynthesizer
    from bolna.synthesizer.elevenlabs_synthesizer import ElevenlabsSynthesizer
    from bolna.synthesizer.openai_synthesizer import OPENAISynthesizer

    # Cartesia
    cartesia = CartesiaSynthesizer.__new__(CartesiaSynthesizer)
    cartesia.speed = 1.0
    cartesia.model = "sonic-english"
    cartesia.volume = 1.0
    cartesia.context_id = "ctx-1"
    cartesia.language = "en"
    cartesia.voice_id = "v1"
    cartesia.use_mulaw = False
    cartesia.sampling_rate = 8000
    cartesia.pronunciation_dict_id = None
    cartesia.meta_info = None
    assert cartesia.form_payload("hi")["generation_config"]["speed"] == 1.0
    cartesia.meta_info = {"prosody": {"speed": 0.84}}
    assert cartesia.form_payload("hi")["generation_config"]["speed"] == pytest.approx(0.84)

    # ElevenLabs (clamped to [0.7, 1.2])
    el = ElevenlabsSynthesizer.__new__(ElevenlabsSynthesizer)
    el.speed = 1.0
    el.temperature = 0.5
    el.similarity_boost = 0.75
    el.style = 0.0
    el.meta_info = None
    assert el._voice_settings()["speed"] == 1.0
    el.meta_info = {"prosody": {"speed": 1.18}}
    assert el._voice_settings()["speed"] == pytest.approx(1.18)

    # Azure SSML
    az = AzureSynthesizer.__new__(AzureSynthesizer)
    az.speed = 1.0
    az.language = "en-US"
    az.voice = "en-US-AriaNeural"
    az._active_meta_info = None
    assert az._build_ssml("hello") is None
    az._active_meta_info = {"prosody": {"speed": 0.84}}
    assert 'rate="0.84"' in az._build_ssml("hello")

    # OpenAI
    oa = OPENAISynthesizer.__new__(OPENAISynthesizer)
    oa.model = "tts-1"
    oa.voice = "alloy"
    oa.speed = 1.0
    oa.language = None
    oa.extra_body = None
    oa._active_meta_info = None
    assert oa._speech_request("hello", "mp3")["speed"] == 1.0
    oa._active_meta_info = {"prosody": {"speed": 1.18}}
    assert oa._speech_request("hello", "mp3")["speed"] == pytest.approx(1.18)


def test_render_ssml_text_and_native_pause_flag():
    proc = StreamingProsodyProcessor()
    segs = proc.feed("Your refund of ₹1,24,500 for booking AB492K is processed.", end_of_stream=True)
    ssml = render_ssml_text(segs)
    assert "one lakh, twenty four thousand, five hundred rupees" in ssml
    assert 'A, B, 4 <break time="0.3s" /> 9, 2, K' in ssml
    assert ssml.count("<break") == 1

    # When native_pauses_handled=True, __enqueue_synthesized does not inject duplicate PCM silence
    tm, _, _ = _build_test_tm(["hi"])
    pkt = {
        "data": b"\x01\x02" * 100,
        "meta_info": {
            "format": "pcm",
            "mark_id": "m1",
            "text_synthesized": "hi",
            "native_pauses_handled": True,
            "prosody": {"speed": 0.94, "pause_before_ms": 220, "pause_after_ms": 100},
        },
    }
    tm._TaskManager__enqueue_synthesized(pkt)
    queued = []
    while not tm.buffered_output_queue.empty():
        queued.append(tm.buffered_output_queue.get_nowait())
    assert len(queued) == 1
    assert not queued[0]["meta_info"].get("is_silence_pause")


def test_layer2_provider_adapters():
    # ElevenLabs v2_5: SSML <break> + stability/style, never inline [emotion] tags
    el_v2 = adapt_for_provider(
        "elevenlabs",
        "eleven_turbo_v2_5",
        "9-2-K",
        {"speed": 0.94, "pause_before_ms": 300, "tone": "clear"},
    )
    assert '<break time="0.3s" />' in el_v2.text
    assert "[" not in el_v2.text
    assert el_v2.stability == pytest.approx(0.55)
    assert el_v2.native_pauses_handled is True

    # ElevenLabs v3: inline [emotion] + [short pause], never SSML <break>
    el_v3 = adapt_for_provider(
        "elevenlabs",
        "eleven_v3",
        "I'm really sorry to hear that.",
        {"speed": 0.92, "pause_before_ms": 300, "tone": "empathetic"},
    )
    assert el_v3.text.startswith("[short pause] [gently]")
    assert "<break" not in el_v3.text
    assert el_v3.native_pauses_handled is True

    # Azure SSML: rate + <break> + <mstts:express-as>
    from bolna.synthesizer.azure_synthesizer import AzureSynthesizer

    az = AzureSynthesizer.__new__(AzureSynthesizer)
    az.speed = 1.0
    az.model = "neural"
    az.language = "en-IN"
    az.voice = "en-IN-NeerjaNeural"
    az._active_meta_info = {"prosody": {"speed": 0.92, "pause_before_ms": 250, "tone": "empathetic"}}
    ssml = az._build_ssml("I'm sorry to hear that.")
    assert 'rate="0.92"' in ssml
    assert '<break time="250ms"/>' in ssml
    assert '<mstts:express-as style="empathetic">' in ssml

    # Cartesia Sonic-3: per-chunk speed + softer volume for empathetic tone
    cart = adapt_for_provider("cartesia", "sonic-3", "Sorry to hear that.", {"speed": 0.92, "tone": "empathetic"})
    assert cart.speed == pytest.approx(0.92)
    assert cart.volume == pytest.approx(0.90)
    assert cart.native_pauses_handled is False

    # OpenAI: instructions only on gpt-4o-mini-tts, omitted on tts-1
    oa_mini = adapt_for_provider("openai", "gpt-4o-mini-tts", "EMI due 15th.", {"speed": 1.14, "tone": "brisk"})
    oa_tts1 = adapt_for_provider("openai", "tts-1", "EMI due 15th.", {"speed": 1.14, "tone": "brisk"})
    assert oa_mini.instructions and "brisk" in oa_mini.instructions.lower()
    assert oa_tts1.instructions is None

    # Sarvam bulbul:v3: clamped to [0.5, 2.0]
    from bolna.synthesizer.sarvam_synthesizer import SarvamSynthesizer

    sv = SarvamSynthesizer.__new__(SarvamSynthesizer)
    sv.pace = 1.0
    sv.model = "bulbul:v3"
    sv.language = "en-IN"
    sv.voice_id = "anushka"
    sv.sampling_rate = 8000
    sv.enable_preprocessing = True
    sv._active_meta_info = {"prosody": {"speed": 1.14, "tone": "brisk"}}
    assert sv._http_payload("EMI is due.")["pace"] == pytest.approx(1.14)

    # Unknown provider: clean text untouched, Layer 1 PCM silence fallback
    unk = adapt_for_provider("custom-tts", None, "Hello.", {"speed": 0.9, "pause_before_ms": 200, "tone": "empathetic"})
    assert unk.text == "Hello."
    assert unk.native_pauses_handled is False


def test_real_call_edge_cases():
    # 1. Sticky urgency across short neutral follow-up turns + explicit relaxation reset
    sticky_history = [
        {"role": "user", "content": "I'm driving, make it quick."},
        {"role": "assistant", "content": "Your EMI is ₹8,500 due the 15th."},
        {"role": "user", "content": "Yeah, send the link."},
    ]
    assert detect_caller_delivery_mode(sticky_history).mode == "brisk"

    relaxed_history = [
        *sticky_history,
        {"role": "assistant", "content": "Sent."},
        {"role": "user", "content": "Okay, I'm parked now, tell me the full details."},
    ]
    assert detect_caller_delivery_mode(relaxed_history).mode == "normal"

    # 2. Mid-booking-ID interruption records only the heard prefix ("AB4"), not the full "AB492K"
    proc = StreamingProsodyProcessor()
    segs = proc.feed("Booking AB492K confirmed.", end_of_stream=True)
    id_segs = [s for s in segs if s.spoken_text in ("A, B, 4", "9, 2, K")]
    assert len(id_segs) == 2
    assert id_segs[0].transcript_text == "AB4"
    assert id_segs[1].transcript_text == "92K"
    assert proc.clean_transcript == "Booking AB492K confirmed."

    # 3. Non-ID everyday Indian tokens are NOT spelled out
    for non_id in ("COVID-19", "Section-80C", "15-Aug", "FY2025", "Q3-2026", "24X7"):
        assert is_booking_id(non_id) is False

    # 4. Indian '/-' suffix cleanly consumed without dangling 'slash dash'
    proc_slash = StreamingProsodyProcessor()
    slash_segs = proc_slash.feed("Total due is Rs. 1,24,500/- today.", end_of_stream=True)
    spoken_all = "".join(s.spoken_text for s in slash_segs)
    assert "/-" not in spoken_all
    assert "one lakh, twenty four thousand, five hundred rupees" in spoken_all
    assert proc_slash.clean_transcript == "Total due is Rs. 1,24,500/- today."

    # 5. Brisk mode + Booking ID keeps ID intelligible with 180ms group beat at 1.0x
    brisk = DeliveryProfile(mode="brisk", speed=1.14, suppress_pauses=True, tone="brisk")
    proc_brisk_id = StreamingProsodyProcessor(profile=brisk)
    brisk_segs = proc_brisk_id.feed("Code AB492K.", end_of_stream=True)
    group2 = [s for s in brisk_segs if s.spoken_text == "9, 2, K"][0]
    assert group2.speed == pytest.approx(1.0)
    assert group2.pause_before_ms == 180

    # 6. Indian fintech acronyms (EMI, UPI) spelled for TTS while transcript stays clean
    proc_acr = StreamingProsodyProcessor()
    acr_segs = proc_acr.feed("Your EMI is due via UPI.", end_of_stream=True)
    spoken_acr = "".join(s.spoken_text for s in acr_segs)
    assert "E.M.I." in spoken_acr and "U.P.I." in spoken_acr
    assert proc_acr.clean_transcript == "Your EMI is due via UPI."
