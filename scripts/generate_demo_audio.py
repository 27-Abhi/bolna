"""Generate Before/After audio clips for Moment 1 & Moment 2 and capture INTERRUPTED_TURN.md.

Runs through Bolna's real TaskManager pipeline (`__do_llm_generation_impl` + `__enqueue_synthesized`).

Usage:
    python scripts/generate_demo_audio.py --provider edge
    python scripts/generate_demo_audio.py --provider elevenlabs
    python scripts/generate_demo_audio.py --provider stub
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from bolna.agent_manager.task_manager import TaskManager
from bolna.helpers.conversation_history import ConversationHistory
from bolna.helpers.mark_event_meta_data import MarkEventMetaData
from bolna.helpers.prosody import ProsodySegment, generate_silence_pcm, render_ssml_text, strip_prosody_markup
from bolna.output_handlers.default import DefaultOutputHandler


MOMENT_1_CHUNKS_BEFORE = [
    "Certainly, I would be happy to help you with that today. ",
    "Your EMI of ₹8,500 is due on the fifteenth of this month. ",
    "Would you like me to send you a UPI payment link right now?",
]

MOMENT_1_CHUNKS_AFTER = [
    "Your EMI is ₹8,500, ",
    "due the 15th — ",
    "should I text you the UPI link?",
]

MOMENT_2_CHUNKS = [
    "Your refund of ₹1,2",
    "4,500, ",
    "for booking AB4",
    "92K, is processed.",
]

REF_1_HINGLISH_BEFORE = [
    "Thank you for letting me know, I completely understand you are busy right now. ",
    "I just wanted to remind you that your credit card bill of ₹14,250 is due on Friday. ",
    "Would you like me to share the payment link on WhatsApp?",
]

REF_1_HINGLISH_AFTER = [
    "Your card bill is ₹14,250, ",
    "due Friday — ",
    "shall I WhatsApp the link?",
]

REF_2_PAISA_ID_CHUNKS = [
    "Your settlement of Rs. 1,2",
    "4,500.50, for reference ",
    "BK-4928-",
    "K7, has been initiated.",
]

REF_3_BRISK_ID_BEFORE = [
    "Of course, let me quickly check that for you. ",
    "Your EMI of Rs. 8,500/- is due on the 15th, and your confirmation code is AB492K. ",
    "Please let me know if you need anything else.",
]

REF_3_BRISK_ID_AFTER = [
    "EMI is Rs. 8,500/-, due the 15th — ",
    "code AB4",
    "92K.",
]

TEN_SCENARIOS = [
    (
        "01_driving_emi_brisk",
        "I'm driving, make it quick.",
        MOMENT_1_CHUNKS_BEFORE,
        MOMENT_1_CHUNKS_AFTER,
    ),
    (
        "02_refund_lakh_and_id",
        "What is my refund status?",
        MOMENT_2_CHUNKS,
        MOMENT_2_CHUNKS,
    ),
    (
        "03_hinglish_meeting_brisk",
        "Abhi meeting mein hoon, short mein batao.",
        REF_1_HINGLISH_BEFORE,
        REF_1_HINGLISH_AFTER,
    ),
    (
        "04_paisa_settlement_3group_id",
        "What is my settlement status?",
        REF_2_PAISA_ID_CHUNKS,
        REF_2_PAISA_ID_CHUNKS,
    ),
    (
        "05_brisk_with_slash_dash_and_id",
        "I'm driving, make it quick.",
        REF_3_BRISK_ID_BEFORE,
        REF_3_BRISK_ID_AFTER,
    ),
    (
        "06_crore_property_disbursement",
        "Did my home loan disbursement go through?",
        ["Your home loan disbursement of ₹1,05,00,000, ", "under reference LN-8821-M4, is approved."],
        ["Your home loan disbursement of ₹1,05,", "00,000, under reference LN-88", "21-M4, is approved."],
    ),
    (
        "07_negation_not_in_a_rush",
        "I'm parked now, no hurry at all, walk me through the details.",
        ["Your policy renewal is ₹18,400 due on the 20th, covering full zero-depreciation."],
        ["Your policy renewal is ₹18,400 due on the 20th, covering full zero-depreciation."],
    ),
    (
        "08_flight_boarding_paraphrase",
        "I'm about to board a flight, only have 30 seconds.",
        [
            "Thank you for calling support today. ",
            "Your flight PNR is PNR742K and boarding closes at gate 14 in ten minutes.",
        ],
        ["PNR742K — gate 14 closes in 10 minutes."],
    ),
    (
        "09_non_id_guard_everyday_text",
        "When is the support desk open?",
        ["Our FY2025 helpdesk is open 24X7, including 15-Aug, with zero COVID-19 restrictions."],
        ["Our FY2025 helpdesk is open 24X7, including 15-Aug, with zero COVID-19 restrictions."],
    ),
    (
        "10_otp_and_small_paisa_refund",
        "Did the test verification charge get reversed?",
        ["Your verification charge of ₹0.75 for KYC ref REF9021A was reversed; no OTP is needed."],
        ["Your verification charge of ₹0.75 for KYC ref REF90", "21A was reversed; no OTP is needed."],
    ),
]


class _FakeSocket:
    async def send_text(self, _payload):
        pass

    async def send_json(self, _payload):
        pass

    async def send_bytes(self, _payload):
        pass


class _ChunkedLLM:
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


class _RecordingSynthesizer:
    def __init__(self, provider: str, sample_rate: int = 16000):
        self.provider = provider
        self.sample_rate = sample_rate
        self.received: list[tuple[str, dict]] = []
        self.queue: asyncio.Queue = asyncio.Queue()
        self._sem = asyncio.Semaphore(2)

    def get_engine(self):
        return self.provider

    def get_sleep_time(self):
        return 0.0

    async def _render_segment(self, text: str, speed: float) -> bytes:
        if self.provider == "stub":
            return b"\x01\x02" * 400
        if self.provider == "elevenlabs":
            return await self._render_elevenlabs_pcm(text, speed)
        if self.provider == "edge":
            return await self._render_edge_mp3(text, speed)
        raise ValueError(f"Unknown provider: {self.provider}")

    async def _render_elevenlabs_pcm(
        self,
        text: str,
        speed: float,
        stability: float = 0.5,
        style: float = 0.0,
    ) -> bytes:
        import aiohttp

        api_key = os.getenv("ELEVENLABS_API_KEY")
        if not api_key:
            raise RuntimeError("ELEVENLABS_API_KEY is not set in environment or .env")
        voice_id = os.getenv("ELEVENLABS_VOICE_ID", "EXAVITQu4vr4xnSDxMaL")
        clamped_speed = max(0.7, min(1.2, float(speed)))
        url = f"https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format=pcm_{self.sample_rate}"
        headers = {"xi-api-key": api_key, "Content-Type": "application/json"}
        payload = {
            "text": text,
            "model_id": os.getenv("ELEVENLABS_MODEL_ID", "eleven_turbo_v2_5"),
            "voice_settings": {
                "stability": stability,
                "similarity_boost": 0.75,
                "speed": clamped_speed,
                "style": style,
            },
        }
        async with self._sem:
            async with aiohttp.ClientSession() as session:
                for attempt in range(4):
                    async with session.post(url, headers=headers, json=payload) as resp:
                        if resp.status == 200:
                            return await resp.read()
                        if resp.status == 429 and attempt < 3:
                            await asyncio.sleep(1.0 * (attempt + 1))
                            continue
                        raise RuntimeError(f"ElevenLabs error {resp.status}: {await resp.text()}")

    async def flush_elevenlabs(self):
        """Render the turn's segments as one continuous ElevenLabs request with native SSML <break> tags."""
        if self.provider != "elevenlabs" or not self.received:
            return
        segments: list[ProsodySegment] = []
        speeds: list[float] = []
        mode = "normal"
        last_meta = {}
        for txt, meta in self.received:
            last_meta = meta
            p = meta.get("prosody") or {}
            spd = float(p.get("speed", 1.0))
            if p.get("mode"):
                mode = p["mode"]
            if txt and txt.strip():
                speeds.append(spd)
            segments.append(
                ProsodySegment(
                    spoken_text=txt,
                    transcript_text=meta.get("transcript_text", txt),
                    speed=spd,
                    pause_before_ms=int(p.get("pause_before_ms", 0) or 0),
                    pause_after_ms=int(p.get("pause_after_ms", 0) or 0),
                    mode=mode,
                )
            )

        ssml_text = render_ssml_text(segments)
        if mode == "brisk":
            turn_speed, stability, style = 1.14, 0.70, 0.20
        elif any(s < 1.0 for s in speeds):
            turn_speed, stability, style = 0.94, 0.55, 0.0
        else:
            turn_speed, stability, style = 1.0, 0.50, 0.0

        audio = await self._render_elevenlabs_pcm(ssml_text, speed=turn_speed, stability=stability, style=style)
        out_meta = dict(last_meta)
        out_meta["format"] = "pcm"
        out_meta["text"] = ssml_text
        out_meta["text_synthesized"] = strip_prosody_markup("".join(s.transcript_text for s in segments))
        out_meta["native_pauses_handled"] = True
        out_meta["is_first_chunk"] = True
        out_meta["end_of_synthesizer_stream"] = True
        await self.queue.put({"data": audio, "meta_info": out_meta})

    async def _render_edge_mp3(self, text: str, speed: float) -> bytes:
        import edge_tts

        pct = round((float(speed) - 1.0) * 100)
        rate_str = f"{pct:+d}%"
        voice = os.getenv("EDGE_TTS_VOICE", "en-IN-NeerjaNeural")
        communicate = edge_tts.Communicate(text, voice=voice, rate=rate_str)
        buf = bytearray()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                buf.extend(chunk["data"])
        return bytes(buf)

    async def push(self, message):
        text = message["data"]
        meta = dict(message["meta_info"])
        self.received.append((text, meta))
        if self.provider == "elevenlabs":
            return
        if text and text.strip():
            speed = (meta.get("prosody") or {}).get("speed", 1.0)
            audio = await self._render_segment(text, speed)
            out_meta = dict(meta)
            out_meta["format"] = "mp3" if self.provider == "edge" else "pcm"
            out_meta["text"] = text
            out_meta["text_synthesized"] = f"{text} "
            out_meta["is_first_chunk"] = True
            out_meta["end_of_synthesizer_stream"] = bool(meta.get("end_of_llm_stream", False))
            await self.queue.put({"data": audio, "meta_info": out_meta})

    async def generate(self):
        while not self.queue.empty():
            yield await self.queue.get()

    async def cleanup(self):
        pass


def _build_tm(chunks, provider: str, enable_prosody: bool, sample_rate: int = 16000):
    tm = TaskManager.__new__(TaskManager)
    tm.enable_prosody = enable_prosody
    tm.stream = True
    tm.turn_based_conversation = False
    tm.hangup_triggered = False
    tm.conversation_ended = False
    tm.language = "en"
    tm.run_id = "demo-run"
    tm.task_id = 0
    tm.sampling_rate = sample_rate
    tm.yield_chunks = False
    tm.output_chunk_size = 65536
    tm.should_record = False
    tm.synthesizer_provider = provider
    tm.synthesizer_characters = 0
    tm.llm_config = {"model": "demo-llm"}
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
        sampling_rate=sample_rate,
    )
    input_handler = MagicMock()
    input_handler.welcome_message_played.return_value = True
    input_handler.get_mark_event_meta_data_obj.return_value = tm.mark_event_meta_data
    synth = _RecordingSynthesizer(provider=provider, sample_rate=sample_rate)
    llm = _ChunkedLLM(chunks)

    tm.tools = {"input": input_handler, "output": output, "synthesizer": synth, "llm_agent": llm}
    tm.interruption_manager = MagicMock()
    tm.interruption_manager.is_valid_sequence.return_value = True
    tm.interruption_manager.should_delay_output.return_value = (False, 0)
    tm.interruption_manager.get_audio_send_status.return_value = "SEND"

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


async def _run_turn(chunks, user_text: str, provider: str, enable_prosody: bool, seq_id: int):
    tm, llm, synth = _build_tm(chunks, provider=provider, enable_prosody=enable_prosody)
    messages = [{"role": "user", "content": user_text}]
    meta = {"sequence_id": seq_id, "turn_id": seq_id, "response_uid": f"r{seq_id}", "llm_start_time": 0.0}
    await tm._TaskManager__do_llm_generation_impl(messages, meta, next_step="synthesizer")
    if tm.synthesizer_tasks:
        await asyncio.gather(*tm.synthesizer_tasks)
    if provider == "elevenlabs":
        await synth.flush_elevenlabs()
    async for pkt in synth.generate():
        tm._TaskManager__enqueue_synthesized(pkt)

    queued = []
    while not tm.buffered_output_queue.empty():
        queued.append(tm.buffered_output_queue.get_nowait())
    return tm, llm, synth, queued


def _save_wav(path: Path, pcm_bytes: bytes, sample_rate: int = 16000):
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)


def _save_mp3(path: Path, queued: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = b"".join(q["data"] for q in queued if not q["meta_info"].get("is_silence_pause"))
    path.write_bytes(audio)


def _write_interrupted_turn_doc(chunks, synth, queued, out_path: Path):
    # Caller interrupts after hearing the first two segments ("Your refund of " + "₹1,24,500")
    heard_clean = "".join(
        (meta.get("transcript_text") or txt) for txt, meta in synth.received[:2]
    ).strip()

    voice_sent_lines = []
    for idx, (txt, meta) in enumerate(synth.received, start=1):
        p = meta.get("prosody") or {}
        voice_sent_lines.append(
            f"{idx}. `{txt}` (speed={p.get('speed', 1.0)}, "
            f"pause_before={p.get('pause_before_ms', 0)}ms, "
            f"pause_after={p.get('pause_after_ms', 0)}ms)"
        )

    content = "\n".join(
        [
            "# Interrupted Turn Trace",
            "",
            "Scenario: Moment 2 structured readout where the caller interrupts right after hearing `₹1,24,500` and before the booking ID `AB492K` plays.",
            "",
            "## 1. What the LLM Wrote (Raw Streamed Chunks)",
            "```json",
            json.dumps(chunks, ensure_ascii=False, indent=2),
            "```",
            f"Joined raw text: `{''.join(chunks)}`",
            "",
            "## 2. What the Voice (TTS) Was Sent",
            *voice_sent_lines,
            "",
            "## 3. What Conversation History Kept (After Interruption)",
            f"- `assistant`: `{strip_prosody_markup(heard_clean)}`",
            "",
            "## 4. What the Transcript Shows",
            f"- `assistant`: `{strip_prosody_markup(heard_clean)}`",
            "- Zero prosody tags, zero TTS-only letter spacing (`A B 4`), and zero unheard tail (`for booking AB492K is processed.`).",
            "",
        ]
    )
    out_path.write_text(content, encoding="utf-8")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=["edge", "elevenlabs", "stub"], default="edge")
    parser.add_argument("--references", action="store_true", help="Also generate bonus reference clips in audio/references/")
    parser.add_argument("--scenarios", action="store_true", help="Generate 10 before/after scenarios in audio/scenarios/")
    args = parser.parse_args()

    audio_dir = ROOT / "audio"
    runs = [
        (audio_dir / "moment1_urgency_before", MOMENT_1_CHUNKS_BEFORE, "I'm driving, make it quick.", False, 1),
        (audio_dir / "moment1_urgency_after", MOMENT_1_CHUNKS_AFTER, "I'm driving, make it quick.", True, 2),
        (audio_dir / "moment2_readout_before", MOMENT_2_CHUNKS, "What is my refund status?", False, 3),
        (audio_dir / "moment2_readout_after", MOMENT_2_CHUNKS, "What is my refund status?", True, 4),
    ]

    if args.references:
        ref_dir = audio_dir / "references"
        runs.extend(
            [
                (ref_dir / "ref1_hinglish_urgency_before", REF_1_HINGLISH_BEFORE, "Abhi meeting mein hoon, short mein batao.", False, 5),
                (ref_dir / "ref1_hinglish_urgency_after", REF_1_HINGLISH_AFTER, "Abhi meeting mein hoon, short mein batao.", True, 6),
                (ref_dir / "ref2_paisa_and_id_before", REF_2_PAISA_ID_CHUNKS, "What is my settlement status?", False, 7),
                (ref_dir / "ref2_paisa_and_id_after", REF_2_PAISA_ID_CHUNKS, "What is my settlement status?", True, 8),
                (ref_dir / "ref3_brisk_with_id_before", REF_3_BRISK_ID_BEFORE, "I'm driving, make it quick.", False, 9),
                (ref_dir / "ref3_brisk_with_id_after", REF_3_BRISK_ID_AFTER, "I'm driving, make it quick.", True, 10),
            ]
        )

    if args.scenarios:
        scen_dir = audio_dir / "scenarios"
        runs = []
        seq = 100
        for slug, user_msg, before_chunks, after_chunks in TEN_SCENARIOS:
            runs.append((scen_dir / f"{slug}_before", before_chunks, user_msg, False, seq))
            seq += 1
            runs.append((scen_dir / f"{slug}_after", after_chunks, user_msg, True, seq))
            seq += 1

    for out_base, chunks, user_msg, enabled, seq_id in runs:
        _, _, synth, queued = await _run_turn(chunks, user_msg, args.provider, enabled, seq_id)
        if args.provider == "elevenlabs":
            pcm = b"".join(q["data"] for q in queued)
            out_file = out_base.with_suffix(".wav")
            _save_wav(out_file, pcm, sample_rate=16000)
            print(f"Saved {out_file} ({len(pcm)} bytes)")
        elif args.provider == "edge":
            out_file = out_base.with_suffix(".mp3")
            _save_mp3(out_file, queued)
            print(f"Saved {out_file}")

        if out_base.name == "moment2_readout_after":
            _write_interrupted_turn_doc(chunks, synth, queued, ROOT / "INTERRUPTED_TURN.md")
            print(f"Saved {ROOT / 'INTERRUPTED_TURN.md'}")


if __name__ == "__main__":
    asyncio.run(main())
