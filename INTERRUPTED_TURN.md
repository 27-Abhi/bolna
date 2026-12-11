# Interrupted Turn Trace

Scenario: Moment 2 structured readout where the caller interrupts right after hearing `₹1,24,500` and before the booking ID `AB492K` plays.

## 1. What the LLM Wrote (Raw Streamed Chunks)
```json
[
  "Your refund of ₹1,2",
  "4,500, ",
  "for booking AB4",
  "92K, is processed."
]
```
Joined raw text: `Your refund of ₹1,24,500, for booking AB492K, is processed.`

## 2. What the Voice (TTS) Was Sent
1. `Your refund of ` (speed=1.0, pause_before=0ms, pause_after=0ms)
2. `one lakh, twenty four thousand, five hundred rupees` (speed=0.94, pause_before=0ms, pause_after=0ms)
3. `for booking ` (speed=1.0, pause_before=0ms, pause_after=0ms)
4. `A, B, 4` (speed=0.94, pause_before=0ms, pause_after=0ms)
5. `9, 2, K` (speed=0.94, pause_before=300ms, pause_after=0ms)
6. `, is processed.` (speed=1.0, pause_before=0ms, pause_after=0ms)

## 3. What Conversation History Kept (After Interruption)
- `assistant`: `Your refund of ₹1,24,500,`

## 4. What the Transcript Shows
- `assistant`: `Your refund of ₹1,24,500,`
- Zero prosody tags, zero TTS-only letter spacing (`A B 4`), and zero unheard tail (`for booking AB492K is processed.`).
