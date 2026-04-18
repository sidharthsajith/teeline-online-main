# pip install fastapi uvicorn requests

import os, base64, asyncio, requests
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Edit these two values to change behaviour
# ---------------------------------------------------------------------------
THRESHOLD   = 10
MODEL = "google/gemini-3-flash-preview"
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
# ---------------------------------------------------------------------------

CONTEXT_DIR  = Path(__file__).parent / "image-context"
EXAMPLE_PATH = Path(__file__).parent / "1.png"
_executor    = ThreadPoolExecutor(max_workers=2)

app = FastAPI()

# Global state
_buffer: list[dict] = []
_result: str | None = None
_status: str = "idle"
_context_images: list[tuple[str, bytes]] = []
_new_frame_event: asyncio.Event | None = None


@app.on_event("startup")
async def _load_context():
    global _context_images
    if CONTEXT_DIR.exists():
        for p in sorted(CONTEXT_DIR.glob("*.png")):
            _context_images.append(("image/png", p.read_bytes()))


def _call_openrouter() -> str:
    headers = {
        "Authorization": f"Bearer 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",
        "Content-Type": "application/json",
    }

    messages = []

    # Context alphabet images as system-like message
    if _context_images:
        context_content = [{"type": "text", "text": "These images show the Teeline shorthand alphabet. Use them as reference."}]
        for mime_type, data in _context_images:
            b64 = base64.b64encode(data).decode("utf-8")
            context_content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{b64}"}
            })
        messages.append({"role": "user", "content": context_content})
        messages.append({"role": "assistant", "content": "I understand the Teeline alphabet reference."})

    # Few-shot example
    if EXAMPLE_PATH.exists():
        example_b64 = base64.b64encode(EXAMPLE_PATH.read_bytes()).decode("utf-8")
        messages.append({
            "role": "user",
            "content": [
                {"type": "text", "text": "Translate this Teeline shorthand."},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{example_b64}"}}
            ]
        })
        messages.append({"role": "assistant", "content": "I am hungry"})

    # The actual frames from the client
    frame_content = [{"type": "text", "text": "Each image above is one character / word in Teeline shorthand. Read them in order and translate the full sentence into plain English."}]
    for f in _buffer:
        frame_content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{f['mime_type']};base64,{f['image']}"}
        })
    messages.append({"role": "user", "content": frame_content})

    response = requests.post(
        OPENROUTER_API_URL,
        headers=headers,
        json={"model": MODEL, "messages": messages}
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


async def _process_and_return() -> dict:
    global _status, _result, _buffer
    _status = "processing"
    try:
        loop = asyncio.get_running_loop()
        _result = await loop.run_in_executor(_executor, _call_openrouter)
        _status = "ready"
        output = {"status": "ready", "result": _result, "frames_processed": len(_buffer)}
    except Exception as e:
        _result = str(e)
        _status = "error"
        output = {"status": "error", "error": str(e)}
    _buffer = []
    return output


class Frame(BaseModel):
    image: str
    mime_type: str = "image/png"


@app.post("/frame")
async def receive_frame(body: Frame):
    global _new_frame_event, _status

    if _status == "processing":
        return {"status": "processing", "message": "Previous batch still processing, try again shortly."}

    if _status in ("ready", "error", "idle"):
        _buffer.clear()

    _buffer.append({"image": body.image, "mime_type": body.mime_type})
    _status = "listening"

    if _new_frame_event:
        _new_frame_event.set()
    _new_frame_event = asyncio.Event()

    try:
        await asyncio.wait_for(_new_frame_event.wait(), timeout=THRESHOLD)
        return {
            "status": "listening",
            "frames_received": len(_buffer),
            "message": "Another frame received, waiting for more...",
        }
    except asyncio.TimeoutError:
        return await _process_and_return()


@app.get("/result")
async def get_result():
    return {
        "status": _status,
        "frames_buffered": len(_buffer),
        "result": _result,
    }
