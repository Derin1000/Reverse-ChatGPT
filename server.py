"""Serves the chat page and runs the model.

Run the real model:   MODEL_PATH=user-sim-merged uvicorn server:app --host 0.0.0.0 --port 8000
Or base + adapter:    BASE=Qwen/Qwen2.5-7B ADAPTER=user-sim-lora-v6 uvicorn server:app --host 0.0.0.0 --port 8000
Try the page with no GPU:  MOCK=1 uvicorn server:app --port 8000

Use a single worker: each worker process would load its own copy of the model.
"""
import asyncio
import os
import random
import re
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

HERE = Path(__file__).parent
MOCK = os.environ.get("MOCK") == "1"
MODEL_PATH = os.environ.get("MODEL_PATH", "user-sim-merged")
BASE = os.environ.get("BASE")
ADAPTER = os.environ.get("ADAPTER")

MAX_WAITING = int(os.environ.get("MAX_WAITING", 8))   # requests allowed to queue before we answer 429
MAX_HISTORY = 12                                      # most recent messages sent to the model
MAX_CHARS = 4000                                      # per message

# Must match the system prompt used in training, word for word.
SYSTEM = ("You are a human being chatting with an AI assistant. You write the human's messages only. "
          "You are a real person: never say you are an AI, a language model, or ChatGPT. "
          "You treat the assistant as a machine and have no patience for small talk, apologies, or feelings. "
          "If it says anything that is not an answer to your request, you get annoyed and tell it to answer the question.")

app = FastAPI()
lock = asyncio.Lock()   # the model handles one request at a time
waiting = 0


class Message(BaseModel):
    role: str
    content: str


class Body(BaseModel):
    messages: list[Message] = []


def clean_out(s: str) -> str:
    s = re.sub(r"\s*\d+\s*/\s*\d+\s*$", "", s).replace("[END]", "")
    return s.strip()


if MOCK:
    import time

    CANNED = [
        "Can you explain how a binary search tree works? Also write it in Rust, and make it sound professional. Do you understand?",
        "That is not what I asked. Answer the question.",
        "I want you to act like a personal trainer and also my lawyer. Give me a diet plan I can use in court.",
        "Why is this taking so long? Just give me the output.",
        "Write a poem about spreadsheets, but explain it like I'm five. Please be as detailed as possible.",
    ]

    def generate(history, opener):
        time.sleep(0.8)
        return random.choice(CANNED)
else:
    
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_cuda = torch.cuda.is_available()

    if use_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        load_kwargs = {
            "device_map": {"": 0},
            "dtype": dtype,
        }
    else:
        dtype = torch.float32
        load_kwargs = {
            "device_map": "cpu",
            "dtype": dtype,
        }

    # Enable 4-bit quantization when QUANT=4bit
    if os.environ.get("QUANT") == "4bit":
        if not use_cuda:
            raise RuntimeError("4-bit loading requires CUDA.")

        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        )

    print(
        "CUDA:", use_cuda,
        "| dtype:", dtype,
        "| 4bit:", "quantization_config" in load_kwargs,
    )

    if BASE and ADAPTER:
        from peft import PeftModel

        # Load tokenizer from the BASE model, not the adapter
        tok = AutoTokenizer.from_pretrained(BASE)

        model = AutoModelForCausalLM.from_pretrained(
            BASE,
            use_kernels=False,
            **load_kwargs,
        )

        model = PeftModel.from_pretrained(model, ADAPTER)

    else:
        tok = AutoTokenizer.from_pretrained(MODEL_PATH)

        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            use_kernels=False,
            **load_kwargs,
        )

    model.eval()
    print("Model loaded successfully on:", model.device)

    IM_START = tok.convert_tokens_to_ids("<|im_start|>")
    IM_END = tok.convert_tokens_to_ids("<|im_end|>")

    def generate(history, opener):
        msgs = [{"role": "system", "content": SYSTEM}] + history
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        text += "<|im_start|>human\n"
        x = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **x,
                #min_new_tokens=20,
                max_new_tokens= 120,
                do_sample=True,
                temperature=1.13,
                top_p=1.0,
                min_p=0.05,
                repetition_penalty=1.2,
                eos_token_id=[IM_END, IM_START],
                pad_token_id=tok.pad_token_id,
            )
        return clean_out(tok.decode(out[0][x.input_ids.shape[1]:], skip_special_tokens=True))


@app.post("/api/next")
async def next_message(body: Body):
    """Takes the conversation so far, returns the next message from the model (speaking as the human)."""
    global waiting
    history = [
        {"role": m.role, "content": m.content[:MAX_CHARS]}
        for m in body.messages
        if m.role in ("human", "ai") and m.content.strip()
    ][-MAX_HISTORY:]
    # The model writes as "human", so the last message must not be its own.
    if history and history[-1]["role"] == "human":
        return JSONResponse({"error": "last message must be from the user"}, status_code=400)

    if waiting >= MAX_WAITING:
        return JSONResponse({"error": "busy"}, status_code=429)
    waiting += 1
    try:
        async with lock:
            reply = await run_in_threadpool(generate, history, not history)
    finally:
        waiting -= 1
    return {"reply": reply}


@app.get("/")
async def index():
    return FileResponse(HERE / "index.html")
