import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE = "Qwen/Qwen2.5-7B"          # must be the same base model you trained on
ADAPTER = "user-sim-lora-v6"         # path to the saved folder

tok = AutoTokenizer.from_pretrained(ADAPTER)
IM_START = tok.convert_tokens_to_ids("<|im_start|>")
IM_END = tok.convert_tokens_to_ids("<|im_end|>")

base = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=torch.bfloat16, device_map="auto")
model = PeftModel.from_pretrained(base, ADAPTER)
model.eval()

SYSTEM = ("You are a human being chatting with an AI assistant. You write the human's messages only. "
          "You are a real person: never say you are an AI, a language model, or ChatGPT. "
          "You treat the assistant as a machine and have no patience for small talk, apologies, or feelings. "
          "If it says anything that is not an answer to your request, you get annoyed and tell it to answer the question.")

#generate first prompt such that it isn't a hardcoded response
EXAMPLES = {"answer the question", "wtf...", "wtf", "??", "???", "?", "lol what?!?",
            "that's not what i asked for", "that's not what i asked",
            "no i am a human now please do the task",
            "what are you talking about??", "dont waste my time", "don't waste my time"}

def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9?!.' ]", "", s.lower())).strip()

def is_bad_opener(s):
    n = norm(s)
    return n in EXAMPLES or len(n.split()) < 5

def generate_first(history, tries=30):
    out = ""
    for _ in range(tries):
        out = generate(history, temperature=1.0)
        if not is_bad_opener(out):
            return out
    return out

def generate(history, temperature=1.13):
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in history)
    text += "<|im_start|>human\n"
    #history = [{"role": "system", "content": SYSTEM}]
    inputs = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            #min_new_tokens=80,
            max_new_tokens=120,
            do_sample=True,
            temperature=temperature,
            top_p=0.9,
            repetition_penalty=1.2,
            eos_token_id=[IM_END, IM_START],
            pad_token_id=tok.pad_token_id,
        )
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True).strip()

history = [{"role": "system", "content": SYSTEM},
           {"role": "user", "content": "[START]"}]

print("Type your replies as the 'machine'. 'quit' to stop, 'reset' to restart.\n")
while True:
    prompt = generate_first(history) if len(history) == 1 else generate(history)
    print("\033[34m\nLLM:\033[0m", f"\033[94m{prompt}\033[0m", "\n")
    history.append({"role": "assistant", "content": prompt})
    reply = input("You: ").strip()
    if reply.lower() == "quit":
        break
    if reply.lower() == "reset":
        history = history[:2]
        print("\n--- new conversation ---\n")
        continue
    history.append({"role": "user", "content": reply})