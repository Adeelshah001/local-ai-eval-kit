import json
import time
import requests

API_URL = "http://127.0.0.1:10100/inference/v1/chat/completions"
MODEL = "liquid-lfm3-1.7b"  # Match the model name shown in your local server
REQUIRED_KEYS = {"category", "summary"}

with open("prompts.json", encoding="utf-8") as f:
    prompts = json.load(f)

passed = 0
cat_ok = 0
for item in prompts:
    t0 = time.time()
    payload = {
        "model": MODEL,
        "temperature": 0,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a ticket triage bot. Do NOT answer the user's question. "
                    "Reply ONLY with raw JSON containing two keys: "
                    '"category" (bug, billing, or feedback) and "summary" (a short description of what the user wants in under 12 words).'
                ),
            },
            {"role": "user", "content": item["text"]},
        ],
    }
    resp = requests.post(API_URL, json=payload, timeout=60)
    resp.raise_for_status()
    reply = resp.json()["choices"][0]["message"]["content"].strip()
    elapsed = round(time.time() - t0, 2)

    try:
        data = json.loads(reply)
        ok = REQUIRED_KEYS.issubset(data.keys())
        correct = ok and (data.get("category") == item["expected"])
    except json.JSONDecodeError:
        ok = False
        correct = False

    passed += int(ok)
    cat_ok += int(correct)
    print(f"Prompt {item['id']}: JSON={'PASS' if ok else 'FAIL'} | CAT={'PASS' if correct else 'FAIL'} ({elapsed}s) -> {reply}")

print(f"\nJSON valid: {passed}/{len(prompts)} | Category accuracy: {cat_ok}/{len(prompts)}")