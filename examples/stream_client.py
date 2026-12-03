"""Print a streamed answer from the API as it arrives.

    ailab-api &                                   # in another terminal
    python examples/stream_client.py "How long do I have to request a refund?"

Needs httpx (installed with the dev extra). Set AILAB_URL / AILAB_API_KEY if needed.
"""

import json
import os
import sys

import httpx

url = os.environ.get("AILAB_URL", "http://127.0.0.1:8000") + "/ask/stream"
headers = {"X-API-Key": os.environ["AILAB_API_KEY"]} if os.environ.get("AILAB_API_KEY") else {}
question = " ".join(sys.argv[1:]) or "How long do I have to request a refund?"

with httpx.stream("POST", url, json={"question": question}, headers=headers, timeout=120) as response:
    response.raise_for_status()
    event = None
    for line in response.iter_lines():
        if line.startswith("event: "):
            event = line.removeprefix("event: ")
        elif line.startswith("data: "):
            data = json.loads(line.removeprefix("data: "))
            if event == "sources":
                print(f"[{data['model']}] sources: " + ", ".join(s["doc_id"] for s in data["sources"]))
            elif event == "token":
                print(data["text"], end="", flush=True)
            elif event == "fallback":
                print(f"\n[continuing on {data['model']}]", flush=True)
            elif event == "done":
                print(f"\n\ngrounded={data['grounded']} cited={data['cited']}")
            elif event == "error":
                print(
                    f"\n\n[error: {data['detail']}]"
                    + (" - discard the text above" if data["discard_partial"] else "")
                )
