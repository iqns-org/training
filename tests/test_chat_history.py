import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

fake_torch = types.ModuleType("torch")
fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)
fake_torch.float16 = "float16"
fake_torch.float32 = "float32"
fake_torch.device = lambda value: value
fake_torch.inference_mode = lambda: types.SimpleNamespace(__enter__=lambda self: None, __exit__=lambda self, exc_type, exc, tb: None)

fake_peft = types.ModuleType("peft")
fake_peft.PeftModel = object

fake_transformers = types.ModuleType("transformers")
fake_transformers.AutoModelForCausalLM = object
fake_transformers.AutoTokenizer = object

fake_fastapi = types.ModuleType("fastapi")
fake_fastapi.FastAPI = object
fake_fastapi.Response = object
fake_fastapi.HTTPException = type("HTTPException", (Exception,), {})
fake_fastapi.HTMLResponse = str

fake_fastapi_responses = types.ModuleType("fastapi.responses")
fake_fastapi_responses.HTMLResponse = str

fake_pydantic = types.ModuleType("pydantic")
fake_pydantic.BaseModel = object
fake_pydantic.Field = lambda default_factory=None, **kwargs: default_factory

fake_uvicorn = types.ModuleType("uvicorn")
fake_uvicorn.run = lambda *args, **kwargs: None

sys.modules.setdefault("torch", fake_torch)
sys.modules.setdefault("peft", fake_peft)
sys.modules.setdefault("transformers", fake_transformers)
sys.modules.setdefault("fastapi", fake_fastapi)
sys.modules.setdefault("fastapi.responses", fake_fastapi_responses)
sys.modules.setdefault("pydantic", fake_pydantic)
sys.modules.setdefault("uvicorn", fake_uvicorn)

from src.serve_llm import build_chat_messages, format_chatml, normalize_chat_messages

# The fakes above exist ONLY so `src.serve_llm` imports without the heavy
# stack (torch/peft/transformers/fastapi/pydantic/uvicorn). Leaving them in
# sys.modules poisons every LATER test module in the session: the 2026-12-13
# full-suite collection died in test_merge.py because safetensors.torch
# imported the FAKE torch and hit `AttributeError: module 'torch' has no
# attribute 'int64'`. serve_llm holds its own references after import (the
# three functions under test are pure — no call-time torch), so removing
# the fakes here is safe for THIS module; later imports see the real
# environment (or an honest ImportError, which is the correct signal).
_FAKE_MODULES = {
    "torch": fake_torch,
    "peft": fake_peft,
    "transformers": fake_transformers,
    "fastapi": fake_fastapi,
    "fastapi.responses": fake_fastapi_responses,
    "pydantic": fake_pydantic,
    "uvicorn": fake_uvicorn,
}
for _name, _fake in _FAKE_MODULES.items():
    if sys.modules.get(_name) is _fake:
        del sys.modules[_name]


def test_build_chat_messages_keeps_history_and_appends_new_prompt():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]

    messages = build_chat_messages(history=history, prompt="what now")

    assert messages == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "user", "content": "what now"},
    ]

    rendered = format_chatml(messages)
    assert "<|im_start|>user\nhi<|im_end|>\n" in rendered
    assert "<|im_start|>assistant\nhello<|im_end|>\n" in rendered
    assert rendered.endswith("<|im_start|>assistant\n")


def test_normalize_chat_messages_accepts_browser_payload_shape():
    history = [
        {"id": "m-1", "role": "user", "text": "hi"},
        {"id": "m-2", "role": "model", "text": "hello"},
    ]

    normalized = normalize_chat_messages(history)

    assert normalized == [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
