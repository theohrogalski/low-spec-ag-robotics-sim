"""In-process Hugging Face ``transformers`` inference with a small open model.

Optional dependency: ``pip install transformers`` (or ``pip install -e .[llm-local]``).
Imported lazily; a clear BackendError(kind='dependency') is raised if absent.

cfg::

    backend: hf_local
    model: Qwen/Qwen2.5-1.5B-Instruct     # 0.5B for very low-spec machines
    max_new_tokens: 256
    gpu: false                            # GPU only via agsim.gpu.device() (and AGSIM_GPU=1)
    torch_threads: 2
    use_native_template_tools: auto       # auto | true | false

Prompting: if the tokenizer's chat template accepts ``tools=`` (Qwen2.5,
Llama-3.1, Mistral templates do), the conversation is rendered natively
(assistant ``tool_calls`` + ``tool`` role messages) and the model answers
with e.g. ``<tool_call>{"name":..,"arguments":..}</tool_call>``. Otherwise
the strict JSON envelope protocol (``normalize.text_tool_instructions``) is
used. Either way the reply is parsed by the shared normaliser (first JSON
objects, schema-validated); malformed output is surfaced in
``AssistantTurn.malformed`` and the agent returns an error tool_result /
retries once with feedback. Decoding is greedy (deterministic).

For tests, pass ``generate_fn(chat_messages, tools_or_None) -> str`` to skip
transformers entirely.
"""
from __future__ import annotations

from typing import Callable

from agsim.control.llm.backends.base import LLMBackend
from agsim.control.llm.normalize import IdGen, build_turn, text_tool_instructions
from agsim.control.llm.types import AssistantTurn, BackendError
from agsim.control.llm.wire import openai_tools, to_openai_messages, to_text_messages
from agsim.core.registry import register

DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


@register("llm_backend", "hf_local")
class HFLocalBackend(LLMBackend):
    name = "hf_local"

    def __init__(self, cfg: dict | None = None, generate_fn: Callable | None = None):
        super().__init__(cfg)
        self._generate_fn = generate_fn or self.cfg.get("generate_fn")
        self._tok = None
        self._model = None
        self._device = None
        self._native: bool | None = {"true": True, "false": False}.get(
            str(self.cfg.get("use_native_template_tools", "auto")).lower())
        self._ids = IdGen("hf")

    @property
    def model(self) -> str:
        return str(self.cfg.get("model", DEFAULT_MODEL))

    def probe(self) -> tuple[bool, str]:
        if self._generate_fn is not None or self._model is not None:
            return True, ""
        import importlib.util
        missing = [m for m in ("torch", "transformers") if importlib.util.find_spec(m) is None]
        if missing:
            return False, (f"hf_local needs {' + '.join(missing)}: `pip install -e .[llm-local]`")
        return True, ""

    # ------------------------------------------------------------ loading
    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as e:
            raise BackendError("hf_local needs Hugging Face transformers: `pip install transformers` "
                               "(or `pip install -e .[llm-local]`)", "dependency") from e
        torch.set_num_threads(int(self.cfg.get("torch_threads", 2)))
        # ---------------- GPU-OPTIONAL SECTION (see agsim/gpu/__init__.py) ----------------
        if self.cfg.get("gpu", False):
            from agsim.gpu import device
            self._device = device()          # CPU unless AGSIM_GPU=1 and a GPU exists
        else:
            self._device = torch.device("cpu")
        # ----------------------------------------------------------------------------------
        self._tok = AutoTokenizer.from_pretrained(self.model)
        self._model = AutoModelForCausalLM.from_pretrained(self.model, torch_dtype="auto").to(self._device)
        self._model.eval()

    def _template_supports_tools(self) -> bool:
        if self._native is not None:
            return self._native
        if self._generate_fn is not None:
            self._native = False
            return False
        try:
            self._tok.apply_chat_template([{"role": "user", "content": "hi"}],
                                          tools=[{"type": "function", "function": {
                                              "name": "t", "description": "d",
                                              "parameters": {"type": "object", "properties": {}}}}],
                                          add_generation_prompt=True, tokenize=False)
            tmpl = getattr(self._tok, "chat_template", "") or ""
            self._native = "tools" in str(tmpl)
        except Exception:  # noqa: BLE001 - any template failure => text mode
            self._native = False
        return self._native

    # ------------------------------------------------------------ prompt
    def render(self, system: str, messages: list[dict], tools: list[dict], native: bool) -> list[dict]:
        """Chat messages handed to the template / generate_fn (unit-tested)."""
        if native:
            return to_openai_messages(system, messages, args_as="dict")
        return to_text_messages(system + "\n\n" + text_tool_instructions(tools), messages)

    def _generate(self, chat: list[dict], tools: list[dict] | None) -> tuple[str, int, int]:
        if self._generate_fn is not None:
            out = self._generate_fn(chat, tools)
            return out, sum(len(m.get("content") or "") for m in chat) // 4, len(out) // 4
        import torch
        kw = {"tools": openai_tools(tools)} if tools else {}
        ids = self._tok.apply_chat_template(chat, add_generation_prompt=True, return_tensors="pt", **kw)
        ids = ids.to(self._device)
        with torch.no_grad():
            out = self._model.generate(ids, max_new_tokens=int(self.cfg.get("max_new_tokens", 256)),
                                       do_sample=False)
        new = out[0, ids.shape[1]:]
        return self._tok.decode(new, skip_special_tokens=True), int(ids.shape[1]), int(new.shape[0])

    def _chat(self, system, messages, tools) -> AssistantTurn:
        if self._generate_fn is None:
            self._load()
        native = self._template_supports_tools()
        chat = self.render(system, messages, tools, native)
        text, n_in, n_out = self._generate(chat, tools if native else None)
        stop = "max_tokens" if n_out >= int(self.cfg.get("max_new_tokens", 256)) else "end_turn"
        return build_turn(text, [], tools=tools, ids=self._ids, stop_reason=stop,
                          usage={"input_tokens": n_in, "output_tokens": n_out}, model=self.model,
                          original_schemas=self.tool_schemas_original)
