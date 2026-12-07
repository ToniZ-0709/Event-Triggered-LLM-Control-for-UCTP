"""Cloudflare Workers AI adapter for the controller decision interface."""

import json
import re

import httpx

from .cloudflare_pool import CloudflarePool, error_codes
from .decision_client import DecisionClient, record_usage

API_BASE_URL = "https://api.cloudflare.com/client/v4/accounts"
LLAMA = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
MISTRAL = "@cf/mistralai/mistral-small-3.1-24b-instruct"
RESPONSE_MODES = {LLAMA: "json_schema", MISTRAL: "prompt_json"}
_JSON_FENCE = re.compile(
    r"^[ \t]*```[ \t]*(?P<language>json)?[ \t]*\r?\n(?P<body>.*?)\r?\n[ \t]*```[ \t]*(?=\r?$)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL,
)
_FENCE_LINE = re.compile(r"^[ \t]*(?:`{3,}|~{3,})", re.MULTILINE)


class CloudflareDecisionClient(DecisionClient):
    provider = "cloudflare"
    api = "workers_ai_run"
    api_base_url = API_BASE_URL

    def __init__(self, model: str, timeout_seconds: float = 60.0,
                 max_output_tokens: int = 4096, *, free_tier_confirmed: bool = False,
                 min_request_interval_seconds: float = 10.0, max_input_characters: int = 60_000,
                 pool: CloudflarePool | None = None, transport: httpx.BaseTransport | None = None):
        if model not in RESPONSE_MODES:
            raise ValueError("Cloudflare model must be one of: " + ", ".join(RESPONSE_MODES))
        self.response_mode = RESPONSE_MODES[model]
        super().__init__(model, timeout_seconds, max_output_tokens, free_tier_confirmed=free_tier_confirmed,
                         min_request_interval_seconds=min_request_interval_seconds,
                         max_input_characters=max_input_characters,
                         load_pool=CloudflarePool if pool is None else lambda: pool, transport=transport)

    def system_prompt(self, prompt, schema):
        if self.model == MISTRAL:
            encoded = json.dumps(schema, sort_keys=True, separators=(",", ":"))
            prompt += (" Return exactly one JSON object matching this schema, without Markdown "
                       "or extra text: " + encoded)
        return prompt

    def request_body(self, prompt, body, schema):
        request = {
            "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": body}],
            "max_tokens": self.max_output_tokens, "stream": False,
        }
        if self.response_mode == "json_schema":
            request["response_format"] = {"type": "json_schema", "json_schema": schema}
        return request

    def send_once(self, request, credential, timeout):
        return self.client.post(f"{API_BASE_URL}/{credential.account_id}/ai/run/{self.model}",
                                headers={"Authorization": f"Bearer {credential.token}"},
                                json=request, timeout=timeout)

    def response_result(self, envelope):
        if not isinstance(envelope, dict) or envelope.get("success") is False:
            return None
        result = envelope.get("result")
        return result if isinstance(result, dict) else None

    def raw_answer(self, result):
        return result.get("response")

    def response_answer(self, response, record):
        from itc2019.llm import _json_pairs

        if not response.is_success:
            codes = error_codes(response)
            if codes:
                record["provider_error_codes"] = sorted(codes)
            if self.response_mode == "json_schema" and "json mode couldn't be met" in response.text.lower():
                record["status"] = "invalid_schema"
            else:
                self.blocked_reason = ("api_billing_required" if response.status_code == 402 or 5035 in codes
                                       else "api_configuration_error")
                record["status"] = self.blocked_reason
            return None

        envelope = json.loads(response.content, object_pairs_hook=_json_pairs)
        result = self.response_result(envelope)
        if result is None:
            record["status"] = "api_error"
            return None
        record_usage(record, result.get("usage"), {
            "input_tokens": "prompt_tokens", "output_tokens": "completion_tokens",
            "total_tokens": "total_tokens",
        })
        answer = self.raw_answer(result)
        if self.model == MISTRAL and isinstance(answer, str):
            text = answer.strip()
            fenced = _JSON_FENCE.search(text)
            if fenced and len(_FENCE_LINE.findall(text)) == 2:
                outside = text[:fenced.start()].strip() + text[fenced.end():].strip()
                if not outside:
                    record["response_normalization"] = "markdown_json_fence"
                    return fenced["body"]
                if fenced["language"] and not any(char in outside for char in "{}"):
                    record["response_normalization"] = "markdown_json_fence_with_prose"
                    return fenced["body"]
        return answer
