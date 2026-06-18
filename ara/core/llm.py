from __future__ import annotations

import json
import logging
from typing import Any

from ara.core.config import AgentConfig
from ara.core.message import Message, Role

logger = logging.getLogger(__name__)


class LLMClient:
    def __init__(self, provider: str = "openai", api_key: str | None = None) -> None:
        self.provider = provider
        self._client: Any = None
        self._api_key = api_key

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client

        if self.provider == "openai":
            from openai import OpenAI
            self._client = OpenAI(api_key=self._api_key)
        elif self.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=self._api_key)
        else:
            raise ValueError(f"unsupported provider: {self.provider}")

        return self._client

    def chat(
        self,
        messages: list[Message],
        config: AgentConfig,
        tools: list[dict[str, Any]] | None = None,
    ) -> Message:
        client = self._get_client()

        if self.provider == "openai":
            return self._chat_openai(client, messages, config, tools)
        return self._chat_anthropic(client, messages, config, tools)

    def _chat_openai(
        self,
        client: Any,
        messages: list[Message],
        config: AgentConfig,
        tools: list[dict[str, Any]] | None,
    ) -> Message:
        kwargs: dict[str, Any] = {
            "model": config.model,
            "messages": [m.to_api_dict() for m in messages],
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
        }
        if tools:
            kwargs["tools"] = tools

        response = client.chat.completions.create(**kwargs)
        choice = response.choices[0]
        msg = choice.message

        tool_calls = None
        if msg.tool_calls:
            tool_calls = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in msg.tool_calls
            ]

        return Message(
            role=Role.ASSISTANT,
            content=msg.content or "",
            tool_calls=tool_calls,
        )

    def _chat_anthropic(
        self,
        client: Any,
        messages: list[Message],
        config: AgentConfig,
        tools: list[dict[str, Any]] | None,
    ) -> Message:
        system = ""
        api_messages = []
        for m in messages:
            if m.role == Role.SYSTEM:
                system = m.content
            else:
                api_messages.append({"role": m.role.value, "content": m.content})

        kwargs: dict[str, Any] = {
            "model": config.model,
            "messages": api_messages,
            "max_tokens": config.max_tokens,
            "temperature": config.temperature,
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [self._convert_tool_anthropic(t) for t in tools]

        response = client.messages.create(**kwargs)

        content_parts = []
        tool_calls = []
        for block in response.content:
            if block.type == "text":
                content_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append({
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": json.dumps(block.input),
                    },
                })

        return Message(
            role=Role.ASSISTANT,
            content="\n".join(content_parts),
            tool_calls=tool_calls or None,
        )

    @staticmethod
    def _convert_tool_anthropic(tool: dict[str, Any]) -> dict[str, Any]:
        fn = tool["function"]
        return {
            "name": fn["name"],
            "description": fn.get("description", ""),
            "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
        }
