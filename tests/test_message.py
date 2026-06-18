from ara.core.message import Message, Role


class TestMessage:
    def test_basic(self):
        m = Message(role=Role.USER, content="hello")
        assert m.role == Role.USER
        assert m.content == "hello"

    def test_to_api_dict(self):
        m = Message(role=Role.ASSISTANT, content="response")
        d = m.to_api_dict()
        assert d["role"] == "assistant"
        assert d["content"] == "response"
        assert "name" not in d

    def test_with_name(self):
        m = Message(role=Role.TOOL, content="result", name="market_data", tool_call_id="123")
        d = m.to_api_dict()
        assert d["name"] == "market_data"
        assert d["tool_call_id"] == "123"

    def test_with_tool_calls(self):
        m = Message(
            role=Role.ASSISTANT,
            content="",
            tool_calls=[{"id": "1", "type": "function", "function": {"name": "test"}}],
        )
        d = m.to_api_dict()
        assert len(d["tool_calls"]) == 1
