from ara.tools.base import ToolResult


class TestToolResult:
    def test_success(self):
        r = ToolResult(success=True, data={"key": "value"})
        d = r.to_dict()
        assert d["success"] is True
        assert d["data"]["key"] == "value"

    def test_error(self):
        r = ToolResult(success=False, data=None, error="failed")
        d = r.to_dict()
        assert d["success"] is False
        assert d["error"] == "failed"
