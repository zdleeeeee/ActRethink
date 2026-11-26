"""Application-independent prefix transport contract checks."""

import importlib.util
from pathlib import Path
import unittest

path = (
    Path(__file__).resolve().parents[1]
    / "qwen3.5-weihao-history_reasoning_1004/context_protocol.py"
)
spec = importlib.util.spec_from_file_location("context_protocol", path)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class Tests(unittest.TestCase):
    def test_arbitrary_text_prefix_not_application_json(self):
        text = "任意领域的稳定控制文本"
        messages = [{"role": "user", "content": [{"type": "text", "text": text}]}]
        self.assertEqual(
            m.parse_context({"reset": True, "persistent_user_prefix": text}, messages),
            text,
        )
        self.assertIsNone(m.parse_context(None, messages))

    def test_invalid_declarations_are_rejected_before_session_mutation(self):
        messages = [{"role": "user", "content": [{"type": "text", "text": "declared"}]}]
        for value in (
            {"reset": True, "persistent_user_prefix": "different"},
            {"reset": False, "persistent_user_prefix": "declared"},
            {"reset": True, "persistent_user_prefix": ""},
            [],
            {"reset": True, "persistent_user_prefix": "declared", "segment_id": 1},
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                m.parse_context(value, messages)
        with self.assertRaises(ValueError):
            m.parse_context(
                {"reset": True, "persistent_user_prefix": "declared"},
                messages,
                stream=True,
            )

    def test_client_capability_check_and_metadata_serialization(self):
        import sys, json
        from unittest.mock import Mock

        sys.path.insert(0, str(path.parents[1] / "evaluation-main"))
        from eval.genshin.model_client import GenshinModelClient

        client = GenshinModelClient("http://localhost/v1/chat/completions", "test")
        client._session = Mock()
        response = Mock(content=b'{"choices":[{"message":{"content":"ok"}}]}')
        client._session.post.return_value = response
        context = {"reset": True, "persistent_user_prefix": "arbitrary text"}
        with self.assertRaises(RuntimeError):
            client.complete([], context=context)
        client._session.post.assert_not_called()
        client.server_health = {"context_protocol": m.PROTOCOL}
        self.assertEqual(client.complete([], context=context), "ok")
        payload = json.loads(client._session.post.call_args.kwargs["data"])
        self.assertEqual(payload["context"], context)
        client.complete([])
        self.assertNotIn(
            "context", json.loads(client._session.post.call_args.kwargs["data"])
        )


if __name__ == "__main__":
    unittest.main()
