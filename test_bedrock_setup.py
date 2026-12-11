import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from botocore.stub import Stubber
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from academy_support import NOVA_MODEL_ID, chat_model, first_tool_call, search_web


class Answer(BaseModel):
    value: int


class BedrockSetupTests(unittest.TestCase):
    def setUp(self):
        config_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        config = config_dir / "config"
        credentials = config_dir / "credentials"
        config.write_text("[profile academy-test]\nregion = us-west-2\n")
        credentials.write_text(
            "[academy-test]\naws_access_key_id = test-profile\n"
            "aws_secret_access_key = test-secret\n"
        )
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "AWS_PROFILE": "academy-test",
                    "AWS_CONFIG_FILE": str(config),
                    "AWS_SHARED_CREDENTIALS_FILE": str(credentials),
                    "AWS_ACCESS_KEY_ID": "different-environment-key",
                    "AWS_SECRET_ACCESS_KEY": "different-environment-secret",
                },
                clear=True,
            )
        )

    def test_chat_uses_the_selected_profile_and_region(self):
        with patch.dict(
            os.environ,
            {
                "AWS_REGION": "us-east-2",
                "BEDROCK_CHAT_MODEL_ID": "us.anthropic.claude-sonnet-4-6",
            },
        ):
            model = chat_model()
        self.assertEqual(model.model_id, "us.anthropic.claude-sonnet-4-6")
        for client in (model.client, model.bedrock_client):
            self.assertEqual(client.meta.region_name, "us-east-2")
            self.assertEqual(client._request_signer._credentials.access_key, "test-profile")

    def test_sso_profile_uses_the_aws_sso_provider(self):
        Path(os.environ["AWS_CONFIG_FILE"]).write_text(
            "[profile academy-test]\n"
            "region = us-west-2\n"
            "sso_start_url = https://academy-test.awsapps.com/start\n"
            "sso_region = us-east-1\n"
            "sso_account_id = 123456789012\n"
            "sso_role_name = BedrockDeveloper\n"
        )
        model = chat_model()
        for client in (model.client, model.bedrock_client):
            self.assertEqual(client._request_signer._credentials.method, "sso")

    def test_structured_output_with_nova(self):
        model = chat_model()
        self.assertEqual(model.model_id, NOVA_MODEL_ID)
        self.assertEqual(model.client.meta.region_name, "us-west-2")
        with Stubber(model.client) as stub:
            stub.add_response(
                "converse",
                {
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "toolUse": {
                                        "toolUseId": "tooluse_answer",
                                        "name": "Answer",
                                        "input": {"value": 42},
                                    }
                                }
                            ],
                        }
                    },
                    "stopReason": "tool_use",
                    "usage": {"inputTokens": 10, "outputTokens": 4, "totalTokens": 14},
                    "metrics": {"latencyMs": 20},
                },
            )
            self.assertEqual(model.with_structured_output(Answer).invoke("Give me 42").value, 42)

    def test_web_grounding_keeps_sources(self):
        model = chat_model()
        with Stubber(model.client) as stub:
            stub.add_response(
                "converse",
                {
                    "output": {
                        "message": {
                            "role": "assistant",
                            "content": [
                                {
                                    "citationsContent": {
                                        "content": [{"text": "LangGraph runs stateful workflows."}],
                                        "citations": [
                                            {"location": {"web": {"url": "https://docs.langchain.com/"}}}
                                        ],
                                    }
                                }
                            ],
                        }
                    },
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 12, "outputTokens": 10, "totalTokens": 22},
                    "metrics": {"latencyMs": 20},
                },
                {
                    "modelId": NOVA_MODEL_ID,
                    "messages": [{
                        "role": "user",
                        "content": [{"text": "Search the web and provide cited facts for: LangGraph"}],
                    }],
                    "toolConfig": {"tools": [{"systemTool": {"name": "nova_grounding"}}]},
                },
            )
            with patch("boto3.Session.client", return_value=model.client):
                self.assertEqual(
                    search_web("LangGraph"),
                    [{"url": "https://docs.langchain.com/", "content": "LangGraph runs stateful workflows."}],
                )

    def test_memory_router_sends_one_tool_call(self):
        response = AIMessage(
            content=[{"type": "text", "text": "I will remember that."}, {"type": "tool_use", "id": "one"}],
            tool_calls=[
                {"name": "UpdateMemory", "args": {"update_type": kind}, "id": call_id}
                for kind, call_id in (("user", "one"), ("todo", "two"))
            ],
        )
        result = first_tool_call(response)
        self.assertEqual(result.content, "I will remember that.")
        self.assertEqual(result.tool_calls, response.tool_calls[:1])
        self.assertEqual(len(response.tool_calls), 2)


class NotebookSetupTests(unittest.TestCase):
    def test_diagram_notebooks_configure_tls_before_rendering(self):
        for path in Path(__file__).parent.glob("module-*/*.ipynb"):
            notebook = json.loads(path.read_text())
            sources = [
                "".join(cell["source"])
                for cell in notebook["cells"]
                if cell["cell_type"] == "code"
            ]
            with self.subTest(notebook=path.name):
                if any("draw_mermaid_png(" in source for source in sources):
                    self.assertIn("configure_tls()", sources[0])
                for source in sources:
                    self.assertNotIn("OPENAI_API_KEY", source)
                    self.assertNotIn("TAVILY_API_KEY", source)


if __name__ == "__main__":
    unittest.main()
