"""Shared AWS and HTTPS setup for the LangGraph Academy exercises."""

import os
from functools import cache

import truststore

DEFAULT_REGION = "us-east-1"
NOVA_MODEL_ID = "us.amazon.nova-2-lite-v1:0"


@cache
def configure_tls():
    """Verify HTTPS using the operating system's trusted certificates."""
    from botocore import httpsession

    truststore.inject_into_ssl()
    # Botocore keeps its own SSLContext reference even when Truststore is enabled.
    httpsession.SSLContext = truststore.SSLContext


def enable_tracing():
    """Enable course tracing when a LangSmith key is configured."""
    if os.getenv("LANGSMITH_API_KEY"):
        os.environ.setdefault("LANGSMITH_TRACING", "true")
        os.environ.setdefault("LANGSMITH_PROJECT", "langchain-academy")


def _aws_session():
    configure_tls()
    import boto3

    return boto3.Session(
        profile_name=os.getenv("AWS_PROFILE") or None,
        region_name=os.getenv("AWS_REGION") or None,
    )


def chat_model(*, temperature=None):
    session = _aws_session()
    from langchain_aws import ChatBedrockConverse

    region = session.region_name or DEFAULT_REGION
    return ChatBedrockConverse(
        model_id=os.getenv("BEDROCK_CHAT_MODEL_ID") or NOVA_MODEL_ID,
        temperature=temperature,
        client=session.client("bedrock-runtime", region_name=region),
        bedrock_client=session.client("bedrock", region_name=region),
    )


def first_tool_call(message):
    """Keep the first call for graphs that process one memory update per turn."""
    if len(message.tool_calls) <= 1:
        return message
    return message.model_copy(
        update={"content": message.text, "tool_calls": message.tool_calls[:1]}
    )


def search_web(query):
    """Return cited results from Nova Web Grounding using the same AWS profile."""
    session = _aws_session()
    from botocore.config import Config

    region = session.region_name or DEFAULT_REGION
    client = session.client(
        "bedrock-runtime",
        region_name=region if region.startswith(("us-east-", "us-west-")) else DEFAULT_REGION,
        config=Config(read_timeout=120),
    )
    response = client.converse(
        modelId=NOVA_MODEL_ID,
        messages=[
            {
                "role": "user",
                "content": [{"text": f"Search the web and provide cited facts for: {query}"}],
            }
        ],
        toolConfig={"tools": [{"systemTool": {"name": "nova_grounding"}}]},
    )
    results = []
    for block in response["output"]["message"]["content"]:
        grounded = block.get("citationsContent", {})
        text = " ".join(item["text"] for item in grounded.get("content", []))
        for citation in grounded.get("citations", []):
            web = citation.get("location", {}).get("web", {})
            if url := web.get("url"):
                results.append({"url": url, "content": text})
    return results
