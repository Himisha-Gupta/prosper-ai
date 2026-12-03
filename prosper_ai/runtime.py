"""Open the shared services used by the command-line app and evaluation."""

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.store.postgres.aio import AsyncPostgresStore

from .workflow import build_workflow


class ProsperRuntime:
    def __init__(self, llm, judge, tools, store, checkpointer):
        self.llm = llm
        self.judge = judge
        self.tools = tools
        self.store = store
        self.checkpointer = checkpointer

    def workflow(self, user_id, *, improved=True, receipt_path=None):
        return build_workflow(
            self.llm,
            self.judge,
            self.tools,
            self.store,
            self.checkpointer,
            user_id,
            improved=improved,
            receipt_path=receipt_path,
        )


@asynccontextmanager
async def open_runtime():
    load_dotenv()
    required = ("GOOGLE_API_KEY", "GROQ_API_KEY", "PROSPER_DATABASE_URL")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise ValueError(f"Set these environment variables first: {', '.join(missing)}")

    llm = ChatGoogleGenerativeAI(
        model=os.getenv("PROSPER_GEMINI_MODEL", "gemini-3.6-flash"),
        temperature=0,
        timeout=60,
        max_retries=1,
    )
    judge = ChatGroq(
        model=os.getenv("PROSPER_JUDGE_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        max_tokens=1200,
        max_retries=0,
    )
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        output_dimensionality=1536,
    )
    client = MultiServerMCPClient(
        {
            "prosper": {
                "transport": "stdio",
                "command": sys.executable,
                "args": ["-m", "prosper_ai.mcp_server"],
            }
        }
    )
    tools = await client.get_tools()
    state_path = Path(os.getenv("PROSPER_STATE_PATH", ".prosper/state.sqlite"))
    state_path.parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(state_path)) as checkpointer:
        async with AsyncPostgresStore.from_conn_string(
            os.environ["PROSPER_DATABASE_URL"],
            index={"dims": 1536, "embed": embeddings, "fields": ["name"]},
        ) as store:
            await store.setup()
            yield ProsperRuntime(llm, judge, tools, store, checkpointer)
