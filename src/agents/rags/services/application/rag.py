from src.agents.rags.cache.semantic_cache import semantic_cache_llms
from src.agents.rags.services.domain.generator import RestApiGeneratorService, SSEGeneratorService
from src.agents.rags.services.domain.summarize import SummarizeService
from langchain.tools import StructuredTool
from langchain_openai import ChatOpenAI
from src.config.rag_settings import SETTINGS
from src.agents.rags.infrastructure.vector_stores.chroma_client import ChromaClientService
from src.agents.rags.schemas.domain.retrieval import SearchArgs

from langfuse.langchain import CallbackHandler
from langfuse import get_client
from nemoguardrails import LLMRails
import json
import asyncio
from cachetools import TTLCache
from src.agents.rags.utils.text_processing import is_guardrails_error
from src.agents.rags.utils.logger import get_logger

logger = get_logger(__name__)

# TTL Cache for session history (e.g., 5 mins TTL, up to 1000 sessions)
session_history_cache = TTLCache(maxsize=1000, ttl=300)

class Rag:
    def __init__(self):
        self.llm = ChatOpenAI(**SETTINGS.llm_config)
        self.chroma_client = ChromaClientService()
        self.langfuse_handler = CallbackHandler()
        self.langfuse = get_client()

        # Define search tool
        self.search_tool = StructuredTool.from_function(
            name="search_docs",
            description=(
                "Retrieve documents from Chroma.\n"
                "Args:\n"
                "    query (str): the query.\n"
                "    top_k (int): the number of documents to retrieve.\n"
                "    with_score (bool): whether to include similarity scores.\n"
                "    metadata_filter (dict): filter by metadata.\n"
            ),
            func=self.chroma_client.retrieve_vector,
            args_schema=SearchArgs,
        )

        # Define tools dictionary
        self.tools = {"search_docs": self.search_tool}

        # Bind tools to LLM
        self.llm_with_tools = self.llm.bind_tools(list(self.tools.values()))

        # Initialize services
        self.rest_generator_service = RestApiGeneratorService(
            llm_with_tools=self.llm_with_tools,
            tools=self.tools,
            langfuse_handler=self.langfuse_handler,
        )
        self.sse_generator_service = SSEGeneratorService(
            llm_with_tools=self.llm_with_tools,
            tools=self.tools,
            langfuse_handler=self.langfuse_handler,
        )

        self.summarize_service = SummarizeService(
            langfuse_handler=self.langfuse_handler,
        )

    async def get_session_history(self, session_id: str | None = None) -> list[dict]:
        """Lấy chat history từ Langfuse dựa trên cấu trúc trace thực tế. Async wrapper."""
        if not session_id:
            return []

        # Check in-memory cache first to prevent frequent DB hits
        if session_id in session_history_cache:
            return session_history_cache[session_id]

        try:
            # Run the synchronous Langfuse API call in a thread pool
            def _fetch_history():
                traces_in_session = self.langfuse.api.trace.list(
                    session_id=session_id, limit=20  # Reduced from 100
                )
                sorted_traces = sorted(traces_in_session.data, key=lambda x: x.timestamp)
                chat_history = []
                for trace in sorted_traces:
                    ai_answer = ""
                    user_question = ""
                    if isinstance(trace.output, str):
                        ai_answer = trace.output
                    elif isinstance(trace.output, dict):
                        ai_answer = trace.output.get("content", "") or trace.output.get("response", "")
                    if isinstance(trace.input, dict):
                        user_question = trace.input.get("question", "")
                    if user_question and ai_answer:
                        chat_history.extend([
                            {"role": "user", "content": user_question},
                            {"role": "assistant", "content": ai_answer},
                        ])
                max_pairs = 6
                return chat_history[-(max_pairs * 2):]

            chat_history = await asyncio.to_thread(_fetch_history)
            
            # Update cache
            session_history_cache[session_id] = chat_history
            return chat_history

        except Exception as e:
            logger.error(f"Error fetching chat history from Langfuse: {e}")
            return []
            
    def _build_guardrails_messages(self, question: str, session_id: str, user_id: str) -> list[dict]:
        """Tạo context messages chung cho guardrails"""
        return [
            {
                "role": "context",
                "content": {"session_id": session_id, "user_id": user_id},
            },
            {"role": "user", "content": question},
        ]

    @semantic_cache_llms.cache(namespace="pre-cache")
    async def get_response(
        self,
        question: str,
        session_id: str | None = None,
        user_id: str | None = None,
        guardrails: LLMRails | None = None,
    ):
        with self.langfuse.start_as_current_span(
            name="get_restapi_response",
            input={"question": question, "session_id": session_id, "user_id": user_id},
        ) as span:
            self.langfuse.update_current_trace(session_id=session_id, user_id=user_id)

            chat_history = await self.get_session_history(session_id)
            logger.info(f"Retrieved chat history length: {len(chat_history)}")

            # ———— Nếu có Guardrails thì dùng nó ————
            if guardrails:
                messages = self._build_guardrails_messages(question, session_id, user_id)
                # Guardrails tự động chạy input→dialog→output rails
                # KHÔNG trace guardrails.generate_async để tránh lưu config phức tạp
                result = await guardrails.generate_async(prompt=messages)

                if is_guardrails_error(result):
                    blocked_response = "I'm sorry, but I cannot provide a response to that request. The content was blocked by our safety guidelines."
                    span.update(output=blocked_response)
                    return blocked_response

                response = str(result)
                span.update(output=response)
                return response

            # ———— Fallback: chạy RAG thường ————
            rag_output = await self.rest_generator_service.generate(
                question=question,
                chat_history=chat_history,
                session_id=session_id,
                user_id=user_id,
            )

            span.update(output=rag_output)
            return rag_output

    # ----------------------------------------------SSE----------------------------------------------
    @semantic_cache_llms.cache(namespace="pre-cache")
    async def get_sse_response(
        self,
        question: str,
        session_id: str,
        user_id: str,
        guardrails: LLMRails | None = None,
    ):
        with self.langfuse.start_as_current_span(
            name="get_sse_response",
            input={"question": question, "session_id": session_id, "user_id": user_id},
        ) as span:
            self.langfuse.update_current_trace(session_id=session_id, user_id=user_id)
            chat_history = await self.get_session_history(session_id)

            # ———— CHECK INPUT RAILS TRƯỚC KHI GỌI LLM ————
            if guardrails:
                messages = self._build_guardrails_messages(question, session_id, user_id)

                # Chỉ check input rails
                input_check_result = await guardrails.generate_async(
                    messages=messages,
                    options={"rails": ["input"]},  # CHỈ CHẠY INPUT RAILS
                )

                # Access the response attribute which contains the list of messages
                response_messages = input_check_result.response
                logger.info(f"Response messages: {response_messages}")

                # Check if there's an assistant message indicating blocking
                assistant_message = None
                for msg in response_messages:
                    if msg.get("role") == "assistant":
                        assistant_message = msg.get("content")
                        break

                # Lấy câu trả lời mặc định khi bị chặn từ config để so sánh
                default_cant_respond = "I'm sorry, I can't respond to that."

                if assistant_message and default_cant_respond in assistant_message:
                    # Input bị block hoàn toàn
                    yield f"{json.dumps(assistant_message)}\n\n"
                    span.update(output="Request blocked by input guardrails")
                    return

                # Nếu không bị block, tìm user message để kiểm tra có bị alter không
                user_message_content = None
                for msg in response_messages:
                    if msg.get("role") == "user":
                        user_message_content = msg.get("content")
                        break

                # Input bị alter, dùng input đã được alter : Chỉ khi bật Private AI Integration thì mới dùng input đã được alter
                if user_message_content and user_message_content != question:
                    logger.info(f"Input altered from '{question}' to '{user_message_content}'")
                    question = user_message_content

            # Tạo async generator cho external LLM streaming
            async def rag_token_generator(question, chat_history, session_id, user_id):
                """External generator sử dụng generator_service để tạo tokens"""
                async for message in self.sse_generator_service.generate_stream(
                    question=question,
                    chat_history=chat_history.copy(),
                    session_id=session_id,
                    user_id=user_id,
                ):
                    yield message

            # ———— Nếu có Guardrails thì dùng external generator ————
            if guardrails:
                messages = self._build_guardrails_messages(question, session_id, user_id)

                is_blocked = False
                full_response = ""
                # Sử dụng external generator với guardrails
                async for chunk in guardrails.stream_async(
                    messages=messages,
                    generator=rag_token_generator(
                        question, chat_history, session_id, user_id
                    ),
                ):
                    full_response += chunk

                    # Check if this chunk indicates blocking
                    if is_guardrails_error(chunk):
                        is_blocked = True
                        error_message = "I'm sorry, but I cannot provide a response to that request."
                        yield f"{json.dumps(error_message)}\n\n"
                        break
                    else:
                        yield f"{json.dumps(chunk)}\n\n"

                if not is_blocked:
                    span.update(output=full_response)
                else:
                    span.update(output="Request blocked by guardrails")
                return

            # ———— Nếu không có Guardrails, streaming trực tiếp ————
            full_response = ""
            async for message in rag_token_generator(
                question, chat_history, session_id, user_id
            ):
                full_response += message
                yield f"{json.dumps(message)}\n\n"

            span.update(output=full_response)


rag_service = Rag()
