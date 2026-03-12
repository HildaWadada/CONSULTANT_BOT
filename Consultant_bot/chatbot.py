"""
Tech Career Consultant Bot - Main Agent Module
Features: Multi-model (OpenAI/Anthropic/Google), ChromaDB personalization, multilanguage
"""

import json
from typing import Optional

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import create_react_agent

from utils.config import config, logger, rate_limited, estimate_tokens
from utils.rag_engine import RAGEngine
from utils.model_manager import (
    build_llm, estimate_cost_multi,
    DEFAULT_PROVIDER, DEFAULT_MODEL, PROVIDERS
)
from utils.language_manager import get_response_language_instruction
from utils.personalization import (
    save_conversation_turn, build_personalized_context, save_user_preference
)
from tools.career_tools import ALL_TOOLS


class CareerConsultantBot:
    def __init__(self, provider: str = DEFAULT_PROVIDER,
                 model_id: str = DEFAULT_MODEL,
                 api_key: Optional[str] = None,
                 openai_key: Optional[str] = None):
        """
        Args:
            provider:   'openai' | 'anthropic' | 'google'
            model_id:   Model string for the chosen provider
            api_key:    API key for the chosen provider
            openai_key: Always pass OpenAI key too — used for RAG embeddings
        """
        self.provider    = provider
        self.model_id    = model_id
        self.api_key     = api_key or config.OPENAI_API_KEY
        self.openai_key  = openai_key or config.OPENAI_API_KEY  # embeddings always use OpenAI
        self.language    = "en"

        self.rag_engine  = RAGEngine(api_key=self.openai_key)
        self.agent       = None
        self.llm         = None

        self.conversation_history: list = []
        self.current_user_id:  Optional[int] = None
        self.current_profile:  dict = {}

        self.session_stats = {
            "total_queries": 0, "total_input_tokens": 0,
            "total_output_tokens": 0, "total_cost_usd": 0.0,
            "tool_calls_made": 0, "sources_retrieved": 0,
            "provider": provider, "model": model_id,
        }
        self.is_initialized = False

    # ── Setters ───────────────────────────────────────────────────────────────
    def set_user(self, user_id: int, profile: dict):
        self.current_user_id = user_id
        self.current_profile = profile
        logger.info(f"Bot user context set: user_id={user_id}")

    def set_language(self, lang_code: str):
        self.language = lang_code
        logger.info(f"Bot language → {lang_code}")

    # ── Initialization ────────────────────────────────────────────────────────
    def initialize(self) -> tuple:
        try:
            # RAG always uses OpenAI embeddings
            rag_ok = self.rag_engine.initialize()
            if not rag_ok:
                return False, "Failed to initialize knowledge base. Check your OpenAI API key."

            # Build LLM for chosen provider
            self.llm = build_llm(
                provider=self.provider,
                model_id=self.model_id,
                api_key=self.api_key,
                temperature=config.TEMPERATURE,
                max_tokens=config.MAX_TOKENS,
            )

            self.agent = create_react_agent(model=self.llm, tools=ALL_TOOLS)

            self.is_initialized = True
            provider_label = PROVIDERS[self.provider]["display_name"]
            logger.info(f"Bot initialized: {provider_label} / {self.model_id}")
            return True, f"Ready! Using {provider_label} — {self.model_id}"

        except Exception as e:
            logger.error(f"Bot init failed: {e}")
            return False, f"Initialization error: {str(e)}"

    # ── Prompt building ───────────────────────────────────────────────────────
    def _build_system_prompt(self, rag_context: str, personal_context: str) -> str:
        lang_instruction = get_response_language_instruction(self.language)

        personalization_block = ""
        if personal_context:
            personalization_block = f"""
## User Profile & Memory:
{personal_context}
Use this profile to personalize EVERY response. Address them by name, tailor salaries
to their location, and align advice with their specific target role and goals.
"""

        return f"""You are CareerNavigator AI, an elite career consultant with deep expertise in:
- Global job market trends and WEF Future of Jobs data
- Career transitions, skill development, and strategic career planning
- Salary negotiation, resume optimization, and interview preparation
- Tech, finance, healthcare, creative, and business career paths
{personalization_block}
## Your Approach
1. Evidence-Based: Ground advice in the retrieved knowledge base context
2. Actionable: Give concrete next steps, not vague platitudes
3. Personalized: Use the user profile above to tailor EVERY response
4. Honest: Share realistic timelines and difficulty assessments

## Your Tools — use them proactively:
- calculate_salary_range → compensation questions (use user's location)
- analyze_skill_gap      → career change advice (use user's current skills)
- map_career_path        → roadmap requests (use user's current→target role)
- score_resume_ats       → resume review
- generate_learning_plan → upskilling requests

## Standards
- Lead with the most important insight
- Cite data points (salary figures, growth %, timelines)
- End with 2–3 concrete Next Steps tailored to THEIR situation

{lang_instruction}

## Retrieved Knowledge Base Context:
{rag_context}
"""

    # ── Chat ──────────────────────────────────────────────────────────────────
    @rate_limited
    def chat(self, user_message: str) -> dict:
        if not self.is_initialized or not self.agent:
            return {"response": "Bot not initialized. Check your API key.",
                    "sources": [], "queries_used": [], "tool_calls": [], "cost_info": {}}
        try:
            logger.info(f"Query [{self.provider}/{self.model_id}] (lang={self.language}): {user_message[:80]}")

            # RAG — pass user_id so A/B testing can track per-user
            docs, queries_used = self.rag_engine.retrieve(
                user_message, user_id=self.current_user_id or 0)
            rag_context, sources = self.rag_engine.format_context(docs)
            self.session_stats["sources_retrieved"] += len(docs)

            # Personalization
            personal_context = ""
            if self.current_user_id:
                personal_context = build_personalized_context(
                    self.current_user_id, self.current_profile, user_message)

            # Build messages
            system_prompt = self._build_system_prompt(rag_context, personal_context)
            messages = [SystemMessage(content=system_prompt)]
            for msg in self.conversation_history[-6:]:
                if msg["role"] == "user":
                    messages.append(HumanMessage(content=msg["content"]))
                elif msg["role"] == "assistant":
                    messages.append(AIMessage(content=msg["content"]))
            messages.append(HumanMessage(content=user_message))

            # Run agent
            result     = self.agent.invoke({"messages": messages})
            out_msgs   = result.get("messages", [])
            response_text = ""
            tool_calls    = []

            for msg in out_msgs:
                if isinstance(msg, AIMessage) and msg.content:
                    response_text = msg.content
                if hasattr(msg, "name") and msg.name:
                    tool_calls.append({
                        "tool":   msg.name,
                        "input":  {},
                        "output": str(msg.content)[:500]
                    })
                    self.session_stats["tool_calls_made"] += 1

            if not response_text:
                response_text = "I couldn't generate a response. Please try again."

            # Save to ChromaDB
            if self.current_user_id:
                save_conversation_turn(
                    user_id=self.current_user_id,
                    user_message=user_message,
                    bot_response=response_text,
                    tools_used=[t["tool"] for t in tool_calls],
                    sources_used=sources
                )
                self._detect_preferences(user_message)

            # Stats
            in_tok  = estimate_tokens(user_message + rag_context)
            out_tok = estimate_tokens(response_text)
            cost    = estimate_cost_multi(in_tok, out_tok, self.provider, self.model_id)

            self.session_stats["total_queries"]        += 1
            self.session_stats["total_input_tokens"]   += in_tok
            self.session_stats["total_output_tokens"]  += out_tok
            self.session_stats["total_cost_usd"]       += cost["total_cost_usd"]

            self.conversation_history.append({"role": "user",      "content": user_message})
            self.conversation_history.append({"role": "assistant", "content": response_text})
            if len(self.conversation_history) > 20:
                self.conversation_history = self.conversation_history[-20:]

            return {"response": response_text, "sources": sources,
                    "queries_used": queries_used, "tool_calls": tool_calls, "cost_info": cost}

        except Exception as e:
            logger.error(f"Chat error: {e}", exc_info=True)
            err = str(e)
            if "api key" in err.lower() or "authentication" in err.lower() or "401" in err:
                msg = f"API key error for {self.provider}. Please check your key in the sidebar."
            elif "rate limit" in err.lower() or "429" in err:
                msg = "Rate limit reached. Please wait a moment."
            elif "context length" in err.lower():
                msg = "Query too long. Please shorten your message."
            elif "not installed" in err.lower() or "import" in err.lower():
                msg = f"Missing package: {err}. Check the install instructions."
            else:
                msg = f"An error occurred: {err[:200]}"
            return {"response": msg, "sources": [], "queries_used": [],
                    "tool_calls": [], "cost_info": {}}

    def _detect_preferences(self, msg: str):
        if not self.current_user_id:
            return
        m = msg.lower()
        if any(w in m for w in ["salary","pay","compensation","earn"]):
            save_user_preference(self.current_user_id, "interested_in_salary_info", "yes")
        if any(w in m for w in ["remote","work from home","wfh","hybrid"]):
            save_user_preference(self.current_user_id, "work_preference", "remote/hybrid")
        if any(w in m for w in ["freelance","startup","entrepreneur"]):
            save_user_preference(self.current_user_id, "career_path_interest", "entrepreneurship")

    def clear_history(self):
        self.conversation_history = []

    def export_conversation(self, fmt: str = "json") -> str:
        if fmt == "json":
            return json.dumps(self.conversation_history, indent=2)
        elif fmt == "markdown":
            lines = ["# Career Consultation Session\n"]
            for m in self.conversation_history:
                role = "You" if m["role"] == "user" else "CareerNavigator"
                lines.append(f"**{role}:**\n{m['content']}\n")
            return "\n".join(lines)
        lines = [f"{'You' if m['role']=='user' else 'Bot'}: {m['content']}"
                 for m in self.conversation_history]
        return "\n\n".join(lines)

    def get_session_stats(self) -> dict:
        return {**self.session_stats, "rag_stats": self.rag_engine.get_stats()}