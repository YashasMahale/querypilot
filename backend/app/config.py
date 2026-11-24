"""
QueryPilot System Configuration and Hyperparameters.
Based on Phase 3: Design, Methodology & Implementation.
Zero emojis used throughout this module.
"""

import os
from pathlib import Path
from typing import Any, Dict, Optional
from dotenv import load_dotenv
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = BASE_DIR / "querypilot.db"
CSV_SNAPSHOT_DIR = BASE_DIR / "snapshots"
SAMPLES_DIR = BASE_DIR / "samples"
ENV_PATH = BASE_DIR / ".env"

# Load environment variables from .env if present (real environment variables win)
load_dotenv(ENV_PATH, override=False)

CSV_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)
SAMPLES_DIR.mkdir(parents=True, exist_ok=True)

class Hyperparameters(BaseModel):
    # Lexical and schema filtering
    top_k_candidate_tables: int = Field(default=15, description="Top K candidate tables to retain")
    conversational_boost_gamma: float = Field(default=0.20, description="Gamma weight boost for active conversation tables")
    sample_rows_per_table: int = Field(default=3, description="Sample rows included in compact DDL prompt")
    
    # Conversation memory: one fixed window. Only the last N turns are stored per session and
    # shown to the model; older turns are evicted and can no longer be referred to.
    # Long conversation memory: the last CONTEXT_WINDOW_TURNS turns are kept and can be referred
    # back to. The newest HISTORY_VERBATIM_TURNS are shown to the model in full (question, SQL,
    # result); older turns in the window are shown as a compact question + SQL summary, trimmed
    # oldest-first so the history never exceeds HISTORY_TOKEN_BUDGET tokens of the prompt.
    sliding_window_w: int = Field(default_factory=lambda: int(os.getenv("CONTEXT_WINDOW_TURNS", "100")), description="Turns kept per session in the dialogue history")
    history_turns_in_prompt: int = Field(default_factory=lambda: int(os.getenv("HISTORY_VERBATIM_TURNS", "6")), description="Most recent turns shown to the LLM in full")
    history_token_budget: int = Field(default_factory=lambda: int(os.getenv("HISTORY_TOKEN_BUDGET", "8000")), description="Maximum prompt tokens spent on conversation history")
    include_column_possible_values: bool = Field(default=True, description="Provide distinct possible column values in LLM prompt")
    max_distinct_values_per_column: int = Field(default=25, description="Maximum distinct values profiled per column")
    
    # Self-correction loop
    max_self_correction_retries_k: int = Field(default=3, description="Maximum self-correction horizon K_max")
    execution_timeout_ms: int = Field(default=10000, description="Transaction timeout in milliseconds")
    
    # LLM decoding parameters
    temperature: float = Field(default=0.0, description="Greedy decoding temperature")
    max_tokens: int = Field(default=1024, description="Maximum tokens for SQL synthesis")
    llm_timeout_sec: float = Field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SEC", "180")), description="Per-request LLM timeout in seconds")
    ollama_num_ctx: int = Field(default_factory=lambda: int(os.getenv("OLLAMA_NUM_CTX", "32768")), description="Ollama context window (tokens)")
    sql_candidates: int = Field(default_factory=lambda: int(os.getenv("SQL_CANDIDATES", "1")), description="Read queries: candidate SQL statements generated and voted on by their results (1 disables)")
    ambiguity_resolver: bool = Field(default_factory=lambda: os.getenv("AMBIGUITY_RESOLVER", "true").lower() == "true", description="Resolve typos, synonyms, vague terms and multi-table columns before SQL generation")
    few_shot_examples: int = Field(default_factory=lambda: int(os.getenv("FEW_SHOT_EXAMPLES", "4")), description="Similar solved examples shown to the model (0 disables)")
    answer_summary_with_llm: bool = Field(default_factory=lambda: os.getenv("LLM_ANSWER_SUMMARY", "true").lower() == "true", description="Ask the LLM for a plain-English answer to read queries")

class Settings(BaseModel):
    app_name: str = "QueryPilot"
    version: str = "1.0.0"
    debug: bool = False
    database_url: str = f"sqlite:///{DATABASE_PATH}"
    sqlite_db_path: Path = DATABASE_PATH
    snapshots_dir: Path = CSV_SNAPSHOT_DIR
    data_dir: Path = DATA_DIR
    samples_dir: Path = SAMPLES_DIR
    
    # LLM Configuration
    default_llm_provider: str = Field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto"))
    gemini_api_key: str = Field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = Field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
    openai_api_key: str = Field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = Field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    groq_api_key: str = Field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = Field(default_factory=lambda: os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"))
    ollama_base_url: str = Field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = Field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "qwen3:4b"))
    ollama_think: bool = Field(default_factory=lambda: os.getenv("OLLAMA_THINK", "false").lower() == "true")

    params: Hyperparameters = Hyperparameters()

    def update_llm_settings(self, updates: Dict[str, Any], persist: bool = True) -> None:
        """
        Updates runtime settings and optionally persists them into .env.
        """
        env_updates = {}
        if "provider" in updates and updates["provider"] is not None:
            self.default_llm_provider = str(updates["provider"])
            env_updates["LLM_PROVIDER"] = self.default_llm_provider

        if "gemini_api_key" in updates and updates["gemini_api_key"] is not None:
            self.gemini_api_key = str(updates["gemini_api_key"]).strip()
            env_updates["GEMINI_API_KEY"] = self.gemini_api_key

        if "gemini_model" in updates and updates["gemini_model"] is not None:
            self.gemini_model = str(updates["gemini_model"]).strip()
            env_updates["GEMINI_MODEL"] = self.gemini_model

        if "openai_api_key" in updates and updates["openai_api_key"] is not None:
            self.openai_api_key = str(updates["openai_api_key"]).strip()
            env_updates["OPENAI_API_KEY"] = self.openai_api_key

        if "openai_model" in updates and updates["openai_model"] is not None:
            self.openai_model = str(updates["openai_model"]).strip()
            env_updates["OPENAI_MODEL"] = self.openai_model

        if "groq_api_key" in updates and updates["groq_api_key"] is not None:
            self.groq_api_key = str(updates["groq_api_key"]).strip()
            env_updates["GROQ_API_KEY"] = self.groq_api_key

        if "groq_model" in updates and updates["groq_model"] is not None:
            self.groq_model = str(updates["groq_model"]).strip()
            env_updates["GROQ_MODEL"] = self.groq_model

        if "ollama_base_url" in updates and updates["ollama_base_url"] is not None:
            self.ollama_base_url = str(updates["ollama_base_url"]).strip()
            env_updates["OLLAMA_BASE_URL"] = self.ollama_base_url

        if "ollama_model" in updates and updates["ollama_model"] is not None:
            self.ollama_model = str(updates["ollama_model"]).strip()
            env_updates["OLLAMA_MODEL"] = self.ollama_model

        if persist and env_updates:
            # Read existing .env lines
            existing = {}
            if ENV_PATH.exists():
                with open(ENV_PATH, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            existing[k.strip()] = v.strip()
            existing.update(env_updates)
            with open(ENV_PATH, "w") as f:
                for k, v in existing.items():
                    f.write(f"{k}={v}\n")

settings = Settings()
