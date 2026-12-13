"""Configuration de la generation (personne A, semaine 2).
Les reglages viennent du fichier .env (voir .env.example) ou, a defaut, des valeurs ci-dessous."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:                      # python-dotenv absent : on lit seulement l'environnement
    pass

# --- Fournisseur et modele ---
PROVIDER = os.getenv("LLM_PROVIDER", "groq")          # "groq" | "ollama" | "mock" (hors ligne, pour tester)
_DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-20b",     # llama-3.1-8b-instant et llama-3.3-70b-versatile sont arretes (16/08/2026)
    "ollama": "qwen2.5:3b",           # ou llama3.2:3b
    "mock": "mock",
}
def default_model(provider=None):
    return os.getenv("LLM_MODEL") or _DEFAULT_MODELS[provider or PROVIDER]
MODEL = default_model()

# --- Parametres de generation ---
TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))     # 0 : reponses factuelles et reproductibles
MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "800"))       # reponse + raisonnement interne des modeles gpt-oss
REASONING_EFFORT = os.getenv("LLM_REASONING_EFFORT", "low")  # gpt-oss : low | medium | high
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))  # sinon le prompt peut etre tronque en silence
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v3")

# --- Robustesse / quotas ---
MAX_RETRIES = 4
PAUSE_S = float(os.getenv("LLM_PAUSE_S", "2.0"))           # pause entre appels des tests (limite de requetes/minute)

# --- Donnees ---
PROCESSED_DIR = ROOT / "data" / "processed"
RESULTS_DIR = ROOT / "results"
FB_TESTS_CSV = RESULTS_DIR / "financebench_tests.csv"
MANUAL_CASES_JSON = ROOT / "data" / "generation" / "manual_cases.json"
PROMPT_TESTS_CSV = RESULTS_DIR / "prompt_tests.csv"
