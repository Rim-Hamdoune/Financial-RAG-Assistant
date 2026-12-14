"""Connexion au LLM : Groq (API gratuite), Ollama (local) ou 'mock' (faux modele hors ligne)."""
import os
import re
import time
from . import config


# ---------------------------------------------------------------- Groq
def _groq_client():
    from openai import OpenAI
    key = os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("GROQ_API_KEY manquante : creez le fichier .env (voir .env.example).")
    return OpenAI(api_key=key, base_url="https://api.groq.com/openai/v1", timeout=60, max_retries=0)


def list_models(provider=None):
    """Modeles disponibles. A lancer en cas d'erreur 'modele introuvable' : les noms changent."""
    provider = provider or config.PROVIDER
    if provider == "groq":
        return sorted(m.id for m in _groq_client().models.list().data)
    if provider == "ollama":
        import ollama
        return sorted(m["model"] if isinstance(m, dict) else m.model for m in ollama.list()["models"])
    return ["mock"]


def _chat_groq(messages, model, temperature, max_tokens):
    from openai import (RateLimitError, BadRequestError, NotFoundError,
                        APIConnectionError, APITimeoutError)
    client = _groq_client()
    kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
    if "gpt-oss" in model:
        kwargs["extra_body"] = {"reasoning_effort": config.REASONING_EFFORT}
    for attempt in range(config.MAX_RETRIES + 1):
        try:
            r = client.chat.completions.create(**kwargs)
            text = r.choices[0].message.content or ""
            if not text.strip():                       # raisonnement interne > max_tokens : on elargit
                kwargs["max_tokens"] = int(kwargs["max_tokens"] * 2)
                continue
            return text
        except RateLimitError:                         # 429 : limite de requetes ou de tokens
            time.sleep(min(3 * 2 ** attempt, 30))
        except (APIConnectionError, APITimeoutError):
            time.sleep(2 * (attempt + 1))
        except NotFoundError as e:
            raise RuntimeError(f"Modele '{model}' introuvable. Lancez list_models() et mettez LLM_MODEL dans .env.") from e
        except BadRequestError as e:
            if "decommission" in str(e).lower():
                raise RuntimeError(f"Modele '{model}' arrete par Groq. Lancez list_models() et mettez LLM_MODEL dans .env.") from e
            if "extra_body" in kwargs:                 # reasoning_effort non accepte par ce modele
                kwargs.pop("extra_body")
                continue
            raise
    raise RuntimeError("Groq : echecs repetes (limite de debit ? connexion ?). Reessayez plus tard.")


# ---------------------------------------------------------------- Ollama (local)
def _chat_ollama(messages, model, temperature, max_tokens):
    import ollama
    r = ollama.chat(model=model, messages=messages,
                    options={"temperature": temperature, "num_ctx": config.OLLAMA_NUM_CTX,
                             "num_predict": max_tokens})
    return r["message"]["content"]


# ---------------------------------------------------------------- Mock (aucun reseau, aucune cle)
def _chat_mock(messages, model, temperature, max_tokens):
    """Faux LLM deterministe : cite le premier passage recu, sauf pour une question hors sujet."""
    user = messages[-1]["content"]
    question = user.split("Question:")[-1].lower()
    ids = re.findall(r"^\[([^\]\n]+)\] \(document", user, flags=re.M)
    if not ids or any(w in question for w in ("fifa", "world cup", "2030", "weather")):
        return "I cannot answer this from the provided passages."
    return f"According to the passages, the answer is in the first excerpt [{ids[0]}]."


def chat(messages, provider=None, model=None, temperature=None, max_tokens=None) -> str:
    provider = provider or config.PROVIDER
    model = model or config.default_model(provider)
    temperature = config.TEMPERATURE if temperature is None else temperature
    max_tokens = max_tokens or config.MAX_TOKENS
    fn = {"groq": _chat_groq, "ollama": _chat_ollama, "mock": _chat_mock}[provider]
    text = fn(messages, model, temperature, max_tokens)
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()   # modeles a raisonnement visible
