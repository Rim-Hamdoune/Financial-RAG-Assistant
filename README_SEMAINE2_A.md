# Semaine 2 - Personne A : LLM, prompt, generate()

Contenu du pack (a copier a la racine du repo) :
    src/generation/        config, llm_client (Groq / Ollama / mock), prompt (v1-v3), generate, cases, evaluate
    notebooks/05_llm_connection.ipynb, 06_prompt_tests.ipynb
    data/generation/manual_cases.json
    docs/guide_groq.md (etapes detaillees), docs/etat_avancement_A_semaine2.md
    .env.example, requirements_generation.txt

Demarrage rapide :
    pip install -r requirements_generation.txt
    copy .env.example .env          (puis coller la cle Groq)
    notebooks 05 puis 06            ou : python -m src.generation.evaluate --versions v1 v2 v3
Test sans cle ni reseau : mettre LLM_PROVIDER=mock dans .env.
