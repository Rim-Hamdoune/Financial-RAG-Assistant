"""Configuration - Personne A (FinanceBench). Tous les chemins et reglages ici."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FB_DIR = DATA_DIR / "financebench"
PDF_DIR = FB_DIR / "pdfs"
ANNOTATIONS_DIR = FB_DIR / "annotations"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = ROOT / "results"
DOCS_DIR = ROOT / "docs"

INVENTORY_CSV = RESULTS_DIR / "financebench_inventory.csv"
QUALITY_CSV = RESULTS_DIR / "financebench_extraction_quality.csv"
TESTS_CSV = RESULTS_DIR / "financebench_tests.csv"
TESTS_MD = RESULTS_DIR / "financebench_tests.md"
PAGES_PARQUET = PROCESSED_DIR / "financebench_pages.parquet"       # texte propre par page
PASSAGES_PARQUET = PROCESSED_DIR / "financebench_passages.parquet"  # <- a donner a B

# --- Extraction ---
EXTRACTION_MODE = "text"     # "text" (PyMuPDF sort=True) ou "rows" (lignes de tableau reconstituees)
REPEAT_RATIO = 0.4           # ligne en haut/bas de >40 % des pages = en-tete / pied de page
MIN_PAGES_FOR_REPEAT = 8     # on ne detecte pas les repetitions sur les documents tres courts

# --- Chunking (a valider avec le modele d'embeddings de B) ---
CHUNK_WORDS = 250
OVERLAP_WORDS = 40           # 40/250 = 16 % ; pas de deplacement = 210
MIN_WORDS = 25

# --- Format commun des passages ---
CORPUS_NAME = "financebench"
ID_PREFIX = "FB"

def ensure_dirs():
    for d in (PROCESSED_DIR, RESULTS_DIR, DOCS_DIR):
        d.mkdir(parents=True, exist_ok=True)
