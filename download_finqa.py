from datasets import load_dataset
import os

output_dir = "data/finqa_retrieval"

os.makedirs(output_dir, exist_ok=True)

for config in ["corpus", "queries", "qrels"]:
    print(f"Téléchargement : {config}")

    dataset = load_dataset(
        "mteb/FinQARetrieval",
        config,
        split="test"
    )

    dataset.to_parquet(f"{output_dir}/{config}.parquet")

    print(f"{config} : {len(dataset)} lignes")

print("Téléchargement terminé !")