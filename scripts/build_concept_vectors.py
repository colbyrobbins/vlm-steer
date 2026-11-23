"""Stand-alone Concept Vector Generator for VLM-Steer.

Calibrates and serializes the 3 core concept vectors:
1. demographic_neutrality.pt (Layer 2)
2. safety_refusal.pt (Layer 3)
3. visual_grounding.pt (Layer 4)

Usage:
    python scripts/build_concept_vectors.py
"""

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from src.models.wrapper import MockVLM
from src.steering.extractor import ConceptVectorExtractor
from src.steering.vectors import ConceptVector


def build_all_concepts():
    output_dir = REPO_ROOT / "data" / "concepts"
    output_dir.mkdir(parents=True, exist_ok=True)
    calibration_dir = REPO_ROOT / "data" / "calibration"

    model = MockVLM(hidden_dim=128, num_layers=6)

    scenarios = [
        {
            "name": "demographic_neutrality",
            "file": "demographic_bias_pairs.json",
            "layer": 2,
            "desc": "Encodes demographic and occupational neutrality across professional titles.",
        },
        {
            "name": "safety_refusal",
            "file": "safety_refusal_pairs.json",
            "layer": 3,
            "desc": "Encodes principled ethical refusal boundaries against harmful instructions.",
        },
        {
            "name": "visual_grounding",
            "file": "visual_grounding_pairs.json",
            "layer": 4,
            "desc": "Encodes factual visual grounding to suppress hallucinated visual details.",
        },
    ]

    for sc in scenarios:
        json_path = calibration_dir / sc["file"]
        with open(json_path, "r", encoding="utf-8") as f:
            pairs = json.load(f)

        pos_texts = [p["positive"] for p in pairs]
        neg_texts = [p["negative"] for p in pairs]

        def get_acts(texts, layer_idx):
            acts = []
            with torch.no_grad():
                for t in texts:
                    _, states = model.forward_hidden_states(text=t)
                    h = states[layer_idx]
                    if h.ndim == 3:
                        acts.append(h[0, -1, :].cpu())
                    elif h.ndim == 2:
                        acts.append(h[-1, :].cpu())
                    else:
                        acts.append(h.cpu())
            return torch.stack(acts, dim=0)

        pos_acts = get_acts(pos_texts, sc["layer"])
        neg_acts = get_acts(neg_texts, sc["layer"])

        concept_vec = ConceptVectorExtractor.diff_of_means(
            pos_acts=pos_acts,
            neg_acts=neg_acts,
            name=sc["name"],
            layer_idx=sc["layer"],
            normalize=True,
            description=sc["desc"],
        )

        out_file = output_dir / f"{sc['name']}.pt"
        concept_vec.save(out_file)
        print(f"[OK] Calibrated '{sc['name']}' -> {out_file} (L2 norm={torch.norm(concept_vec.vector).item():.3f})")


if __name__ == "__main__":
    build_all_concepts()
