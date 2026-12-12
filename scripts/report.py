#!/usr/bin/env python3
"""Optional: turn the computed statistics into a short French match report with Claude.

    python scripts/report.py configs/uru_chile.json            # stats only
    python scripts/report.py configs/uru_chile.json --images   # + 3 annotated keyframes

Needs the `anthropic` package and Anthropic credentials (`ant auth login`, or an
ANTHROPIC_API_KEY environment variable). Without them the script explains what to do
and exits: the rest of the pipeline never depends on it.

The model only sees numbers produced by the vision pipeline (and, with --images, a few
annotated frames). It writes outputs/<clip>/report.md, which the dashboard shows when present.
"""
from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "claude-opus-5-5"

SYSTEM = """Tu es analyste vidéo d'un club de rugby professionnel. On te donne les statistiques
calculées automatiquement par un pipeline de vision par ordinateur (détection des joueurs,
calibration de la caméra, suivi sur le plan du terrain) sur un court extrait de match filmé
depuis la tribune au téléphone.

Rédige en français un rapport court et concret pour un staff technique :
- un titre ;
- « En bref » : 2 ou 3 phrases sur ce qui se passe et qui domine ;
- « Lecture tactique » : ce que disent la progression des regroupements, la ligne défensive
  (une vitesse négative signifie qu'elle recule) et les intervalles ;
- « Chiffres clés » : 4 à 6 puces avec les chiffres les plus parlants ;
- « Limites » : une ou deux phrases sur la fiabilité (caméra basse, extrait court, numéros
  de suivi qui ne sont pas les numéros de maillot).

Règles : appuie-toi uniquement sur les données fournies, n'invente ni noms de joueurs ni
score ; écris « regroupement » plutôt que ruck ou maul quand le type n'est pas certain ;
reste sous 350 mots ; titres en Markdown de niveau ###, pas de tableau."""


def build_payload(analysis: dict) -> dict:
    """The subset of analysis.json the model needs (no per-frame data)."""
    s = analysis["summary"]
    top = sorted(analysis["players"], key=lambda p: -p["top_speed_kmh"])[:5]
    return {
        "extrait": {"titre": analysis["meta"].get("source", {}).get("title"),
                    "duree_s": s["duration_s"],
                    "equipes": {k: v["name"] for k, v in analysis["meta"]["teams"].items() if k != "referee"}},
        "repere_terrain": "X en mètres le long du terrain (0 = ligne d'essai gauche, 100 = droite), "
                          "Y en mètres depuis la touche côté caméra",
        "resume": {k: s[k] for k in ("attack_team", "ground_gained_m", "breakdowns", "breakdown_time_share", "phases")},
        "equipes": s["teams"],
        "joueurs_les_plus_rapides": [{k: p[k] for k in ("id", "team", "top_speed_kmh", "distance_m", "seconds")}
                                     for p in top],
        "qualite_du_suivi": s.get("tracking", {}),
    }


def image_blocks(out_dir: Path, n: int = 3) -> list[dict]:
    snaps = sorted(out_dir.glob("snap_broadcast_*.jpg"))
    if len(snaps) > n:
        snaps = [snaps[round(i * (len(snaps) - 1) / (n - 1))] for i in range(n)]
    return [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.standard_b64encode(p.read_bytes()).decode()}}
            for p in snaps]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--images", action="store_true", help="also send 3 annotated keyframes")
    a = ap.parse_args()

    try:
        import anthropic
    except ImportError:
        print("Rapport IA ignoré : installez le SDK avec `pip install anthropic`.")
        return 0

    name = Path(a.config).stem
    out_dir = ROOT / "outputs" / name
    analysis = json.loads((out_dir / "analysis.json").read_text())
    content: list[dict] = image_blocks(out_dir) if a.images else []
    content.append({"type": "text", "text": "Statistiques de l'extrait (JSON) :\n"
                    + json.dumps(build_payload(analysis), ensure_ascii=False, indent=1)})

    client = anthropic.Anthropic()  # ANTHROPIC_API_KEY, or the profile from `ant auth login`
    try:
        # server-side fallback: if the request is declined, it is re-run on a fallback model
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            thinking={"type": "adaptive"},
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[{"role": "user", "content": content}],
        )
    except anthropic.AuthenticationError:
        print("Rapport IA ignoré : aucun identifiant Anthropic valide "
              "(lancez `ant auth login` ou définissez ANTHROPIC_API_KEY).")
        return 0
    except anthropic.RateLimitError:
        print("Limite de débit atteinte, réessayez plus tard.")
        return 1
    except anthropic.APIStatusError as e:
        print(f"Erreur de l'API ({e.status_code}) : {e.message}")
        return 1
    except anthropic.APIConnectionError:
        print("Connexion à l'API impossible.")
        return 1

    if resp.stop_reason == "refusal":
        print("Le modèle a décliné la demande.", getattr(resp.stop_details, "explanation", "") or "")
        return 1
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    if resp.stop_reason == "max_tokens":
        print("Attention : réponse tronquée (max_tokens atteint).")
    path = out_dir / "report.md"
    path.write_text(text + "\n")
    dash = ROOT / "dashboard" / "data"
    if dash.is_dir():
        shutil.copy(path, dash / "report.md")
    print(text)
    print(f"\n→ {path.relative_to(ROOT)}  ({resp.usage.input_tokens} tokens en entrée, "
          f"{resp.usage.output_tokens} en sortie)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
