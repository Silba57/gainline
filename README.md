# GainLine · l'IA qui lit un match de rugby

**Une vidéo de match filmée au téléphone → des joueurs suivis en mètres réels, une vue tactique 2D, la ligne d'avantage, la ligne défensive et ses intervalles, et des statistiques de match.**
*Computer vision for rugby union: player tracking on the pitch plane from a single handheld phone video.*

**[▶ Ouvrir le dashboard interactif](https://basile-rosier.github.io/gainline/)**

![GainLine — rendu broadcast](docs/hero.webp)

> Uruguay – Chili, match de préparation à la Coupe du monde 2023, Estadio Charrúa (Montevideo) : 81 s filmées au téléphone depuis la tribune principale par NaBUru38 et publiées sous licence CC BY-SA 4.0. Aucune annotation manuelle de joueurs, aucun modèle entraîné spécialement : tout est calculé automatiquement.

---

## Ce que ça produit

| | |
|---|---|
| **Vidéo « broadcast »** | Ellipses projetées au sol (couleur d'équipe), numéros de suivi, vitesse des joueurs rapides, traînées, regroupement détecté et chronométré, **ligne d'avantage**, **ligne défensive** avec ses **intervalles**, arbitre identifié, panneau de stats en direct et radar tactique incrusté. |
| **Version LinkedIn 4:5** | La même analyse au format vertical, avec un grand radar vue de dessus. |
| **Dashboard interactif** | Vidéo et radar synchronisés, frise des phases cliquable, courbe du terrain gagné, cartes de chaleur, tableau des joueurs. Page statique, sans serveur applicatif. |
| **Données** | `analysis.json` (positions de chaque joueur à chaque image, en mètres), `summary.json`, heatmaps. |
| **Rapport IA (option)** | Claude rédige un compte rendu à partir des statistiques calculées. |

<p align="center"><img src="docs/linkedin_4x5.webp" width="420" alt="Format LinkedIn 4:5"></p>

![Dashboard interactif](docs/dashboard.png)

### Ce que l'IA a « vu » sur ce match

| Indicateur | Valeur |
|---|---|
| Regroupements détectés | **12**, qui couvrent 54 % de l'extrait |
| Équipe en attaque | Uruguay **59 %** du temps · Chili 41 % |
| Plus longue séquence | R4 : 13,1 s de regroupements uruguayens, +2,5 m |
| Ligne défensive | 7 à 8 défenseurs alignés en moyenne, quasi immobile (±0,02 m/s) |
| Intervalle > 10 m près du regroupement | Défense chilienne : 16 % du temps (max 21 m) · défense uruguayenne : 33 % (max 23 m) |
| Vitesse max fiable | 23,9 km/h (piste 155, Uruguay, à 76,5 s) |
| Distance cumulée des joueurs visibles | Uruguay 1 534 m · Chili 1 171 m |
| Joueurs suivis | 20,8 par image en moyenne, arbitre identifié sur 60 % des images |

Lecture : un match de combat au milieu du terrain. Les deux équipes enchaînent les regroupements à moins de 10 m de la ligne médiane et la possession change de camp trois fois. Aucune des deux ne gagne plus de 2,5 m sur une phase. La défense uruguayenne laisse deux fois plus souvent qu'en face un trou de plus de 10 m près du ruck.

---

## Deux caméras, un même pipeline

Le projet a d'abord été construit sur un extrait de Top 14 filmé depuis le bord du terrain (v1), puis appliqué tel quel à une caméra plus haute et zoomée (v2). Seul le fichier de configuration change.

![V1 en haut, V2 en bas](docs/comparaison_v1_v2.jpg)

| | v1 · Lyon – Toulouse (Top 14 2017-18) | v2 · Uruguay – Chili (2023) |
|---|---|---|
| Caméra | téléphone au bord du terrain, ~2 m de haut, grand angle | téléphone en tribune, 4,2 m de haut, 21,7 m derrière la touche, zoom ≈ ×4 |
| Mouvement de caméra | panoramique | panoramique + zoom |
| Durée analysée | 26,5 s (796 images) | 81,3 s (2 440 images) |
| Erreur sur les lignes | 1,2 px | 1,5 à 2,1 px côté caméra, < 5 px côté opposé |
| Taille médiane des joueurs mesurée | 1,79 m | 1,78 m |
| Joueurs suivis par image | 21,4 | 20,8 |
| Résultat phare | +19,2 m gagnés par les Blancs en maul / pick-and-go | 12 regroupements, possession 59 / 41 |

<details>
<summary>Voir le rendu de la v1 (Lyon – Toulouse)</summary>

![GainLine v1](docs/v1/hero.webp)

| Indicateur (v1) | Valeur |
|---|---|
| **Terrain gagné par les Blancs** (équipe en attaque) | **+19,2 m** en 26,5 s |
| Regroupements détectés | 2, couvrant 98 % de l'extrait (+8,4 m puis +5,1 m) |
| Ligne défensive des Noirs | **recule** à 0,69 m/s (médiane), 6,7 défenseurs alignés en moyenne |
| Intervalle > 10 m près du regroupement | 21 % du temps (max 23,9 m) |
| Vitesse max fiable | 23,7 km/h (piste 6, Blancs, à 25,2 s) |

Les autres médias de la v1 sont dans [`docs/v1/`](docs/v1/). Pour la refaire : `bash scripts/get_data.sh top14_1` puis `python scripts/run.py configs/top14_1.json`.
</details>

---

## Comment ça marche

```mermaid
flowchart LR
    V[Vidéo téléphone] --> D[Détection YOLO26<br/>joueurs + ballon]
    V --> C[Calibration 3D<br/>de la caméra<br/>sur les lignes du terrain]
    C --> CT[Suivi rotation + zoom<br/>image par image<br/>SIFT + moindres carrés]
    D --> E[Équipes et arbitre<br/>couleur des maillots<br/>K-Means]
    D --> T
    CT --> T[Suivi multi-joueurs<br/>sur le plan du terrain<br/>Kalman + Hongrois]
    E --> T
    T --> S[Lissage RTS<br/>vitesses + incertitude<br/>détection des échanges d'ID]
    S --> A[Analyse rugby<br/>regroupements, ligne d'avantage,<br/>ligne défensive, intervalles]
    A --> R[Rendu broadcast<br/>+ format 4:5]
    A --> J[analysis.json<br/>→ dashboard]
    A --> L[Rapport Claude<br/>optionnel]
```

### 1. Une vraie caméra 3D, pas juste une homographie
Le pipeline estime un **modèle de caméra complet** (focale, orientation, position) en ajustant les lignes du terrain observées aux lignes théoriques, par moindres carrés robustes, avec un *a priori* sur la taille des joueurs.

- Sur la v2, la caméra est retrouvée à **4,2 m de haut, 21,7 m derrière la touche, 18 m à droite de la ligne médiane**, avec une focale de ~6 000 px (zoom ≈ ×4).
- Erreur de reprojection : **1,5 à 2,1 px** sur les lignes proches. Les joueurs debout mesurent **1,78 m** en médiane : la géométrie tient.
- **La taille des joueurs sert de juge.** Avec un zoom serré, on ne voit que deux lignes transversales : médiane et 10 m ? 22 m et 10 m ? Les lignes seules s'ajustent presque aussi bien dans les deux cas. Mais avec la mauvaise hypothèse, les joueurs mesureraient 2,8 m : elle est rejetée.
- **Le terrain est mesuré, pas supposé.** Les repères du côté opposé (lignes des 15 m et 5 m, touche) ne s'alignent bien qu'avec un terrain d'environ **66 m de large** (70 m au maximum dans le règlement). La largeur est donc fixée à 66 m.
- Piège classique résolu : les lignes seules ne distinguent pas la caméra de son **reflet sous le sol** (même homographie au signe près). La solution « sous le sol » est détectée et renvoyée au-dessus du terrain.

![Calibration](docs/calibration_check.jpg)

### 2. Suivre la caméra qui panoramique et zoome
Le téléphone pivote sans se déplacer, et il zoome. À chaque image, des points SIFT du décor (tribunes, panneaux) sont appariés avec l'image-clé précédente (RANSAC). Une première estimation de la **focale** est tirée de l'homographie, puis la **rotation et la focale** sont ajustées ensemble par moindres carrés robustes sur les rayons 3D. Des images-clés évitent la dérive et, si besoin, une seconde passe recale la focale sur l'image de référence. Les lignes du terrain restent collées à l'image sur les 2 440 images.

### 3. Suivre les joueurs en mètres, pas en pixels
Chaque détection est projetée au sol. Le suivi se fait **dans le repère du terrain** : un joueur immobile reste immobile même quand la caméra bouge.

- Filtre de Kalman à vitesse constante par joueur.
- **Le bruit de mesure vient de la géométrie** : 4 px d'erreur sur les pieds font une dizaine de centimètres près de la caméra, mais plus d'un mètre à 90 m, de l'autre côté du terrain. La covariance est propagée depuis les pixels par la jacobienne de l'homographie.
- Association en deux passes (algorithme hongrois) avec distance de Mahalanobis et coût de couleur d'équipe, qui limite les échanges d'identité entre équipes dans les regroupements.
- **Tout le monde n'est pas joueur.** Le staff en chasuble, les ramasseurs et les photographes alignés le long de la touche opposée sont écartés au-delà de la ligne des 5 m. Les personnes coupées par le bas de l'image (pieds invisibles, donc impossibles à placer au sol) le sont aussi.

### 4. Des vitesses honnêtes
De loin, la profondeur est bruitée. Plutôt que de lisser à l'aveugle :

- **Lissage de Rauch-Tung-Striebel** (Kalman avant-arrière) sur chaque piste. Il fournit la vitesse **et son incertitude**. Une vitesse n'est affichée et comptée que si son écart-type est inférieur à 4 km/h. Les autres sont masquées.
- Une détection dont la taille implicite n'est pas celle d'un joueur debout (pieds cachés dans un ruck) voit son bruit de mesure multiplié.
- Trois mesures consécutives incompatibles = **échange d'identité probable** : la piste est coupée au lieu de produire un sprint fantôme.

### 5. Équipes sans entraînement
Médianes de couleur Lab et proportions de pixels sombres, blancs, roses et fluo sur le haut du maillot (la pelouse est masquée), puis **K-Means à 2 groupes**. L'arbitre est isolé par sa couleur, réglable par match : rose en v1, jaune fluo en v2. Un maillot fluo sous les projecteurs sature le capteur et devient très lumineux, d'un jaune-vert pâle que la pelouse n'atteint jamais. Un vote par piste lisse le bruit image par image.

### 6. La couche rugby
- **Regroupements** : DBSCAN sur les positions au sol (au moins 4 joueurs des deux équipes à moins de 2,3 m), avec hystérésis. Un saut durable du centre (> 3,5 m) ouvre une nouvelle phase.
- **Ligne d'avantage** : la ligne transversale qui passe par le regroupement, tracée en perspective sur la pelouse.
- **Attaque / défense** : l'équipe la plus profonde derrière le regroupement attaque.
- **Ligne défensive** : défenseurs proches de la ligne d'avantage reliés de touche à touche. Les **intervalles** de plus de 10 m dans les 25 m autour du regroupement sont signalés. La vitesse de **montée défensive** est la vitesse médiane des défenseurs vers l'attaque (négative = la ligne recule).
- **Terrain gagné** par phase et cumulé, **contrôle de l'espace** (Voronoï) sur le radar.

---

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/get_data.sh                       # clip Uruguay – Chili (257 Mo) + poids YOLO26
python scripts/run.py configs/uru_chile.json   # détection → calibration → suivi → analyse → rendus
python scripts/serve.py                        # dashboard sur http://localhost:8765
```

- Les étapes coûteuses sont mises en cache dans `outputs/<clip>/`. `--force track` recalcule le suivi, `--no-render` saute les vidéos.
- La détection prend ~35 min pour les 2 440 images 1080p sur un Mac Apple Silicon. Le reste prend une vingtaine de minutes, rendus vidéo compris.
- `run.py` copie aussi les résultats dans `dashboard/data/` : le dashboard affiche le dernier clip analysé.
- **Rapport IA (facultatif)** : `python scripts/report.py configs/uru_chile.json [--images]`. Il faut un compte Anthropic : `ant auth login`, ou la variable `ANTHROPIC_API_KEY`. Le texte s'affiche ensuite dans le dashboard.
- **Médias du README** : `python scripts/make_media.py` régénère les animations et images de `docs/`.
- **Dashboard en ligne** : le workflow `.github/workflows/pages.yml` publie `dashboard/` sur GitHub Pages. `index.html?t=34` ouvre la vidéo à 34 s.

### Analyser une autre vidéo
Copier `configs/uru_chile.json` et, pour une image de référence, indiquer deux points approximatifs par ligne visible (médiane, 10 m, 22 m, 5 m, 15 m, touche…). La calibration fine est automatique (multi-départs + moindres carrés). Les autres réglages :

- `calibration.f_init` : focale de départ (≈ 1 500 px sans zoom, ≈ 6 000 px pour un zoom ×4) ;
- `camera.zoom` : active l'estimation de la focale à chaque image ;
- `pitch.width`, `pitch.max_y` : largeur du terrain, et limite au-delà de laquelle une personne n'est pas un joueur ;
- `referee_colour` (`pink` ou `neon`), noms et couleurs des équipes.

---

## Structure

```
gainline/
  detect.py     détection YOLO26 + descripteurs couleur des maillots
  camera.py     modèle de caméra, calibration sur les lignes, suivi de rotation et de zoom (SIFT)
  pitch.py      géométrie d'un terrain de rugby, canevas du radar
  teams.py      équipes par clustering, arbitre
  tracker.py    suivi multi-joueurs sur le plan du terrain (Kalman, Mahalanobis, Hongrois)
  analytics.py  lissage RTS, vitesses fiables, regroupements, ligne d'avantage, ligne défensive
  render.py     rendu broadcast et 4:5 (overlays au sol, HUD, radar)
  export.py     analysis.json, résumé, heatmaps
  pipeline.py   orchestration avec cache
scripts/        run.py, serve.py, report.py, make_media.py, get_data.sh
dashboard/      page statique (HTML/JS, sans dépendance)
configs/        réglages par clip : uru_chile.json (v2), top14_1.json (v1)
docs/           médias du README (v2 ; v1 dans docs/v1/)
```

---

## Limites (et ce que j'ai appris)

- **Une seule caméra.** Côté opposé, à 90 m, un pixel représente une trentaine de centimètres en profondeur : les positions y sont précises à 2 ou 3 m près. Le pipeline le sait et masque les vitesses douteuses plutôt que d'inventer des sprints.
- **Le tri joueurs / staff est géométrique.** Un joueur qui passe au-delà de la ligne des 5 m opposée (le lanceur en touche, par exemple) est ignoré.
- **Les numéros sont des numéros de suivi, pas de maillot** (« piste » dans le dashboard). Dans les regroupements, les identités se perdent : la v2 produit 134 pistes de plus de 2 s pour une trentaine de joueurs, donc un même joueur peut changer de numéro.
- **Ruck ou maul ?** Le type de regroupement n'est pas distingué : il faudrait suivre le ballon (souvent caché) ou la pose des joueurs.
- **Les mouvements de caméra très brusques cassent le suivi.** La fin de la vidéo source (un panoramique fouetté vers l'en-but) est coupée : l'analyse s'arrête à 83,3 s.
- **Calibration semi-automatique.** Il faut indiquer à la main quelles lignes sont visibles sur une image de référence. La détection automatique des lignes et de leur identité est la prochaine étape.
- **Pas de vérité terrain.** Les seuils (regroupements, intervalles) sont raisonnables pour du rugby à XV et tiennent sur deux matchs très différents, mais n'ont pas été évalués sur des données annotées.

---

## Crédits et licences

- Code : **[GNU AGPL-3.0](LICENSE)**, comme Ultralytics YOLO26 sur lequel il s'appuie. Les médias tirés des vidéos gardent leur propre licence, détaillée ci-dessous.
- Vidéo v2 : [« 2023 Rugby World Cup warm-up matches – Uruguay vs Chile – Video 4 »](https://commons.wikimedia.org/wiki/File:2023_Rugby_World_Cup_warm-up_matches_-_Uruguay_vs_Chile_-_Video_4.webm), NaBUru38, Wikimedia Commons, **[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)**. Les images et vidéos tirées de cet extrait (`docs/*.webp`, `docs/*.jpg`, `docs/dashboard.png`, `dashboard/data/gainline_broadcast.mp4`) sont des versions modifiées (analyse incrustée, extrait coupé) et sont diffusées sous la même licence CC BY-SA 4.0.
- Vidéo v1 : [« 2017-18 Top 14 Lyon vs Toulouse – rugby à 15 – video 1 »](https://commons.wikimedia.org/wiki/File:2017-18_Top_14_Lyon_vs_Toulouse_-_rugby_%C3%A0_15_-_video_1.webm), Benoît Prieur, Wikimedia Commons, **CC0 1.0** (domaine public).
- Détection : [Ultralytics YOLO26](https://github.com/ultralytics/ultralytics) (licence AGPL-3.0).
- Rapport optionnel : [Claude](https://www.anthropic.com/claude) via le SDK Anthropic.
- Inspirations : les projets « football AI » de [Roboflow](https://github.com/roboflow/sports), transposés à un sport où les joueurs passent leur temps empilés les uns sur les autres.
