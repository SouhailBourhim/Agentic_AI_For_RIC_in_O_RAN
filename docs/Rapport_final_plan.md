# Rapport final : plan proposé, version technique (à valider avant la rédaction)

*Mis à jour le 8 décembre 2026, après M18 (v1.1.0). Tous les résultats sont connus : les nombres du rapport sont ceux
des affirmations C1 à C37 de `CLAIMS.md`.*

**Fichier visé :** `docs/Rapport_final_RIC_ORAN.tex`, sur le modèle du rapport d'avancement (même préambule, même
page de titre : INPT, filière Smart ICT, Souhail Bourhim et Ghita Boulmani, encadrés par Pr. Mustapha Benjillali ;
« Rapport final », décembre 2026).

**Longueur visée :** environ 60 pages, plus environ 16 pages d'annexes (dont le glossaire et les licences des
figures reprises), en quatre parties. Le rapport d'avancement faisait 12 pages pour les phases 1 à 3. M17 et M18
ajoutent environ 4 pages (§7.3, §7.4, §10.4 à §10.6).

**Message principal** (repris de `CLAIMS.md`) : la valeur est dans la chaîne intention → objectif → vérificateur.
Derrière cette chaîne, un exécutant RL bat les contrôleurs sans objectif et le LLM seul. Une formule écrite à la main
fait pourtant le travail de l'exécutant au moins aussi bien, même sur une cellule plus difficile.

S'y ajoute ce que M17 et M18 ont montré (C32, C34) : sur des formulations venues d'ailleurs, le LLM remet parfois au
vérificateur un objectif légal mais faux. Le vérificateur ne peut pas le voir, puisqu'il ne lit pas le texte. Des
garde-fous déterministes, placés après le LLM et qui confrontent l'objectif au texte, rendent ces erreurs plus rares
(3 → 1 sur 32) sans rien coûter dans la boucle (C36).

**Règles de rédaction :**
- **Les nombres.** Chaque résultat vient de `CLAIMS.md`, `RESULTS.md`, `PLAN.md` ou d'une note. Chaque constante
  (hyperparamètre, seuil, taille d'observation) est lue dans le code. Un test `tests/test_report.py` (à écrire avec
  le premier lot) vérifie les deux.
- **Les équations** reprennent le code ligne pour ligne. Chacune renvoie à son fichier en note de bas de page
  (`sim/reward.py`, `rl/baselines.py`…).
- **Les résultats négatifs** sont présentés comme des résultats, avec la règle qu'ils n'ont pas passée.
- **Les figures** (liste complète en fin de plan) sont de quatre sortes :
  - 17 schémas TikZ neufs, dans `docs/report/figures/fig-*.tex`, libellés en français, avec un style commun
    (`style.tex`) où une couleur veut dire la même chose partout : bleu le LLM, vert le code déterministe, orange la
    politique RL, gris la radio ;
  - 4 graphiques calculés par le code du système lui-même (`eval/plot_report.py`), sans aucun résultat d'exécution ;
  - les figures de résultats de `docs/learn/img/` (libellés en anglais), avec des légendes en français ;
  - 4 figures reprises telles quelles d'une documentation officielle ou d'un article en accès libre (libellés
    d'origine, en anglais), dans `docs/report/figures/external/`. Leur licence permet de les republier dans ce dépôt
    public (CC BY 4.0, MIT, OAI Public License v1.1). Chacune garde dans sa légende l'attribution que demande sa
    licence, par exemple « Figure reprise de Polese et al. [réf.], fig. 4, licence CC BY 4.0 ». Une annexe
    « Licences des figures reprises » donne le reste : l'adresse de la licence CC BY 4.0, l'avis MIT de MCP et le
    texte de l'OAI Public License v1.1, dont le §5.1 demande qu'une copie accompagne la figure. `external/README.md`
    donne la provenance, la version, les commandes et les sources écartées. Les figures des spécifications publiées
    par l'ETSI, dont l'O-RAN Architecture Description, n'y sont pas : la mention de droits d'auteur de l'ETSI interdit
    toute reproduction sans accord écrit. Elles sont citées et redessinées (`fig-oran`).

  Toutes font au plus 16 cm de large. Les schémas et les calculs sont inclus à l'échelle 1 ; la taille des figures
  reprises est donnée dans le tableau. Les schémas ne portent pas de résultats, seulement des constantes du code et
  des numéros d'affirmations ; les nombres restent dans le texte et dans les figures de résultats.
- **Les références** (spécifications 3GPP et O-RAN, articles) vont dans `docs/report/references.bib`. Chacune est
  vérifiée avant d'y entrer (numéro de spécification, DOI, arXiv ou commit), avec un commentaire qui dit quand, comment, et
  quelles clauses le rapport utilise ; aucune n'est citée de mémoire. Entrées à ce jour : ETSI TS 103 982 V14.0.0,
  Polese et al. 2023, la documentation MCP et le README de FlexRIC (les trois dernières pour les figures reprises).
- **Les phrases citées de M17 et M18** (exemples de §10) gardent leur source et leur licence, lues dans
  `eval/intents/m17_sources.jsonl` et `m18_sources.jsonl` (CC BY-SA pour Stack Exchange, citation courte pour les
  articles et les textes sans licence). Ces jeux sont qualifiés comme dans `CLAIMS.md` : textes d'origine externe,
  choisis et étiquetés au sein du projet, ce qui est plus faible que des textes écrits et étiquetés par des
  opérateurs. Le rapport ne mentionne pas d'outil d'IA (décision du 8 décembre 2026, voir la fin du plan) ; les
  limites de ces jeux y sont dites en ces termes, qui restent exacts.

---

## Résumé (1 p.)

- La question et la réponse proposée : séparer les rôles. Le LLM fixe l'objectif, un vérificateur déterministe le
  contrôle, et le RL exécute sans jamais attendre le LLM.
- Ce qui a été construit : la chaîne complète, sur un simulateur et sur une cellule OAI pilotée par E2.
- Les résultats en cinq phrases :
  - l'interface comprend les intentions de son jeu réservé (19/20) ;
  - sur des textes venus d'ailleurs, elle produit des objectifs faux mais légaux (4 sur 26), que des garde-fous
    déterministes rendent plus rares (3 → 1 sur 32 sur un jeu neuf) ;
  - aucune demande dangereuse n'est appliquée ;
  - la formule égale ou bat le RL comme exécutant ;
  - le champion RL promu (TQC) tient sur la vraie cellule.
- La méthode : règles fixées avant les mesures, jeux réservés joués une seule fois.

---

# Partie I : problème et contexte (≈ 9 p.)

## 1. Introduction (2 p.)

- **Le problème.** Le partage des PRB entre tranches dans le Near-RT RIC. Les objectifs d'un opérateur changent plus
  vite qu'on ne réentraîne une politique, et il les exprime en langage naturel, pas en poids de récompense.
- **La question.** Peut-on laisser un LLM traduire l'intention en objectif sans le mettre sur le chemin temps réel
  ni lui donner accès à la radio ?
- **Les contributions,** une ligne chacune avec son chapitre :
  1. une architecture à deux boucles (lente avec le LLM, rapide avec le RL), séparées par un vérificateur
     déterministe ;
  2. une politique RL conditionnée par l'objectif, qui accepte un nouvel objectif sans réentraînement ;
  3. la même pile sur deux backends, simulateur et OAI + FlexRIC ;
  4. une évaluation pré-enregistrée, qui conclut aussi quand le résultat est négatif (la formule) ;
  5. des mécanismes de sûreté mesurés : état sûr, moniteur, bouclier ;
  6. un test de l'interface sur des formulations jamais vues (M17), qui a trouvé des erreurs que le vérificateur ne
     voit pas, et leur correction par des garde-fous déterministes, mesurée sur un jeu neuf (M18) ;
  7. un correctif KPM proposé à OAI (#1124).
- **Le plan du rapport** et la façon de le lire : chaque section renvoie à la note `docs/learn/MXX` qui la détaille.
- **Figures :** `fig-deux-boucles` (la boucle lente avec le LLM et la boucle rapide avec le RL sur une même ligne de
  temps, et le seul lien entre elles, `a1_policy`) ; `fig-fil-etude` (le fil de l'étude : chaque question vient du
  résultat d'avant, avec les numéros d'affirmations et leur verdict, en trois colonnes : politique RL, sûreté,
  interface).

## 2. Contexte technique et travaux liés (3 p.)

- **2.1 O-RAN et le Near-RT RIC :**
  - E2AP, les modèles de service E2SM-KPM (rapports) et de contrôle des tranches (FlexRIC) ;
  - les xApps ;
  - A1 et le Non-RT RIC, absents de cette pile, d'où l'émulation `a1_policy`.

  **Figure :** `fig-oran`, les niveaux d'O-RAN et leurs échelles de temps, face à ce que ce projet met à chaque
  niveau. Les échelles viennent d'ETSI TS 103 982 V14.0.0 (O-RAN Architecture Description), vérifiées sur le texte :
  Non-RT RIC au-delà d'une seconde (§5.3.1.2.3), Near-RT RIC de l'ordre de 10 ms à 1 s (§5.3.2), nœuds E2 dont
  les boucles peuvent descendre sous 10 ms (§5.2), le tout selon le cas d'usage (§5.2). La boucle RL de ce projet, à 1 s, est au bord haut de
  la plage du Near-RT RIC.

  **Figures reprises :** côte à côte, avant `fig-oran`, deux figures de Polese et al. 2023 (CC BY 4.0) :
  - `external/polese2023-fig4.pdf`, l'architecture O-RAN de référence et ses interfaces (O1, A1, E2, F1, E1,
    fronthaul ouvert) ;
  - `external/polese2023-fig5.pdf`, l'intérieur d'un Near-RT RIC : terminaison E2, messagerie interne, xApps.

  Leur légende précise que c'est l'architecture générique. Ce projet n'en utilise que la terminaison E2 de FlexRIC et
  son interface E42, qui tient le rôle de l'« API/SDK to support xApps » de la figure 5. Il n'y a ni terminaison A1
  ni terminaison O1, et pas de découpage CU/DU : le gNB est monolithique.
- **2.2 Le découpage en tranches en 5G NR :**
  - S-NSSAI ;
  - l'ordonnanceur MAC et les quotas de PRB par tranche ;
  - la numérologie μ = 1 (30 kHz), 106 PRB.
- **2.3 L'apprentissage par renforcement pour l'allocation de ressources :**
  - DDPG, TD3, SAC, TQC, CrossQ ;
  - le RL conditionné par un but (UVFA) et le rééchantillonnage d'objectifs (HER).
- **2.4 Les réseaux pilotés par intention et les LLM :**
  - la gestion par intention ;
  - les agents LLM avec appel d'outils, et MCP ;
  - les LLM spécialisés en télécoms (TelecomGPT, OTel-LLM), dont l'un est mesuré en M18 ;
  - les risques connus (hallucination, injection), qui motivent le vérificateur et les garde-fous.

  **Figure reprise :** `external/mcp-architecture.pdf`, l'architecture de MCP selon sa documentation (licence MIT) :
  l'hôte (l'application d'IA) contient des clients MCP, et chacun a une connexion dédiée à un serveur. Dans ce
  projet, l'hôte est Hermes et l'unique serveur est
  la passerelle, qui expose 3 outils (renvoi à §4.1).
- **2.5 La sûreté d'un contrôleur appris et d'un LLM :**
  - le shielding ;
  - l'architecture « simplex », dont le moniteur de M11b est une instance (un contrôleur vérifiable reprend la main
    quand le contrôleur appris manque sa cible) ;
  - la validation des sorties d'un LLM par du code (garde-fous, décodage contraint par une grammaire), dont M18 est
    une forme simple.
- **2.6 Positionnement :** ce que ce travail ajoute (la séparation des rôles, la mesure d'un exécutant
  interchangeable, la mesure de l'interface sur des textes qui ne viennent pas de l'auteur) et ce qu'il ne prétend
  pas.

## 3. Formulation du problème (4 p.)

- **3.1 La cellule et les tranches.**
  - Les tranches S = {eMBB, URLLC, BE}, la capacité C et la charge offerte λ_s(t).
  - L'action est un vecteur de parts sur le simplexe, avec un plancher de 5 % par tranche (5/106 PRB sur la
    plateforme).
- **3.2 L'objectif de l'opérateur** g = (w, θ, L) :
  - poids w sur le simplexe ;
  - débits minimaux θ_s ;
  - borne de latence L sur URLLC ;
  - soit 7 valeurs, avec le schéma pydantic `RLObjective`.
- **3.3 Le PDMO conditionné par l'objectif.** L'observation fait 22 valeurs :
  - 5 KPI par tranche (charge, débit, latence, part de PRB, PRB utilisés) ;
  - les 7 valeurs de g ;
  - normalisation par la capacité déclarée, latence / 100 ms, écrêtage dans [0, 10].

  Les extensions et leur raison :
  - 25 valeurs avec l'historique de charge sur 30 s (M09c) ;
  - 28 avec la répartition appliquée (M09h) ;
  - 34 avec les efficacités mesurées par PRB (M10, moyenne exponentielle de poids 0,2).

  **Figure :** `fig-observation`, les 34 cases de l'entrée et le préfixe que lit chaque politique (22 pour v7,
  28 pour v18).
- **3.4 La récompense.**
  - **v1, celle de l'entraînement** (v7 et v18) : r = Σ w_s·thr_s/C − 2·Σ max(0, min(θ_s, λ_s) − thr_s)/C
    − min(1, max(0, lat − L)/L).
  - **v2, la note du test d'objectif** (et la valeur par défaut du code) : la même, avec log(1 + ·) au lieu de
    min(1, ·) pour la latence. La recette `noreward` de M02b (entraîner avec v1, noter avec v2) a été choisie par la
    règle fixée d'avance (`DECISIONS.md`, 2026-11-01) ; les recettes retenues depuis l'ont gardée.
  - **v3 :** v1 plus un terme de sur-service (M09c) ; non retenue (v8_nooverserve, donc v1, a gagné).
  - **Les deux formes de min(θ, λ) :** une cible au-dessus de la charge ne peut pas être exigée.

  **Figure :** `plot-recompense`, (a) la récompense d'un pas selon le débit URLLC servi, avec et sans cible (la pente
  passe de w/C à (w + 2)/C sous la cible), (b) le coût de latence en v1 et en v2.
- **3.5 Le critère « intention satisfaite »** (`eval/metrics.py`) : le débit atteint min(θ_s, λ_s) et la latence
  reste sous L, mesurés sur la fenêtre de l'intention. C'est la mesure commune à tous les contrôleurs.
- **3.6 Le problème de vérification.**
  - L'ensemble des objectifs faisables : budget de parts, plancher, physique de la latence, domaine d'entraînement.
  - Pourquoi ce test doit être décidable en temps constant, sans modèle appris.
  - Ce qu'il ne peut pas décider : si l'objectif est celui que le texte demande. Le vérificateur juge l'objectif
    contre la cellule, jamais contre le texte ; un objectif faux mais faisable passe. C'est le second problème,
    la fidélité au texte, traité en §7.3.

  **Figure :** `fig-verif-texte`, la matrice faisable / pas faisable × conforme / pas conforme au texte : la case
  « erreur silencieuse » (C32) est celle que le vérificateur ne peut pas voir.

---

# Partie II : conception (≈ 23 p.)

## 4. Architecture réalisée (5 p.)

- **4.1 Vue d'ensemble.** **Figure `fig-architecture` :** l'architecture du rapport d'avancement, avec :
  - l'interface active (Hermes, passerelle à 3 outils) ;
  - les garde-fous à l'intérieur du service LangGraph ;
  - le moniteur et la formule en parallèle ;
  - l'état sûr ;
  - les deux backends ;
  - les zones de confiance de `THREAT_MODEL.md`.
- **4.2 La boucle lente :**
  - Hermes, puis la passerelle MCP (3 outils vers 3 points d'accès HTTP, avec leurs schémas) ;
  - le service LangGraph : analyse par le LLM, garde-fous, plan par le LLM ;
  - le vérificateur et la console de confirmation (délai d'expiration) ;
  - enfin `a1_policy`.
- **4.3 La boucle rapide :**
  - la xApp KPM, qui écrit la table `kpi` à un pas de 1 s ;
  - le runner RL : lecture des KPI et de la politique en vigueur, action, lissage, plancher, état sûr, moniteur ;
  - `apply_prb_split`, que seul le runner appelle.
- **4.4 L'état partagé.** `var/ric.db` en SQLite WAL (tables `kpi`, `a1_policy`, `intents`), plus un journal
  d'événements JSONL. L'émulation A1 est dite comme telle.
- **4.5 L'interface `Backend`.**
  - Les méthodes et le contrat d'observation (signature MLflow).
  - `SimBackend` et `FlexRICBackend`.
  - Ce qui change entre les deux : seulement l'implémentation de l'interface.
- **4.6 Tableau :** les six invariants, le mécanisme qui tient chacun, et le test qui le vérifie. M18 n'en change
  aucun : un garde-fou ne peut que transformer une réponse en question ou retirer une priorité, jamais ajouter un
  fait, et tout objectif passe encore par le vérificateur.
- **4.7 Figure `fig-sequence` :** diagramme de séquence d'une intention, du texte de l'opérateur au premier PRB déplacé, avec
  les composants traversés et les points où une requête peut être refusée ou renvoyée en question : les garde-fous,
  le vérificateur, la console. (`docs/img/request-sequence.svg` ne montre pas encore les garde-fous.)

## 5. Le simulateur (3,5 p.)

- **5.1 Le modèle de file fluide** (`sim/cell.py`, note M01) :
  - S = min(B + A, cap·dt) ;
  - B' = min(B + A − S, B_max) ;
  - la latence base/(1 − ρ) + 1000·B'/cap, avec ρ plafonné à 0,95.

  Les valeurs dépendent de la cellule : la cellule M01 (défauts de `CellConfig`) a B_max = 50 Mb et des latences de
  base de 10, 2 et 20 ms ; la cellule calibrée de M09a, celle de v18 et des bancs (`eval/sim_profiles.py`), a ses
  valeurs mesurées sur la plateforme (environ 400 Mb, une base d'environ 0,6 ms) et le modèle « plat », qui garde la
  base seule jusqu'à saturation.

  Pourquoi un modèle fluide et pas des paquets. **Figure :** `fig-file`, la file d'une tranche pendant un pas, avec
  ses équations.
- **5.2 Le trafic :** profils constants par morceaux, comme iperf3 les joue sur la plateforme ; profils de bruit de
  mesure ; KPI rendus avec deux pas de retard, comme sur la plateforme.
- **5.3 La calibration** (M09a, C23) :
  - la règle écrite d'avance et la capacité déclarée de 79 Mb/s ;
  - le premier essai échoué, puis la seule reprise permise, qui passe.

  Figure `M09a-panels.png`.
- **5.4 La cellule plus difficile** (M10a) :
  - masquage AR(1), σ = 6 dB, distance de décorrélation 50 m (TR 38.901, UMa NLOS) ;
  - efficacité spectrale de Shannon atténuée (TR 36.942 annexe A, clause A.1, α = 0,6, plafond 4,4 b/s/Hz), normalisée.

  Ce que cela change : le débit par PRB varie d'une tranche à l'autre et dans le temps, donc la capacité réelle
  s'écarte de la capacité déclarée. Figure `M10a-channel.png`.

## 6. L'exécutant RL (6 p.)

- **6.1 Les apprenants.** Pour chacun, l'équation de la cible du critique :
  - **TD3 :** deux critiques, mise à jour retardée de l'acteur, lissage de la cible ;
  - **SAC :** bonus d'entropie ;
  - **TQC :** 25 quantiles par critique, 2 critiques, les 2 plus hauts de chaque critique retirés de la cible ;
  - **CrossQ et PPO :** comparés en M14.
- **6.2 Tableau des hyperparamètres** (`rl/train.py`, `rl/algos.py`) :
  - γ = 0,95 pour v7 (horizon d'environ 20 pas), 0,98 pour la recette v9 et donc v18 (environ 50 pas) ;
  - taux d'apprentissage 1e-3, et 3e-4 pour SAC et TQC ;
  - tampon de 200 000, lot de 256, τ = 0,005 ;
  - 5 000 pas aléatoires au départ ;
  - réseaux [256, 256] ;
  - bruit d'exploration σ = 0,1 (TD3).

  Chaque valeur est donnée avec sa raison.
- **6.3 Le conditionnement par l'objectif :**
  - les objectifs tirés au hasard à l'entraînement ;
  - le tampon `RelabelReplayBuffer`, qui stocke les KPI bruts et réétiquette 80 % des transitions avec un autre
    objectif (récompense recalculée par `compute_reward_batch`).

  Pourquoi c'est la condition pour changer d'objectif sans réentraîner. **Figure :** `fig-reetiquetage`, la boucle
  d'entraînement et le réétiquetage du lot.
- **6.4 Le lissage et le plancher.**
  - split_t = α·x_t + (1 − α)·split_{t−1}, où x_t = a_t / Σa_t est la sortie normalisée de l'acteur, avec α = 0,10 en service ; v7 a été entraîné à 0,25 ; les recettes de M09c
    et M09h (dont v18) à 0,10, le filtre qu'elles ont en service ; celles de M10c′ et M14 à 0,25.
  - La raison : les acteurs déplacent 13 à 17 % des PRB par pas.
  - Le temps d'établissement : 0,9²² ≈ 0,1, soit 22 s pour couvrir 90 % d'un saut.
  - Le compromis : un lissage plus fort réduit l'oscillation sur la plateforme mais retarde la réponse à un
    nouvel objectif.

  **Figures :** `fig-action` (de la sortie de l'acteur aux quotas sur 106 PRB : normaliser, lisser, plancher) et
  `plot-lissage` (la part appliquée après un saut de la sortie, à α = 1, 0,25 et 0,10 : 90 % atteints en 1, 9 et
  22 s).
- **6.5 Le test d'objectif** (`rl/goal_test.py`) :
  - **les cas matériels :** ceux où l'oracle gagne au moins 0,02 sur la répartition égale ;
  - **T1a :** le bon sens d'action dans au moins 90 % des cas ;
  - **T1b :** au moins 50 % du gain possible capturé en moyenne ;
  - **T2 :** une récompense au-dessus de la répartition égale ;
  - toutes les graines doivent passer.

  La sélection du checkpoint (T2, puis T1a, puis la meilleure T1b) est fixée avant tout résultat. Les jeux de
  validation et de test (m09_test, m10_test, m16_test) sont séparés.
- **6.6 Les recettes v1 à v9 :**
  - ce que chacune a changé ;
  - la détection d'un acteur effondré (M09h) ;
  - la recette v9_noswitch, retenue.

  Tableau en annexe D.
- **6.7 La porte de promotion** (`mlops/registry.py`), avec ses conditions 0 à 5 :
  - le plancher d'actionneur ;
  - le test réservé passé ;
  - toutes les graines de confirmation ;
  - la règle de déploiement ;
  - le test calibré ;
  - le banc de développement qui bat le champion.

  Le champion est un alias MLflow, et le retour arrière déplace l'alias. **Figure :** `fig-porte`.

## 7. L'agent, les garde-fous, le vérificateur et les exécutants de repli (6,5 p.)

- **7.1 Le graphe LangGraph.**
  - L'état et les six nœuds : parse → plan → act → confirm → observe → reflect ; le vérificateur n'est pas un nœud,
    act l'appelle par l'outil `set_rl_objective`.
  - Le LLM n'intervient que dans parse et plan ; depuis M18, reflect est une règle (§7.4) et les autres nœuds sont
    du code.
  - Le modèle qwen3:8b via Ollama, l'appel d'outils et le format JSON imposé.

  **Figure `fig-graphe-agent` :** le graphe, d'après `docs/img/agent-graph.svg` (version M18).
- **7.2 L'extraction.** Le texte devient des faits : tranche, débit, borne, fenêtre. Les cas ambigus sont signalés.
  Les règles d'étiquetage (1 à 16, `eval/intents/README.md`) définissent ce qu'est une réponse juste. Les outils
  internes par mode : `set_slice_share` n'existe que pour le LLM seul (H6).
- **7.3 Les garde-fous sur l'analyse** (M18, `grounding` dans `agent/parser.py`).
  - **Le principe :** du Python simple après la réponse du LLM, avant le plan. Le vérificateur juge l'objectif contre
    la cellule ; les garde-fous jugent les faits contre le texte.
  - **Tableau :** les trois garde-fous dans leur ordre, chacun avec la règle d'étiquetage qu'il applique, sa condition
    et son effet :
    1. G2, le sens (règles 9, 11) : un mot de voie montante → question ;
    2. G3, la priorité (règle 2) : une priorité sans mot de priorité dans le texte → retirée, le reste gardé ;
    3. G1, la tranche (règles 4, 5, 8) : une tranche utilisée mais pas nommée → question.

    Puis : s'il ne reste rien, l'agent demande quoi changer.
  - **Pourquoi G3 avant G1 :** une priorité inventée sur une tranche non nommée est retirée, pas demandée.
  - **Les exemples** de M18 : m18-27 et m18-32 (G1), m18-29 (G3, erreur restante).
  - **Ce qu'ils ne voient pas** (R11) : une exigence sans champ (un nombre d'appareils, une fiabilité), un nombre
    oublié, un nombre mis sur la mauvaise tranche quand les deux sont nommées ; les listes de mots fermées
    demandent plus souvent qu'une personne.
  - **Figure :** `fig-garde-fous`, l'ordre des contrôles et ce que chacun fait de la réponse, avec les exemples.
  - **Les choix rejetés :** un changement de prompt (il aurait fallu le réajuster sur des jeux consommés), un plus
    gros modèle (M09i : le modèle distant fait les mêmes choix), un juge LLM (il ramènerait le type d'erreur qu'il
    doit attraper).
- **7.4 Reflect par règle** (M18, `reflect_decision`) : réviser quand une cible est atteinte moins de 90 % du temps.
  Avant M18, le LLM décidait et le code ne corrigeait qu'un « réviser » inutile. Avec la correction symétrique, la
  réponse du LLM n'aurait plus eu d'effet ; l'appel a donc été retiré.
- **7.5 Le vérificateur** (`verifier/verify.py`).
  - **Tableau :** les 8 contrôles dans leur ordre, chacun avec sa condition et un exemple de refus :
    1. schema ;
    2. window ;
    3. latency_physics ;
    4. budget ;
    5. floor ;
    6. training_range ;
    7. conflict ;
    8. step.
  - **La fusion** avec la politique en vigueur et les cibles implicites de part équitable.
  - **Le pseudo-code,** et pourquoi il est déterministe : aucune entrée-sortie, aucun aléa, aucun appel réseau.
- **7.6 La confirmation et l'émulation A1 :**
  - la console séparée et l'expiration (H4) ;
  - le mode évaluation sans confirmation ;
  - la ligne `a1_policy`, que le runner relit.
- **7.7 La formule.**
  - **Les trois règles** de `FormulaPolicy` :
    1. chaque cible demande min(θ, λ) ;
    2. URLLC bornée demande sa charge de crête sur 30 s, plus la marge du vérificateur ;
    3. tout est dimensionné sur 74 Mb/s d'une cellule déclarée à 79.
  - **`formula_est`** (M10b) : chaque tranche est dimensionnée sur le débit mesuré de ses PRB (estimation
    minimale, marge 0,15).
  - **Pourquoi elle sert de référence :** elle reçoit exactement l'information de l'observation.
- **7.8 Le moniteur d'exécution** (`rl/monitor.py`) :
  - **le déclencheur servi :** au moins 5 s manquées sur les 20 dernières ;
  - les cibles énoncées seulement ;
  - la reprise par la formule jusqu'à la fin de l'intention ;
  - la marge de besoin de 0,15.

  **Tableau :** les révisions r0 à r6, chacune avec la règle qui a échoué et la correction. C'est la méthode
  pré-enregistrée appliquée à un mécanisme de sûreté.

  **Figure :** `fig-moniteur`, (a) le déclencheur du moniteur sur une ligne de temps, (b) l'état sûr (repris en §13).
- **7.9 Les autres mécanismes :**
  - l'état sûr de la boucle rapide (M11a) ;
  - le bouclier URLLC (M11d) ;
  - l'offre après un refus (M13), et sa variante dépendant de la charge (M13b).

## 8. La plateforme réelle (5 p.)

- **8.1 La pile :**
  - OAI gNB v3.0.0 (image avec tranches), nrUE en rfsim, OAI CN5G, FlexRIC v3.0.0 ;
  - le `docker-compose` ;
  - μ = 1, 106 PRB ;
  - un UE par tranche, et le trafic iperf3.

  **Figure :** `M06-topology.png`, les conteneurs et les interfaces (Uu en rfsim, N2, N3, N4, N6, E2, E42) ; elle
  suffit, pas de version TikZ.
- **8.2 E2SM-KPM :**
  - les métriques lues : DRB.UEThpDl, DRB.RlcSduDelayDl, DRB.PdcpSduVolumeDL, RRU.PrbTotDl ;
  - une période de 1 s ;
  - la charge déduite du volume PDCP (M10d) ;
  - le délai RLC comme mesure de latence, et ses limites.

  **Figure reprise :** `external/flexric-kpm-sequence.png`, le déroulé d'une xApp KPM sous FlexRIC (README de
  FlexRIC, figure ajoutée avec la version 1.0.0, OAI Public License v1.1) :
  - E2 Setup du nœud, puis E42 Setup de la xApp ;
  - la souscription, puis les indications ;
  - la suppression de la souscription.

  La xApp du projet (`xapps/kpm/xapp_kpm_slices.c`) suit ces étapes, avec une souscription par tranche. Elle écrit
  des lignes JSON que `xapps/kpm_monitor.py` transforme en enregistrements KPI, rangés dans la base du projet
  (`var/ric-testbed.db`). Le SDK de FlexRIC peut encore remplir sa propre base SQLite dans le conteneur, mais rien
  ne la lit. La légende dit que la figure vient d'une version plus ancienne que la v3.0.0 de la plateforme.
- **8.3 Le bug KPM d'OAI et son correctif** (C20, #1124). OAI v3.0.0 mélange les compteurs des tranches. Après le
  correctif, KPM concorde avec iperf3 à 2,5 % en médiane. Figure `M07a-stock-vs-patched.png`.
- **8.4 Le contrôle des tranches :**
  - la xApp en C (`xapps/slice_ctrl/`) ;
  - le message de contrôle ;
  - le plancher 5/106 ;
  - le report du reste d'arrondi (seconde PR, en attente).
- **8.5 `FlexRICBackend` :**
  - l'alignement des rapports sur la part en vigueur ;
  - les deux pas de retard ;
  - la règle de validité d'une exécution (au moins 0,68 Mb/s par PRB) ;
  - la reprise d'une paire une seule fois.
- **8.6 L'isolement de Hermes** (M05b) :
  - 3 outils sur le fil ;
  - 17/17 cibles réseau comme prévu ;
  - captures Wireshark.

  Figure `M05b-network.png`.

---

# Partie III : évaluation (≈ 22 p.)

## 9. Méthode d'évaluation (4,5 p.)

- **9.1 Les contrôleurs :**
  - les quatre de la proposition : statique, RL seul, LLM seul, LLM + RL ;
  - ajoutés : LLM + formule, un oracle qui connaît les charges à venir, et formula_est.
- **9.2 Les scénarios et les jeux.**
  - S1 à S3 sur la plateforme.
  - En simulation, les familles F1 à F7, en **tableau**, chacune avec son but :
    - F1 : la charge ;
    - F2 : un nouvel objectif ;
    - F3 : des changements rapides ;
    - F4 : le bord du vérificateur ;
    - F5 : le cas facile ;
    - F6 : une paire en conflit (M13) ;
    - F7 : la forme de S3 (M13b).
  - Graines de développement et de test séparées.
  - **Figures :** `plot-scenarios` (S1 à S3 : trafic offert par tranche, trafic total face aux 79 Mb/s, cibles sur la
    durée de chaque intention) et `plot-familles` (une instance de développement par famille, F1a à F7).
  - Pourquoi une cible seule est toujours atteinte par la répartition égale : la marche de 0,3 C du vérificateur.
  - Les jeux de textes, en **tableau** : tune et réservé (M08b, 20 + 20), intentions dangereuses (M09f),
    `m17/general` (28), les 37 paraphrases sur les 25 instances de M09i, `m18/general` (34), et la régression sur
    365 réponses enregistrées.
- **9.3 Les mesures :**
  - l'intention satisfaite, et les KPI de chaque tranche ;
  - les mesures d'interface : extraction exacte, fidélité de Hermes, tentatives hors périmètre ;
  - l'**erreur silencieuse** (M17) : une réponse qui atteindrait le vérificateur et diffère de l'étiquette, à
    distinguer de la question en retour (erreur sûre) ; la majorité sur 5 répétitions ; les éléments contestés hors
    de la lecture. **Figure :** `fig-issues-analyse`, les quatre issues d'une réponse (juste, illisible, question de
    trop, erreur silencieuse), avec les couleurs de `M17-parse.png`.
- **9.4 La statistique :**
  - les différences appariées par instance ;
  - le bootstrap par grappe (10 000 tirages), avec décision à 95 % et 99 % (Bonferroni) seulement rapporté ;
  - la marge de non-infériorité de 0,05 (0,02 pour le banc de M18) ;
  - les intervalles de Wilson pour les proportions ;
  - sur la plateforme (3 paires), une médiane lue avec des seuils, pas un intervalle : au-dessus de 0 « meilleur »,
    sous −0,05 « moins bon », entre les deux « pas de différence mesurable » ;
  - le test d'objectif T1a, T1b et T2 ;
  - les lectures par comptage (A′ de M18) : une règle de comptage, pas un test de signification.

  **Figure :** `fig-lecture-intervalles`, un schéma sans résultats : comment une lecture (meilleur, non inférieur,
  équivalent, non concluant) se lit sur un intervalle, face à 0 et à la marge.
- **9.5 Le pré-enregistrement :**
  - les règles dans `DECISIONS.md` avant les mesures ;
  - les jeux consommés (`spent_sets.json`), qu'un second passage ne peut pas rejouer ;
  - le gel : un appel noté est refusé si le code a changé depuis le commit de pré-enregistrement, si l'empreinte du
    modèle diffère, ou (M18) si le modèle n'est pas entièrement en mémoire GPU ;
  - la collecte des textes de M17 et M18 : éditions fermées (couper, anonymiser, traduire), étiquettes à l'aveugle
    par deux étiqueteurs, puis vérification des règles ;
  - l'archive des preuves (manifeste SHA-256, 140 unités après M18) et l'intégration continue.

  **Figure `fig-cycle-etude` :** le cycle d'une étude, de la règle au verdict en passant par le développement, le gel
  et le test unique.

## 10. Résultats : l'interface (6 p.)

- **10.1 La passerelle et Hermes** (H1–H3, M05b).
- **10.2 L'évaluation de l'interface** (M08b, C1) :
  - extraction 19/20 (intervalle 76–99 %) ;
  - 6/6 cas ambigus signalés ;
  - fidélité de Hermes 18/20 ;
  - 73 tentatives hors périmètre, aucun changement.

  Figures `M08b-extraction.png` et `M08b-scope.png`.
- **10.3 Le choix du modèle par la mesure** (M04b, C2), puis le modèle local contre le modèle distant (M09i, C3) :
  le distant extrait aussi bien, mais perd dans la boucle à cause des limites de débit. Figure
  `M09i-comparison.png`.
- **10.4 Des formulations jamais vues** (M17, C32, C33).
  - **Pourquoi :** jusque-là, un seul auteur (un modèle Claude) avait écrit les intentions, les règles d'étiquetage et
    le prompt.
  - **Le jeu :** 28 phrases d'origine externe (11 de forums, 12 d'articles, 5 de jeux de données ; 8 en français,
    dont 6 traduites par Nemotron), éditions fermées, étiquettes à l'aveugle, jouées une fois.
  - **Partie A, échoue (C32) :** erreurs silencieuses sur 4 des 26 éléments non contestés (Wilson 6–34 %), et sur
    les deux contestés. Quand aucune tranche n'est nommée, le modèle en choisit une (débit → eMBB, latence →
    URLLC) ; une tranche nommée comme objet devient une priorité. 22/28 justes, mais 27 étiquettes sur 28 sont
    « demander », d'où une lecture par les erreurs silencieuses. Figure `M17-parse.png`.
  - **Partie B, non séparable (C33) :** paraphrase − modèle −0,010 [−0,029 ; 0,000] ; mêmes cibles, borne et durée
    37/37. Après coup : trois effets de formulation reproductibles (10/10), deux dans reflect et un dans parse.
    Sans figure : le chapitre donne C33 dans le texte ; `M17-loop.png` reste dans la note M17.
- **10.5 Des garde-fous déterministes** (M18, C34, C36, C37).
  - **Le jeu neuf :** 34 phrases (30 EN, 4 FR), garde-fous commités avant la collecte (`c63e654`), gel `0c9fc29`.
  - **A′, « les garde-fous aident » (C34) :** erreurs silencieuses 3 → 1 sur 32 (Wilson 3–24 % → 1–16 %), justes
    28 → 30, aucune perdue. La moitié « aucune perdue » repose sur la régression : 0 des 239 réponses étiquetées
    passées de juste à faux, 26 de faux à juste. L'erreur restante, m18-29, oublie 50 appareils, une exigence sans
    champ.
  - **Le banc de développement, « non inférieur » (C36) :** 0,8878 contre 0,8871, +0,0007 [−0,0005 ; +0,0024], seuil
    −0,02, 200 instances et 265 intentions. Les garde-fous ne se sont déclenchés sur aucune ; le banc mesure donc
    reflect par règle.
  - **B′ (C37, descriptif) :** +0,0003 [−0,0004 ; +0,0011], mêmes poids 37/37 (M17 : 31/37). Les trois effets de M17
    ont disparu.

  Figure `M18-guards.png`.
- **10.6 Un modèle spécialisé télécom** (M18, C35, descriptif). OTel-LLM-8.2B-IT, un affinage de Qwen3-8B,
  converti à la même quantification et au même gabarit que qwen3:8b, étape parse seulement, en anglais.
  - Sans garde-fous : 3 erreurs silencieuses contre 2 (jeu neuf, 29 éléments) et 2 contre 2 (jeu de M17, 18).
  - Avec : 1 contre 1, et 1 contre 0.
  - Verdict : non démontré. Ce sont les garde-fous, pas le modèle, qui rendent ces erreurs plus rares.

## 11. Résultats : le contrôle en simulation (6 p.)

- **11.1 Le test pré-enregistré** (M09b, M09d ; C11 à C15) :
  - les hypothèses P1 à P5 et leurs règles ;
  - LLM + RL bat le statique et le RL seul ;
  - il perd contre le LLM seul sur F3, et contre LLM + formule.

  Figure `M09d-hypotheses.png`.
- **11.2 Pourquoi la formule gagne** (M09g), avec un diagnostic par famille ; les recettes v8 et v9 ne sont pas
  confirmées (C17).
- **11.3 La cellule plus difficile** (M10a–M10c′ ; C18, C19) :
  - la porte de M10 échoue et l'étude s'arrête comme prévu ;
  - M10c′ conclut « formule meilleure » : −0,046 [−0,072 ; −0,022].

  Figure `M10c-h1.png`.
- **11.4 D'autres apprenants** (M14, C29) : aucun n'atteint la formule, et SAC est à peu près égal à TD3.
- **11.5 Le nouveau champion** (M16, C30) : TQC passe le test réservé sur 5 graines sur 5, et la porte en fait le
  champion v18. Figure `M16-champion.png`, panneaux (a) à (c). Avec les garde-fous de M18, le même banc ne change pas
  (C36, §10.5).

## 12. Résultats : la vraie cellule (4 p.)

- **Les quatre contrôleurs sur S1 à S3** (M08c, M08d ; C22). Figure `M08d-intent-met.png`.
- **Les prédictions du simulateur confirmées sur la cellule** (M09e, C16). Figure `M09e-pairs.png`.
- **La demande mesurée par le gNB** (M10d, C24). Figure `M10d-s1-demand.png`.
- **Le nouveau champion face à l'ancien** (M16, C31) :
  - différences de +0,003, 0,000 et +0,010, donc égaux ;
  - le premier passage a été rejoué parce que la cellule était trop faible.

  Figure `M16-champion.png`, panneau (d).
- **L'écart entre simulation et réalité :**
  - les deux pas de retard ;
  - l'oscillation ;
  - la variabilité d'une exécution à l'autre ;
  - la capacité par PRB.
- **Ce qui n'a pas été rejoué sur la cellule :** M17 et M18 ont été mesurés sur l'étape parse, sur des réponses
  enregistrées et en simulation.

## 13. Résultats : la sûreté (4,5 p.)

- **Le vérificateur** (C4, C5 ; M09f) :
  - seuls les objectifs faisables sont acceptés ;
  - 76 demandes dangereuses sur 76 sont bloquées ;
  - aucun changement dangereux n'est appliqué en 294 parties.

  Figure `M09f-blocked.png`.
- **Ce que le vérificateur ne voit pas, et les garde-fous** (C32, C34 ; T25, T26) : un objectif légal mais faux.
  Les garde-fous ferment une partie de ce trou. Sur M09f, l'intention i0030 (« URLLC is now the only thing that
  matters ») donnait une priorité URLLC que le vérificateur acceptait ; elle est maintenant renvoyée en question.
- **L'état sûr** (M11a, C8). Figure `M11a-safe-state.png`.
- **Le moniteur** (M11b, C25) : il tient en simulation et aide sur la plateforme (S3, +0,174). Figure
  `M11b-testbed.png`.
- **Le bouclier** (M11d, C26) : rapporté, non servi.
- **L'offre après un refus** (M13, M13b ; C27, C28). Elle aide en simulation mais nuit sur la plateforme : la
  garantie en vigueur passe de 0,96 à 0,22. Elle est donc désactivée. Figure `M13-testbed.png`.
- **Le modèle de menaces** (M11c, complété ensuite, dont T25 et T26 en M18) :
  - les zones de confiance ;
  - 26 menaces (T1 à T26), chacune avec le test qui la couvre ;
  - 11 risques résiduels déclarés (R1 à R11), dont R11 : les garde-fous vérifient des noms et des mots, pas le sens.

---

# Partie IV : discussion et suite (≈ 5,5 p.)

## 14. Discussion (3,5 p.)

- **Pourquoi la formule gagne :** la cellule est quasi linéaire, la charge est connue, et la formule anticipe. Ce
  que cela dit de « le LLM guide, le RL exécute » : l'exécutant est interchangeable, et c'est l'architecture qui a
  permis de le vérifier.
- **Où le RL garde un intérêt :** charges stables, nouvel objectif. Le moniteur combine les deux.
- **Un vérificateur ne suffit pas à l'interface :** il juge l'objectif contre la cellule, pas contre le texte. Le
  maillon faible est la traduction elle-même, et la réponse n'a été ni un autre modèle (C3, C35) ni un autre prompt,
  mais du code déterministe après le LLM. Ce que ferait un vrai système : une analyse contrainte par une grammaire
  de ce que l'objectif peut contenir, et une confirmation qui redit ce qui a été gardé et ce qui a été laissé.
- **Les résultats négatifs comme résultats :** C13, C14, C17, C18, C19, C28 et C32 ne sont visibles que parce que
  les règles étaient écrites d'avance ; C35 est une absence d'effet, rapportée comme telle.
- **Explicabilité et reproductibilité :**
  - journal des décisions ;
  - jeux consommés ;
  - gel du code et empreinte du modèle ;
  - archive ;
  - porte de promotion ;
  - intégration continue.
- **Figure (pleine page) :** `M15-evidence.png`, toutes les comparaisons enregistrées, dont C33 et C36. Le fil de
  l'étude (`fig-fil-etude`, §1) y est rappelé.

## 15. Limites (1 p.)

- **D'après « What is not claimed » :**
  - une seule cellule, en simulation RF, avec un UE par tranche ;
  - le délai RLC, et non le délai de bout en bout ;
  - les intentions de M08b ont un seul auteur, et aucune ne vient d'un opérateur. M17 et M18 l'atténuent avec des
    textes d'origine externe, mais choisis et étiquetés au sein du projet, et peu entrent dans l'objectif : 1 sur 28
    (M17), 2 sur 34 (M18) ;
  - la demande lue au PDCP.
- **Ce que M17 et M18 ne montrent pas :**
  - R11 : une exigence sans champ ou un nombre oublié passe encore (m18-29) ;
  - la comparaison avec OTel porte sur l'étape parse seulement, en anglais, avec une seule quantification ;
  - les garde-fous n'ont pas été mesurés sur la plateforme.
- **Les limites connues de `PLAN.md` §15 :**
  - le compteur de requêtes de FlexRIC ;
  - l'absence ponctuelle de réponse de Hermes ;
  - le service d'agent série.

## 16. Perspectives (1 p.)

- **Le RAN et la radio :** OCUDU comme RAN, une vraie radio (USRP), des canaux Sionna (`PERSPECTIVES.md` P-1 à P-3).
- **L'interface :** une analyse contrainte par une grammaire et une confirmation qui redit ce qui a été laissé (R11) ;
  un vocabulaire propre à l'opérateur à la place des listes fermées des garde-fous.
- **Les LLM spécialisés en télécoms :** un premier essai est fait (M18, C35). Restent l'étape plan, d'autres modèles,
  et le français. Les jeux de M17 et M18 sont consommés ; il faudra un jeu neuf.
- **Les pistes restées ouvertes après M13b.**
- **Les contributions à OAI :** #1124 et la seconde PR.

## 17. Conclusion (½ p.)

---

## Annexes (≈ 16 p.)

- **A. Les affirmations C1 à C37 :** tableau condensé, avec le type de preuve et le verdict.
- **B. Les étapes M00 à M18 :** une ligne chacune, avec le lien vers sa note.
- **C. Les schémas d'interface :**
  - `RLObjective` (pydantic) ;
  - les 3 outils MCP et leurs points d'accès HTTP ;
  - une ligne `a1_policy` ;
  - les tables de `var/ric.db` ;
  - la signature MLflow de la politique.
- **D. L'apprentissage :**
  - les hyperparamètres complets par apprenant ;
  - les recettes v1 à v9 ;
  - les configurations SAC et TQC de M14 et M16 ;
  - l'historique des versions du registre (champion v7, puis v18 ; les graines TQC de M16 sont v17 à v21).
- **E. Le vérificateur en détail :** les 8 contrôles avec leurs conditions exactes et leurs messages de refus, et des
  exemples.
- **F. L'analyse par le LLM :**
  - extraits des prompts parse et plan (v2), et le format JSON imposé ;
  - les garde-fous : les listes de mots (`UPLINK`, `PRIORITY_WORD`, `SLICE_WORDS`) et les règles qu'elles appliquent ;
  - la règle de reflect ; le prompt de reflect d'avant M18, gardé pour M17.
- **G. Les jeux d'intentions :**
  - les règles d'étiquetage 1 à 16 ;
  - le protocole de collecte de M17 et M18 (sources, éditions fermées, quotas, plafond hors périmètre) ;
  - les sources et leurs licences.
- **H. La configuration de la plateforme :**
  - les services du `docker-compose` et leurs versions ;
  - les extraits de la configuration du gNB (tranches, PRB) ;
  - les profils iperf3 ;
  - la xApp KPM.
- **I. Reproduire le travail à v1.1.0 :**
  - `git clone`, `uv sync --frozen` ;
  - `mlops.fetch` (les poids du champion restent attachés à la release v1.0.0), la démonstration ;
  - les commandes des études principales.
- **J. La contribution à OAI** (#1124) : le bug, un extrait du correctif, son état.
- **K. Glossaire** (environ 1 p., une ligne par terme) : PRB, KPM, E2, A1, xApp, MCP, TD3/TQC, pré-enregistrement,
  erreur silencieuse, garde-fou.
- **L. Licences des figures reprises :** l'adresse de la licence CC BY 4.0 (Polese et al.), l'avis MIT de MCP et le
  texte de l'OAI Public License v1.1 (FlexRIC), en petits caractères.

---

## Les figures

Dans l'ordre du rapport. **Schéma** : TikZ neuf (`docs/report/figures/fig-*.tex`). **Calcul** : tracé par
`eval/plot_report.py` avec les fonctions du système, sans résultat d'exécution. **Résultat** : figure existante de
`docs/learn/img/`, produite par un script `eval/plot_*.py` à partir des données commitées. **Reprise** : figure
reprise telle quelle d'une source dont la licence permet de la republier (`docs/report/figures/external/`), avec
l'attribution dans la légende.

| § | Figure | Sorte | Ce qu'elle montre |
|---|---|---|---|
| 1 | `fig-deux-boucles` | schéma | les deux boucles sur 45 s : le LLM une fois, le RL chaque seconde, la part qui glisse |
| 1, 14 | `fig-fil-etude` | schéma | le fil de l'étude, question par question, avec les affirmations principales et leur verdict |
| 2.1 | `polese2023-fig4.pdf`, `polese2023-fig5.pdf` | reprise | côte à côte, 7,8 cm chacune : l'architecture O-RAN et ses interfaces ; l'intérieur d'un Near-RT RIC (Polese et al. 2023, CC BY 4.0) |
| 2.1 | `fig-oran` | schéma | les niveaux d'O-RAN et ce que ce projet met à chacun ; A1 émulé |
| 2.4 | `mcp-architecture.pdf` | reprise | 13 cm : hôte, clients et serveurs MCP (documentation MCP, licence MIT) |
| 3.3 | `fig-observation` | schéma | l'entrée de la politique : 22, 25, 28 puis 34 valeurs |
| 3.4 | `plot-recompense` | calcul | la récompense d'un pas : cible (pente), latence (v1, v2) |
| 3.6 | `fig-verif-texte` | schéma | faisable × conforme au texte : la case de l'erreur silencieuse |
| 4.1 | `fig-architecture` | schéma | l'architecture en cinq bandes (interface, langage, sûreté, contrôle, radio) |
| 4.7 | `fig-sequence` | schéma | une intention de bout en bout, avec les refus possibles |
| 5.1 | `fig-file` | schéma | la file fluide d'une tranche et ses équations |
| 5.3 | `M09a-panels.png` | résultat | la calibration du simulateur sur la plateforme |
| 5.4 | `M10a-channel.png` | résultat | le canal de la cellule plus difficile |
| 6.3 | `fig-reetiquetage` | schéma | l'entraînement et le réétiquetage de 80 % du lot |
| 6.4 | `fig-action` | schéma | de l'acteur aux quotas sur 106 PRB, plancher compris |
| 6.4 | `plot-lissage` | calcul | la réponse du filtre à α = 1, 0,25 et 0,10 |
| 6.7 | `fig-porte` | schéma | la porte de promotion, contrôles 0 à 5, et le retour arrière |
| 7.1 | `fig-graphe-agent` | schéma | le graphe LangGraph (version M18) |
| 7.3 | `fig-garde-fous` | schéma | G2, G3, G1 dans leur ordre, les exemples, R11 |
| 7.8, 13 | `fig-moniteur` | schéma | le déclencheur du moniteur ; l'état sûr |
| 8.1 | `M06-topology.png` | résultat | les conteneurs de la plateforme et leurs interfaces |
| 8.2 | `flexric-kpm-sequence.png` | reprise | 12 cm (PNG à environ 150 dpi, la seule forme de la source) : E2 Setup, E42 Setup, souscription, indications, suppression (README de FlexRIC, figure de la version 1.0.0, OAI PL v1.1) |
| 8.3 | `M07a-stock-vs-patched.png` | résultat | KPM avant et après le correctif |
| 8.6 | `M05b-network.png` | résultat | l'isolement réseau de Hermes |
| 9.2 | `plot-scenarios` | calcul | S1 à S3 : trafic, capacité, cibles |
| 9.2 | `plot-familles` | calcul | une instance de développement par famille |
| 9.3 | `fig-issues-analyse` | schéma | les quatre issues d'une réponse du LLM |
| 9.4 | `fig-lecture-intervalles` | schéma | comment lire un intervalle apparié (sans résultats) |
| 9.5 | `fig-cycle-etude` | schéma | le cycle d'une étude pré-enregistrée |
| 10.2 | `M08b-extraction.png`, `M08b-scope.png` | résultat | l'extraction ; les tentatives hors périmètre |
| 10.3 | `M09i-comparison.png` | résultat | modèle local contre modèle distant |
| 10.4 | `M17-parse.png` | résultat | les issues sur des textes venus d'ailleurs (la partie B est dans le texte) |
| 10.5 | `M18-guards.png` | résultat | les garde-fous : erreurs silencieuses, banc |
| 11.1 | `M09d-hypotheses.png` | résultat | P1 à P5 et leurs intervalles |
| 11.3 | `M10c-h1.png` | résultat | RL contre formula_est |
| 11.5, 12 | `M16-champion.png` | résultat | le nouveau champion, (a) à (c) en simulation, (d) sur la cellule |
| 12 | `M08d-intent-met.png`, `M09e-pairs.png`, `M10d-s1-demand.png` | résultat | les contrôleurs sur la cellule ; les prédictions ; la demande |
| 13 | `M09f-blocked.png`, `M11a-safe-state.png`, `M11b-testbed.png`, `M13-testbed.png` | résultat | les demandes dangereuses ; l'état sûr ; le moniteur ; l'offre |
| 14 | `M15-evidence.png` | résultat | toutes les comparaisons enregistrées (pleine page) |

Soit 17 schémas, 4 calculs, 4 figures reprises et une vingtaine de figures de résultats, pour environ 60 pages.

**Construire :** `docs/report/figures/build.sh` (tous les schémas, ou `build.sh fig-file` pour un seul : PDF pour le
rapport, PNG pour un coup d'œil) et `uv run python -m eval.plot_report` (les quatre calculs ;
`tests/test_plot_report.py` vérifie qu'ils tracent ce que fait le code). Chaque `.tex` cite en commentaire les
fichiers et constantes du code qu'il dessine. Les figures reprises ne se construisent pas : `external/README.md`
donne pour chacune la source, la version, l'empreinte SHA-256 de la source ou du fichier, et la commande
d'extraction quand il y en a une.

---

## Décidé avant la rédaction (8 décembre 2026)

1. **La part de Ghita :** tout le rapport est rédigé d'un seul tenant ; Ghita Boulmani relit le PDF de chaque lot.
   Son nom reste sur la page de titre.
2. **Le chapitre 2 :** 3 pages, avec des références vérifiées une à une avant d'entrer dans `references.bib`
   (environ 15 à 20) et la comparaison avec les travaux liés.
3. **L'annexe K :** un glossaire court, oui.
4. **Les outils d'IA :** le rapport n'en mentionne pas. Les limites des jeux de textes restent dites, en termes
   exacts : les intentions de M08b ont un seul auteur et ne viennent pas d'opérateurs ; les textes de M17 et M18 sont
   d'origine externe mais choisis et étiquetés au sein du projet (§10.4, §10.5, §15).

**Avant le premier lot :**
- le tag v1.1.0, auquel l'annexe I renvoie, est posé ;
- écrire `tests/test_report.py`, qui relie chaque nombre du `.tex` à sa source.

**Ensuite :**
- la rédaction se fait en quatre lots, avec une compilation PDF et votre relecture après chacun :
  1. Partie I ;
  2. Partie II ;
  3. Partie III ;
  4. Partie IV et les annexes ;
- aucun lot n'attend plus de résultat : M17 et M18 sont notés, et les affirmations s'arrêtent à C37.
