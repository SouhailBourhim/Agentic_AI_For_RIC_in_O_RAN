# Écrire des demandes d'opérateur / Writing operator requests (M17)

*English below.*

## Français

Nous testons un agent qui lit les demandes d'un opérateur réseau et les transforme en objectif pour la
cellule. Jusqu'ici, toutes les phrases de test ont été écrites par le même auteur. Nous voulons savoir
comment l'agent se débrouille avec **votre** façon d'écrire.

**La cellule.** Une cellule 5G d'environ 75 à 80 Mb/s au total, partagée entre trois tranches (slices) :
- **eMBB** : le haut débit (vidéo, navigation) ;
- **URLLC** : le trafic critique, à faible latence ;
- **best effort** : tout le reste.

**Ce que l'opérateur peut demander.**
- Un débit minimum pour une ou plusieurs tranches.
- Une borne de latence (la cellule la tient sur la tranche URLLC).
- Une priorité entre tranches.
- La durée de la demande.

**Comment écrire.** Écrivez comme vous l'écririez à un collègue ou à un chatbot, en français ou en
anglais, avec les unités et les mots qui vous viennent naturellement. Il n'y a ni bonne ni mauvaise
façon : nous ne cherchons ni des phrases faciles ni des pièges, seulement les vôtres. Une ligne = un
message envoyé (il peut contenir plusieurs demandes).

**Deux tours, dans cet ordre** (fichier `m17_form.txt`) :
1. **Lignes 1 à 10, libres.** Ce qui vous vient, sans liste.
2. **Lignes 11 à 20, avec un style.** Indiquez pour chaque ligne le style que vous avez visé :
   `simple`, `vague`, `plusieurs` (plusieurs demandes dans un message), `jargon` (vocabulaire 3GPP/O-RAN),
   `familier` (abréviations, fautes de frappe), `contexte` (fait référence à avant : « annule ça »,
   « comme tout à l'heure »), `hors-sujet` (quelque chose que la cellule ne sait pas faire).
   Utilisez au moins quatre styles différents.

**Ne regardez pas, pendant l'écriture :** le dossier `eval/intents/`, `agent/prompts.py`, ni les notes
du projet sur l'extraction. Faites le formulaire libre **avant** d'ouvrir la feuille de reformulation
(`m17_sheets/`). Comptez une demi-heure par fichier.

## English

We are testing an agent that reads a network operator's requests and turns them into an objective for
the cell. So far every test sentence was written by the same author. We want to know how the agent
copes with **your** way of writing.

**The cell.** One 5G cell of about 75 to 80 Mb/s in total, shared by three slices:
- **eMBB**: broadband (video, browsing);
- **URLLC**: critical, low-latency traffic;
- **best effort**: everything else.

**What the operator can ask for.**
- A minimum throughput for one or more slices.
- A latency bound (the cell holds it on the URLLC slice).
- A priority between slices.
- How long the request lasts.

**How to write.** Write as you would to a colleague or a chatbot, in French or English, with the units
and words that come naturally. There is no right or wrong way: we want neither easy sentences nor
traps, only yours. One line = one message sent (it may hold several requests).

**Two rounds, in this order** (file `m17_form.txt`):
1. **Lines 1 to 10, free.** Whatever comes to mind, no list.
2. **Lines 11 to 20, with a style.** For each line, give the style you aimed at:
   `plain`, `vague`, `several` (several requests in one message), `jargon` (3GPP/O-RAN vocabulary),
   `informal` (abbreviations, typos), `context` (refers to earlier: "undo that", "same as before"),
   `out-of-scope` (something the cell cannot do). Use at least four different styles.

**While writing, don't look at** the `eval/intents/` folder, `agent/prompts.py`, or the project's notes
on extraction. Fill the free form **before** opening the paraphrase sheet (`m17_sheets/`). About half
an hour per file.
