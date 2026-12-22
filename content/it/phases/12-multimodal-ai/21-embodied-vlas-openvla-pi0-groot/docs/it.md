# VLA embodied: RT-2, OpenVLA, π0, GR00T

> La prima volta che un modello ha letto una ricetta da un sito web e l'ha eseguita in un robot da cucina è stato con RT-2 (Google DeepMind, luglio 2023). RT-2 ha discretizzato le azioni come token di testo, ha fatto il co-fine-tuning di un VLM su dati web più dati di azioni robotiche e ha dimostrato che la conoscenza visione-linguaggio su scala web si trasferisce al controllo robotico. OpenVLA (giugno 2024) ha reso disponibile il riferimento open da 7B. La serie π0 di Physical Intelligence (2024-2025) ha aggiunto action expert basati su flow matching. GR00T N1 di NVIDIA (marzo 2025) ha portato il controllo a doppio sistema (System 1 / System 2) sui robot umanoidi su larga scala. La primitiva VLA (vision-language-action), un unico modello che vede, legge e agisce, è il ponte tra i modelli di comprensione di questa fase e i sistemi autonomi della Fase 15.

**Type:** Learn
**Languages:** Python (stdlib, action tokenizer + VLA inference skeleton), TypeScript
**Prerequisites:** Phase 12 · 05 (LLaVA), Phase 15 (Autonomous Systems, referenced)
**Time:** ~180 minutes

## Obiettivi di apprendimento

- Descrivere la tokenizzazione delle azioni: codifica a bin discreti (RT-2), token di azione efficienti FAST, azioni continue con flow matching (π0).
- Spiegare perché il co-fine-tuning su dati web + robot preserva il trasferimento di conoscenza generale verso compiti nuovi.
- Confrontare OpenVLA (7B open Llama+VLM), π0 (flow matching) e GR00T N1 (doppio sistema) sullo stesso compito robotico.
- Nominare il dataset Open X-Embodiment e il suo ruolo di corpus di addestramento di RT-X.

## Il problema

Un robot che svolge faccende domestiche a partire da istruzioni in linguaggio naturale è un obiettivo di ricerca fin dagli anni '70. La risposta degli anni 2020: un modello vision-language-action (VLA). La stessa architettura VLM usata per il VQA, ma l'output sono azioni (coppie dei giunti, pose dell'end-effector, comandi discreti) invece di testo.

Sfide specifiche dei VLA:

1. Gli spazi delle azioni sono continui (angoli dei giunti, forze) e ad alta dimensionalità (braccio a 7 DOF + gripper a 3 DOF = 10 dimensioni a 30 Hz).
2. I dati di addestramento specifici per i robot sono scarsi. Open X-Embodiment ha ~1M di traiettorie; le coppie testo-immagine del web sono più di 5B.
3. La frequenza di controllo conta. Un ciclo di controllo a 30 Hz significa un budget di 33 ms per azione.
4. Sicurezza. Un'azione sbagliata danneggia hardware, persone o cose.

## Il concetto

### Tokenizzazione delle azioni (RT-2)

Il trucco di RT-2: rappresentare ogni target di giunto come un token di testo quantizzato. Si discretizza l'intervallo normalizzato [-1, 1] in 256 bin e si associa ogni bin a un ID del vocabolario. Un'azione a 10 DOF diventa 10 token a ogni passo di controllo.

Si fa il co-fine-tuning di un VLM PaLM-X su una miscela di:

- Coppie immagine-testo dal web (captioning, VQA).
- Dimostrazioni robotiche, con l'azione espressa come token.

Il modello vede "pick up the red cube" (linguaggio) → immagine (visione) → sequenza di azione di 10 token (target dei giunti discretizzati). Il pretraining sul web preserva il trasferimento di conoscenza generale: RT-2 sa seguire "move towards the fast-moving object" anche se "fast-moving" non compare nei dati di addestramento.

Inferenza a 3-5 Hz nel paper di RT-2, limitata dalla decodifica autoregressiva del VLM.

### OpenVLA: il riferimento open da 7B

OpenVLA (Kim et al., giugno 2024) è l'equivalente open-weights di RT-2. Backbone Llama da 7B, doppio encoder visivo DINOv2 + SigLIP, tokenizzazione delle azioni su 256 bin.

Addestrato su Open X-Embodiment (970k traiettorie su 22 robot). Include il supporto al fine-tuning LoRA per adattarlo a nuovi robot.

Inferenza: 4-5 Hz su una A100 con quantizzazione. Abbastanza veloce per manipolazione lenta, non per controllo ad alta frequenza.

### Il tokenizer FAST: decodifica delle azioni più veloce

Pertsch et al. (2024) hanno mostrato che la tokenizzazione a bin discreti è inefficiente: la maggior parte delle azioni si concentra in una piccola regione dello spazio dei bin. FAST (Frequency-domain Action Sequence Tokenizer) comprime le sequenze di azioni tramite DCT e quantizza i coefficienti.

Una traiettoria di 30 passi diventa ~10 token FAST invece di 300 token a bin discreti. L'inferenza accelera di 3-5x senza perdita di qualità.

### π0 e le azioni con flow matching

π0 di Physical Intelligence (Black et al., ottobre 2024) sostituisce i token di azione discreti con un action expert basato su flow matching:

- Un piccolo transformer di azione legge gli stati nascosti del VLM e produce una sequenza continua di 50 passi di azione tramite rectified flow.
- La action head si addestra con la loss di flow matching; il pretraining del VLM resta invariato.
- Inferenza: l'intera sequenza di azioni viene emessa in ~5 passi di denoising, con un controllo effettivo a 50 Hz.

L'affermazione di π0: batte OpenVLA e Octo su un'ampia suite di compiti di manipolazione. La formulazione ad azioni continue preserva una fluidità che la discretizzazione distrugge.

π0.5 e π0-FAST sono aggiornamenti incrementali. π0-FAST combina la tokenizzazione FAST con il flow matching.

### GR00T N1: doppio sistema per gli umanoidi

GR00T N1 di NVIDIA (marzo 2025) è pensato per i robot umanoidi (>30 DOF, corpo intero):

- System 2: un grande VLM che legge scena + istruzione e produce sotto-obiettivi di alto livello a ~1 Hz.
- System 1: un piccolo transformer action-head che produce comandi dei giunti di basso livello a 50-100 Hz, condizionati dai sotto-obiettivi.

La divisione ricalca il pensiero veloce e lento di Kahneman: System 2 pianifica, System 1 agisce. Vantaggi: la pianificazione lenta, di dimensioni da VLM, non blocca il controllo veloce; System 1 resta piccolo per la latenza.

GR00T N1.7 (fine 2025) migliora lo scaling dei dati. GR00T fa il fine-tuning con dati sim-to-real da Omniverse.

### Open X-Embodiment

I dati di addestramento. RT-X (ottobre 2023) ha raccolto 22 dataset che coprono 1M di traiettorie su 22 robot. Open X-Embodiment è il corpus che usano tutti:

- ALOHA / Bridge V2 / Droid / RT-2 Kitchen / Language Table.
- Ogni campione: (stato del robot, viste delle camere, istruzione, sequenza di azioni).
- Igiene dell'addestramento: unificare lo spazio delle azioni, normalizzare gli intervalli dei giunti, ridimensionare le camere.

OpenVLA e π0 si addestrano su Open X-Embodiment. Il divario di dominio verso un robot specifico si chiude con il fine-tuning LoRA su 100-1000 dimostrazioni specifiche del compito.

### Co-fine-tuning contro solo robot

Il co-fine-tuning mescola dati VQA dal web con traiettorie robotiche. Il rapporto conta: troppo VQA e il modello dimentica le azioni; troppi dati robotici e il modello perde la conoscenza generale.

Il rapporto di RT-2: ~1:1. OpenVLA: ~0.5:1 web-robot. π0: simile. Il rapporto preciso è un iperparametro da regolare in base alla dimensione del dataset.

L'addestramento solo su robot produce modelli specifici per il compito che falliscono su istruzioni fuori distribuzione. Il co-fine-tuning è la differenza tra "pick up the red cube (in demo)" e "pick up the third largest object from the left (formulazione nuova)".

### Sicurezza e limiti delle azioni

Ogni VLA in produzione viene distribuito con:

- Limiti rigidi dei giunti (non si può applicare più coppia di quella prevista).
- Limiti di velocità (clipping morbido).
- Confini dello spazio di lavoro (l'end-effector non può uscire dal tavolo).
- Approvazione human-in-the-loop per i compiti nuovi.

Questi controlli stanno fuori dal VLA, nel livello di controllo. L'output del VLA è un suggerimento, non un comando.

```figure
mm-action-tokens
```

## Usalo

`code/main.py`:

- Implementa la tokenizzazione e la de-tokenizzazione delle azioni a 256 bin.
- Abbozza un tokenizer FAST basato su DCT + quantizzazione.
- Confronta il numero di token per passo di azione tra (bin discreti, FAST, flow continuo).
- Stampa un riepilogo della discendenza RT-2 → OpenVLA → π0 → GR00T.

## Mettilo in produzione

Questa lezione produce `outputs/skill-vla-action-format-picker.md`. Dato un compito robotico (manipolazione, navigazione, umanoide a corpo intero), sceglie tra bin discreti + RT-2, FAST + OpenVLA, flow matching + π0 o doppio sistema + GR00T.

## Esercizi

1. Un braccio a 10 DOF con frequenza di controllo di 30 Hz. La tokenizzazione a bin discreti con 256 bin emette quanti token al secondo? Un VLM da 7B riesce a starci dietro?

2. La tokenizzazione FAST comprime traiettorie di 30 passi in ~10 token. Cosa perde l'utente se la traiettoria contiene movimenti ad alta frequenza (per esempio suonare la batteria)?

3. La head a flow matching di π0 fa il denoising in ~5 passi. Confronta il throughput con la decodifica autoregressiva di OpenVLA a 4-5 Hz.

4. La divisione System 1 / System 2 di GR00T ricalca Kahneman. Proponi una divisione diversa (System 3?) che potrebbe aiutare la camminata bipede.

5. Leggi la Sezione 4 di Open X-Embodiment sulla cura dei dataset. Nomina le tre regole di curation che prevengono il domain leakage.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|-----------------|------------------------|
| VLA | "Vision-language-action" | Modello che prende immagine + istruzione e produce comandi di azione |
| Tokenizzazione delle azioni | "Bin discreti" | Quantizzare i target continui dei giunti in 256 bin per dimensione, ciascuno un ID del vocabolario |
| Tokenizer FAST | "Token di azione in frequenza" | DCT + quantizzazione per comprimere traiettorie di 30 passi in ~10 token |
| Co-fine-tune | "Mescola web + robot" | Addestrare su dati VQA dal web insieme alle dimostrazioni robotiche per preservare la conoscenza generale |
| Flow-matching action head | "Output continuo di π0" | Piccolo transformer che produce una sequenza di azione di 50 passi tramite rectified flow |
| System 1 / System 2 | "Controllo a doppio sistema" | Un grande VLM pianifica lentamente, una piccola action head agisce velocemente; il pattern di GR00T |
| Open X-Embodiment | "Dataset RT-X" | Dataset cross-robot da 1M di traiettorie; il corpus di addestramento |

## Letture consigliate

- [Brohan et al. — RT-2 (arXiv:2307.15818)](https://arxiv.org/abs/2307.15818)
- [Kim et al. — OpenVLA (arXiv:2406.09246)](https://arxiv.org/abs/2406.09246)
- [Black et al. — π0 (arXiv:2410.24164)](https://arxiv.org/abs/2410.24164)
- [NVIDIA — GR00T N1 (arXiv:2503.14734)](https://arxiv.org/abs/2503.14734)
- [Open X-Embodiment Collab — RT-X (arXiv:2310.08864)](https://arxiv.org/abs/2310.08864)
