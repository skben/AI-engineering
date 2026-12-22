# Scrittore di paper

> Uno scheletro LaTeX è un contratto tra il ricercatore e il compositore tipografico. Se il contratto viene violato il documento non compila, e il fallimento è rumoroso. Costruisci prima lo scheletro, poi riempilo.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 19 lessons 50-53
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Trattare un paper di ricerca come un artefatto strutturato con un grafo di sezioni noto, non come un documento libero.
- Generare uno scheletro LaTeX che dichiara abstract, sezioni, slot per le figure e chiavi bibliografiche prima che venga scritta qualsiasi prosa.
- Iniettare nello scheletro le figure provenienti dagli output degli esperimenti (percorsi e didascalie) tramite un meccanismo di slot deterministico.
- Collegare un generatore di prosa finto che riempie ogni sezione a partire da un outline strutturato, così l'harness è testabile senza un modello.
- Emettere un unico `paper.tex`, un `references.bib` e un manifest che elenca ogni figura referenziata e ogni citazione usata.

```figure
ch-paper-skeleton
```

## Perché prima lo scheletro

Una bozza che nasce come prosa accumula debito strutturale. L'introduzione si ritrova con tre paragrafi che dovrebbero stare nei lavori correlati. Una figura viene referenziata prima di essere definita. La bibliografia finisce con tre chiavi per lo stesso paper. Quando l'autore se ne accorge, il costo di riscrittura è più alto del costo di scrittura.

Uno scheletro inverte la situazione. La struttura viene dichiarata in anticipo come dato. Le sezioni sono slot con nome e ordine. Le figure sono slot con id e didascalia. Le chiavi bibliografiche sono dichiarate in cima insieme alle voci a cui puntano. La prosa viene generata in quegli slot uno alla volta. L'harness può validare, prima che venga scritta qualsiasi prosa, che ogni figura abbia uno slot, che ogni citazione abbia una voce e che ogni sezione compaia nell'indice.

È la stessa disciplina che le lezioni precedenti hanno applicato a piani, chiamate di strumenti e trace. La struttura è il contratto.

## La forma di Paper

```mermaid
flowchart TB
    Paper[Paper] --> Meta[metadata]
    Paper --> Sections[sections list]
    Paper --> Figures[figures list]
    Paper --> Bib[bibliography list]
    Meta --> Title[title]
    Meta --> Authors[authors]
    Meta --> Abstract[abstract]
    Sections --> Sec1[Section: id, title, body, cites]
    Figures --> Fig1[Figure: id, path, caption, label]
    Bib --> Entry1[BibEntry: key, fields]
```

Ogni campo è un semplice dato Python. Il renderer è una funzione pura da `Paper` a una stringa LaTeX. L'harness può ispezionare il paper prima del rendering: contare le sezioni, elencare i file di figura mancanti, controllare che ogni `\cite{key}` abbia un `BibEntry` corrispondente.

## Il contratto di rendering

Il renderer garantisce tre proprietà. Primo, ogni slot di figura nello scheletro emette un blocco `\begin{figure}` con un'etichetta stabile della forma `fig:<id>`. Secondo, ogni sezione emette un `\section{}` con un'etichetta stabile della forma `sec:<id>`, così i riferimenti incrociati funzionano. Terzo, la bibliografia emette un blocco `\bibliography` il cui `references.bib` contiene esattamente le voci dichiarate sul paper, né più né meno.

Violare una qualsiasi di queste proprietà è un errore di rendering, non un avviso. Lo scheletro è il contratto; un rendering che scarta in silenzio una figura è una rottura del contratto.

## Iniezione delle figure dagli esperimenti

Le lezioni precedenti di questo percorso hanno prodotto gli output degli esperimenti come manifest JSON. Ogni manifest porta una lista di artefatti con percorsi e brevi didascalie. Lo scrittore di paper legge quel manifest e produce record `Figure`.

```mermaid
flowchart LR
    Exp[experiment.json] --> Reader[read_experiment_manifest]
    Reader --> Figs[Figure list]
    Figs --> Paper[Paper.figures]
    Paper --> Render[render_latex]
    Render --> Out[paper.tex]
```

L'iniezione è deterministica. Gli id delle figure derivano dal nome dell'esperimento più un contatore monotono. Le didascalie vengono dal manifest. I percorsi vengono normalizzati rispetto alla directory di output del paper, così il LaTeX compila anche quando gli output dell'esperimento stanno altrove sul disco.

## Il generatore di prosa finto

La lezione non chiama un modello. Un `MockProseGenerator` legge la forma di un outline ed emette prosa in modo deterministico. La forma dell'outline è una breve stringa per sezione. Il generatore espande quella stringa in due brevi paragrafi con il titolo della sezione intrecciato nel testo. La prosa generata cita figure e citazioni esattamente quando l'outline le dichiara.

Questo basta a testare ogni comportamento dello scrittore. Un'implementazione reale sostituirebbe il generatore con una chiamata a un modello. L'harness intorno non cambia. Questo è il valore di dichiarare il generatore di prosa come callable: il test ne sostituisce uno deterministico, la produzione ne sostituisce uno basato su un modello, il resto della pipeline è identico.

## L'output del manifest

Lo scrittore emette tre file nella directory di output.

```mermaid
flowchart TB
    Writer[PaperWriter.write] --> Tex[paper.tex]
    Writer --> Bib[references.bib]
    Writer --> Man[manifest.json]
    Man --> F[figures referenced]
    Man --> C[citations used]
    Man --> S[sections rendered]
```

Il manifest è ciò che legge un valutatore a valle o un ciclo di critica. Non analizza il LaTeX; legge il manifest. La lezione successiva, il ciclo di critica, prende questo manifest come input e produce una lista di feedback. Ecco perché il manifest fa parte del contratto e il LaTeX no.

## Controlli di validazione

Lo scrittore esegue quattro controlli prima di scrivere qualsiasi file.

1. Ogni id di figura è unico all'interno del paper.
2. Il campo `cites` di ogni sezione fa riferimento a una chiave bibliografica dichiarata sul paper.
3. L'abstract non è vuoto.
4. Il titolo non è vuoto.

Un controllo fallito solleva `PaperValidationError` con un motivo preciso. L'harness mostra il motivo come modalità di fallimento. Non esiste scrittura parziale: o vengono emessi tutti e tre i file, o nessuno.

## Come leggere il codice

`code/main.py` definisce `Paper`, `Section`, `Figure`, `BibEntry`, `PaperValidationError`, `MockProseGenerator`, `PaperWriter` e una funzione `render_latex`. Il metodo `write` prende una directory di output ed emette `paper.tex`, `references.bib` e `manifest.json`. L'helper `read_experiment_manifest` converte una lista di manifest di esperimenti in record `Figure`.

`code/tests/test_paper_writer.py` copre: rendering dello scheletro senza sezioni, rendering completo con due sezioni e due figure, controllo di citazione mancante, controllo di id di figura duplicato, contenuto del manifest e il contratto della stringa LaTeX (ogni sezione emette un `\section{}`, ogni figura emette un `\begin{figure}`).

## Andare oltre

Due estensioni che un'implementazione reale vorrà. Primo, il rendering multiformato: la stessa forma `Paper` compila in Markdown per i post di blog e in HTML per le anteprime. Il renderer diventa una strategia su `Paper`. Secondo, l'arricchimento delle citazioni: lo scrittore recupera le voci BibTeX a partire da una chiave di citazione, data una cache locale di DOI. Entrambe aggiungono valore, entrambe si possono aggiungere senza toccare il contratto dello scheletro.

Lo scheletro è la scommessa. Sezioni, figure e citazioni dichiarate come dati, prosa generata negli slot, manifest emesso accanto al LaTeX. Ogni altro miglioramento si compone sopra.
