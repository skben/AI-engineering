# Notebook Jupyter

> I notebook sono il banco di laboratorio dell'AI engineering. Qui fai i prototipi, poi sposti in produzione ciò che funziona.

**Type:** Build
**Languages:** Python
**Prerequisites:** Phase 0, Lesson 01
**Time:** ~30 minutes

## Obiettivi di apprendimento

- Installare e avviare JupyterLab, Jupyter Notebook o VS Code con l'estensione Jupyter
- Usare i magic command (`%timeit`, `%%time`, `%matplotlib inline`) per fare benchmark e visualizzare i risultati direttamente nel notebook
- Distinguere quando usare i notebook e quando gli script, e applicare il flusso di lavoro "esplora nei notebook, rilascia negli script"
- Riconoscere ed evitare le trappole più comuni dei notebook: esecuzione fuori ordine, stato nascosto e memory leak

## Il problema

Ogni paper, tutorial e competizione Kaggle di AI usa i notebook Jupyter. Ti permettono di eseguire il codice a pezzi, vedere gli output subito sotto, mescolare codice e spiegazioni e iterare velocemente. Se provi a imparare l'AI senza notebook, è come fare i compiti di matematica senza un foglio di brutta.

Ma i notebook hanno delle trappole vere. Le persone li usano per tutto, comprese le cose per cui sono pessimi. Sapere quando usare un notebook e quando uno script ti eviterà incubi di debug più avanti.

## Il concetto

Un notebook è una lista di celle. Ogni cella contiene codice oppure testo.

```mermaid
graph TD
    A["**Markdown Cell**\n# My Experiment\nTesting learning rate 0.01"] --> B["**Code Cell** ► Run\nmodel.fit(X, y, lr=0.01)\n---\nOutput: loss = 0.342"]
    B --> C["**Code Cell** ► Run\nplt.plot(losses)\n---\nOutput: inline plot"]
```

Il kernel è un processo Python che gira in background. Quando esegui una cella, il notebook invia il codice al kernel, che lo esegue e restituisce il risultato. Tutte le celle condividono lo stesso kernel, quindi le variabili persistono da una cella all'altra.

```mermaid
graph LR
    A[Notebook UI] <--> B[Kernel\nPython process]
    B --> C[Keeps variables in memory]
    B --> D[Runs cells in whatever order you click]
    B --> E[Dies when you restart it]
```

Quel "in qualunque ordine clicchi" è insieme il superpotere e il modo più facile per spararsi sui piedi.

```figure
s0-cell-order
```

## Costruiscilo

### Passo 1: scegli l'interfaccia

Tre opzioni, un solo formato:

| Interfaccia | Installazione | Ideale per |
|-----------|---------|----------|
| JupyterLab | `pip install jupyterlab` poi `jupyter lab` | Esperienza da IDE completo, più schede, file browser, terminale |
| Jupyter Notebook | `pip install notebook` poi `jupyter notebook` | Semplice, leggero, un notebook alla volta |
| VS Code | Installa l'estensione "Jupyter" | È già nel tuo editor, integrazione con git, debug |

Tutte e tre leggono e scrivono lo stesso file `.ipynb`. Scegli quella che preferisci. JupyterLab è la più diffusa nel lavoro di AI.

```bash
pip install jupyterlab
jupyter lab
```

### Passo 2: le scorciatoie da tastiera che contano

Lavori in due modalità. Premi `Escape` per la modalità comando (barra blu a sinistra), `Enter` per la modalità modifica (barra verde).

**Modalità comando (le più usate):**

| Tasto | Azione |
|-----|--------|
| `Shift+Enter` | Esegue la cella e passa alla successiva |
| `A` | Inserisce una cella sopra |
| `B` | Inserisce una cella sotto |
| `DD` | Elimina la cella |
| `M` | Converte in markdown |
| `Y` | Converte in codice |
| `Z` | Annulla l'operazione sulla cella |
| `Ctrl+Shift+H` | Mostra tutte le scorciatoie |

**Modalità modifica:**

| Tasto | Azione |
|-----|--------|
| `Tab` | Autocompletamento |
| `Shift+Tab` | Mostra la firma della funzione |
| `Ctrl+/` | Attiva/disattiva il commento |

`Shift+Enter` è quella che userai mille volte al giorno. Imparala per prima.

### Passo 3: tipi di cella

Le **celle di codice** eseguono Python e mostrano l'output:

```python
import numpy as np
data = np.random.randn(1000)
data.mean(), data.std()
```

Output: `(0.0032, 0.9987)`

Le **celle markdown** mostrano testo formattato. Usale per documentare cosa stai facendo e perché. Supportano titoli, grassetto, corsivo, formule LaTeX (`$E = mc^2$`), tabelle e immagini.

### Passo 4: magic command

Questi non sono Python. Sono comandi specifici di Jupyter che iniziano con `%` (line magic) o `%%` (cell magic).

**Misura il tempo del tuo codice:**

```python
%timeit np.random.randn(10000)
```

Output: `45.2 us +/- 1.3 us per loop`

```python
%%time
model.fit(X_train, y_train, epochs=10)
```

Output: `Wall time: 2.34 s`

`%timeit` esegue il codice molte volte e fa la media. `%%time` lo esegue una volta sola. Usa `%timeit` per i microbenchmark e `%%time` per i cicli di addestramento.

**Abilita i grafici inline:**

```python
%matplotlib inline
```

Ora ogni `plt.plot()` o `plt.show()` viene mostrato direttamente nel notebook.

**Installa pacchetti senza uscire dal notebook:**

```python
!pip install scikit-learn
```

Il prefisso `!` esegue qualsiasi comando di shell.

**Controlla le variabili d'ambiente:**

```python
%env CUDA_VISIBLE_DEVICES
```

### Passo 5: mostra output ricchi nel notebook

I notebook mostrano automaticamente l'ultima espressione di una cella. Ma puoi controllare questo comportamento:

```python
import pandas as pd

df = pd.DataFrame({
    "model": ["Linear", "Random Forest", "Neural Net"],
    "accuracy": [0.72, 0.89, 0.94],
    "training_time": [0.1, 2.3, 45.6]
})
df
```

Questo produce una tabella HTML formattata, non un dump di testo. Lo stesso vale per i grafici:

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(8, 4))
plt.plot([1, 2, 3, 4], [1, 4, 2, 3])
plt.title("Inline Plot")
plt.show()
```

Il grafico compare subito sotto la cella. Ecco perché i notebook dominano il lavoro di AI: vedi insieme i dati, il grafico e il codice.

Per le immagini:

```python
from IPython.display import Image, display
display(Image(filename="architecture.png"))
```

### Passo 6: Google Colab

Colab è un notebook Jupyter gratuito nel cloud. Ti dà una GPU, librerie preinstallate e l'integrazione con Google Drive. Non serve alcuna configurazione.

1. Vai su [colab.research.google.com](https://colab.research.google.com)
2. Carica un qualsiasi file `.ipynb` di questo corso
3. Runtime > Cambia tipo di runtime > GPU T4 (gratuita)

Differenze tra Colab e Jupyter in locale:
- I file non persistono tra una sessione e l'altra (salvali su Drive o scaricali)
- Preinstallati: numpy, pandas, matplotlib, torch, tensorflow, sklearn
- `from google.colab import files` per caricare/scaricare file
- `from google.colab import drive; drive.mount('/content/drive')` per uno storage persistente
- Le sessioni scadono dopo 90 minuti di inattività (piano gratuito)

## Usalo

### Notebook o script: quando usare cosa

| Usa i notebook per | Usa gli script per |
|-------------------|-----------------|
| Esplorare un dataset | Pipeline di addestramento |
| Fare il prototipo di un modello | Utility riutilizzabili |
| Visualizzare i risultati | Tutto ciò che ha `if __name__` |
| Spiegare il tuo lavoro | Codice che gira a orari programmati |
| Esperimenti veloci | Codice di produzione |
| Esercizi del corso | Pacchetti e librerie |

La regola: **esplora nei notebook, rilascia negli script**.

Un flusso di lavoro comune nell'AI:
1. Esplora i dati in un notebook
2. Fai il prototipo del modello nel notebook
3. Quando funziona, sposta il codice in file `.py`
4. Importa quei file `.py` di nuovo nel notebook per ulteriori esperimenti

### Trappole comuni

**Esecuzione fuori ordine.** Esegui la cella 5, poi la 2, poi la 7. Il notebook funziona sulla tua macchina, ma si rompe quando qualcun altro lo esegue dall'inizio alla fine. Soluzione: Kernel > Restart & Run All prima di condividerlo.

**Stato nascosto.** Elimini una cella, ma la variabile che aveva creato è ancora in memoria. Il notebook sembra pulito ma dipende da una cella fantasma. Soluzione: riavvia il kernel regolarmente.

**Memory leak.** Carichi un dataset da 4GB, addestri un modello, carichi un altro dataset. Non viene liberato niente. Soluzione: `del variable_name` e `gc.collect()`, oppure riavvia il kernel.

## Mettilo in produzione

Questa lezione produce:
- `outputs/prompt-notebook-helper.md` per fare il debug dei problemi dei notebook

## Esercizi

1. Apri JupyterLab, crea un notebook e usa `%timeit` per confrontare una list comprehension con numpy nella creazione di un array di 100,000 numeri casuali
2. Crea un notebook con celle markdown e celle di codice che carichi un CSV, mostri un dataframe e disegni un grafico. Poi esegui Kernel > Restart & Run All per verificare che funzioni dall'inizio alla fine
3. Prendi il codice da `code/notebook_tips.py`, incollalo in un notebook Colab ed eseguilo con una GPU gratuita

### Suggerimenti

**Esercizio 1.** Avvia JupyterLab con `jupyter lab`, poi metti ciascuna versione in una cella separata che inizia con `%timeit`. Usa la stessa dimensione di 100,000 in entrambe le celle, così i due tempi misurano lo stesso lavoro.

**Esercizio 2.** Usa `pd.read_csv` per i dati, mostra il dataframe come ultima riga di una cella e disegna il grafico con `df.plot()` o con matplotlib. Dopo Kernel > Restart & Run All, ogni cella deve mostrare un numero nel contatore di esecuzione e nessuna cella deve mostrare un errore.

**Esercizio 3.** In Colab, seleziona Runtime > Cambia tipo di runtime > GPU prima di incollare il codice. L'esecuzione è corretta quando ogni funzione in `code/notebook_tips.py` stampa la propria sezione e `torch.cuda.is_available()` restituisce `True` in una cella.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Kernel | "La cosa che esegue il mio codice" | Un processo Python separato che esegue le celle e tiene le variabili in memoria |
| Cella | "Un blocco di codice" | Un'unità eseguibile in modo indipendente in un notebook, di codice o di markdown |
| Magic command | "Trucchi di Jupyter" | Comandi speciali con prefisso `%` o `%%` che controllano l'ambiente del notebook |
| `.ipynb` | "Il file del notebook" | Un file JSON che contiene celle, output e metadati. Sta per IPython Notebook |

## Letture consigliate

- [Documentazione di JupyterLab](https://jupyterlab.readthedocs.io/) per l'insieme completo delle funzionalità
- [FAQ di Google Colab](https://research.google.com/colaboratory/faq.html) per i limiti e le funzionalità specifiche di Colab
- [28 consigli per Jupyter Notebook](https://www.dataquest.io/blog/jupyter-notebook-tips-tricks-shortcuts/) per le scorciatoie da utente esperto
