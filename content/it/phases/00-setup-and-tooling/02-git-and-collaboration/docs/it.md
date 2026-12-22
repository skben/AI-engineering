# Git e collaborazione

> Il controllo di versione non è facoltativo. Ogni esperimento, ogni modello, ogni lezione che costruisci qui viene tracciato.

**Type:** Learn
**Languages:** --
**Prerequisites:** Phase 0, Lesson 01
**Time:** ~30 minutes

## Obiettivi di apprendimento

- Configurare l'identità di git e usare il flusso di lavoro quotidiano di add, commit e push
- Creare e unire (merge) branch per esperimenti isolati, senza rompere main
- Scrivere un `.gitignore` che escluda i checkpoint dei modelli e i file binari di grandi dimensioni
- Navigare la cronologia dei commit con `git log` per capire come si è evoluto il progetto

## Il problema

Stai per scrivere centinaia di file di codice nell'arco di 20 fasi. Senza controllo di versione perderai lavoro, romperai cose che non potrai annullare e non avrai modo di collaborare con altre persone.

Git è lo strumento. GitHub è dove vive il codice. Questa lezione copre ciò che ti serve per questo corso, e niente di più.

## Il concetto

```mermaid
sequenceDiagram
    participant WD as Working Directory
    participant SA as Staging Area
    participant LR as Local Repo
    participant R as Remote (GitHub)
    WD->>SA: git add
    SA->>LR: git commit
    LR->>R: git push
    R->>LR: git fetch
    LR->>WD: git pull
```

Tre cose da ricordare:
1. Salva spesso (`git commit`)
2. Fai push sul remote (`git push`)
3. Crea un branch per gli esperimenti (`git checkout -b experiment`)

```figure
s0-commit-dag
```

## Costruiscilo

### Passo 1: configura git

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

### Passo 2: il flusso di lavoro quotidiano

```bash
git status
git add file.py
git commit -m "Add perceptron implementation"
git push origin main
```

### Passo 3: branch per gli esperimenti

```bash
git checkout -b experiment/new-optimizer

# ... make changes, commit ...

git checkout main
git merge experiment/new-optimizer
```

### Passo 4: lavorare con il repo di questo corso

Non puoi fare push direttamente sul repo del corso: solo i maintainer hanno accesso in scrittura. Prima fanne un fork su GitHub (il pulsante Fork, in alto a destra), così `origin` punta alla tua copia:

```bash
git clone https://github.com/YOUR-USERNAME/ai-engineering-from-scratch.git
cd ai-engineering-from-scratch

git checkout -b my-progress
# work through lessons, commit your code
git push origin my-progress
```

## Usalo

Per questo corso ti servono esattamente questi comandi:

| Comando | Quando |
|---------|------|
| `git clone` | Per scaricare il repo del corso |
| `git add` + `git commit` | Per salvare il tuo lavoro |
| `git push` | Per farne il backup su GitHub |
| `git checkout -b` | Per provare qualcosa senza rompere main |
| `git log --oneline` | Per vedere cosa hai fatto |

Tutto qui. Per questo corso non ti servono rebase, cherry-pick o submodule.

## Esercizi

1. Fai il fork di questo repo, clona il tuo fork, crea un branch chiamato `my-progress`, crea un file, fanne il commit e il push
2. Crea un `.gitignore` che escluda i file di checkpoint dei modelli (`.pt`, `.pth`, `.safetensors`)
3. Guarda la cronologia dei commit di questo repo con `git log --oneline` e leggi come sono state aggiunte le lezioni

### Suggerimenti

**Esercizio 1.** Clicca su Fork in GitHub, poi esegui `git clone` sull'URL del tuo fork. Dopo `git push -u origin my-progress`, apri il tuo fork su GitHub e verifica che l'elenco dei branch mostri `my-progress` con il tuo file.

**Esercizio 2.** Aggiungi un pattern per ogni estensione, per esempio `*.pt`, a un file `.gitignore` nella radice del repository. Crea un file vuoto per ciascuna estensione ed esegui `git status`: nessuno di questi deve comparire nell'elenco dei file non tracciati.

**Esercizio 3.** Esegui `git log --oneline` e poi `git log --oneline -- phases/00-setup-and-tooling` per mostrare solo i commit che hanno modificato questa fase. Scegli un commit ed esegui `git show --stat <hash>` per vedere quali file di lezione ha aggiunto.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|----------------------|
| Commit | "Salvare" | Un'istantanea dell'intero progetto in un certo momento |
| Branch | "Una copia" | Un puntatore a un commit che avanza man mano che lavori |
| Merge | "Unire il codice" | Prendere le modifiche di un branch e applicarle a un altro |
| Remote | "Il cloud" | Una copia del tuo repo ospitata altrove (GitHub, GitLab) |
