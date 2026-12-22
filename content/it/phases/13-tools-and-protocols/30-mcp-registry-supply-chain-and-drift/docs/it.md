# Supply chain del registry MCP: ammissione, drift e rollback

> Una voce del registry ti dice che cosa ha dichiarato un publisher. L'ammissione in produzione dimostra che cosa hai scaricato, che cosa hai osservato, che cosa hai approvato e che cosa puoi ripristinare in sicurezza.

**Type:** Build
**Languages:** Python, TypeScript
**Prerequisites:** Phase 13 · 17 (gateways and registries), Phase 13 · 18 (production authentication)
**Time:** ~90 minutes

## Obiettivi di apprendimento

- Separare pubblicazione nel Registry, provenienza del pacchetto, discovery a runtime e approvazione locale.
- Verificare il namespace di un server MCP senza fidarti del nome contenuto nel suo stesso record.
- Fissare (pin) le evidenze immutabili di pubblicazione, sorgente di esecuzione, provenienza e descrittore live.
- Rilevare i cambi di stato del registry e il drift a runtime dopo l'ammissione.
- Riportare il routing a una versione già ammessa senza riscrivere la storia.
- Mantenere un ledger di ammissione a prova di manomissione che spiega ogni decisione.

## Il problema

Trovi `com.example/inventory` in un registry. La descrizione sembra corretta. Il pacchetto esiste. Il server risponde a `server/discover`.

Non è un fatto solo. È una catena di fatti che arrivano da autorità diverse:

1. Un publisher autenticato per un namespace ha inviato un record.
2. Un package registry ha servito un artefatto con un'identità e un digest precisi.
3. Un endpoint in esecuzione ha riportato una versione del protocollo, le capability, i tool e alcune informazioni diagnostiche sul server.
4. La tua organizzazione ha deciso che proprio questa combinazione era consentita.

Ridurre tutto a «è nel registry, quindi mi fido» crea un punto cieco nella supply chain. Una pubblicazione valida può comunque essere deprecata. Il tag di un pacchetto può puntare a un artefatto inatteso se non fissi il suo digest. Un server può aggiungere un tool distruttivo dopo la revisione. Un rollback può scegliere in silenzio una versione che non è mai stata ammessa.

La soluzione è un admission controller con evidenze a ogni confine.

## Il registry è un indice, non il tuo sistema di approvazione

Il Registry MCP ufficiale conserva i metadati dei server. Il suo record `server.json` nomina la versione di un server e dichiara uno o più pacchetti o endpoint remoti. Le regole di pubblicazione prevedono l'autenticazione del namespace, la verifica della proprietà del pacchetto, regole ristrette per il registry e un'unica posizione per i metadati del publisher.

Questi controlli rispondono a domande di pubblicazione. La tua policy di produzione risponde ancora alle domande di deploy:

| Confine | Domanda | Chi possiede l'evidenza |
|---|---|---|
| Namespace | Il publisher poteva usare questo nome? | Autenticazione del Registry più il tuo input di namespace verificato |
| Record | Che cosa ha dichiarato il publisher per questa versione? | Digest immutabile di `server.json` |
| Sorgente di esecuzione | Quale pacchetto o endpoint remoto verrà eseguito? | Campi della sorgente dichiarata, esito della verifica di proprietà, transport e digest attendibile |
| Runtime | Che cosa espone ora l'endpoint? | `server/discover` e descrittori dei tool |
| Ammissione | La tua policy ha approvato proprio questo insieme? | Pin locale e voce del ledger |
| Operazioni | È ancora sicuro, e che cosa può sostituirlo? | Controlli di drift, sincronizzazione dello stato, health e route di rollback |

La versione dello schema del Registry e la versione del protocollo MCP sono indipendenti. Un record può usare lo schema server pubblicato `2025-12-11` mentre il server live supporta MCP `2026-07-28`. Non dedurre mai l'una dall'altra.

```figure
mcp-registry-admission
```

## Sette controlli in una sola decisione di ammissione

### 1. Verifica del namespace

I nomi del Registry ufficiale usano namespace autenticati. Un dominio verificato può corrispondere a un prefisso di dominio invertito. Per esempio, il controllo di `example.com` può stabilire `com.example/*`.

Non accettare un controllo di prefisso sulla stringa:

```python
server_name.startswith("com.example")
```

Così accetti anche `com.exampleevil/tool`. Dividi il nome su `/`, richiedi uno slug non vuoto e confronta il segmento di namespace in modo esatto. Soprattutto, passa all'ammissione il namespace verificato preso dal risultato dell'autenticazione. Non ricavare la fiducia dal record non attendibile.

I namespace basati su GitHub e quelli basati su dominio usano percorsi di autenticazione diversi. Normalizza entrambi in un unico input di ammissione: la stringa esatta del namespace verificato.

### 2. Join di provenienza

Per il record di un pacchetto, la dichiarazione e l'artefatto scaricato devono combaciare su campi espliciti:

- tipo di package registry
- identificatore del pacchetto
- versione del pacchetto
- esito verificato della proprietà
- digest dell'artefatto scaricato

Valida anche il transport dichiarato del pacchetto. Un record con il solo endpoint remoto è valido e non va rifiutato per l'assenza di un pacchetto. Per una sorgente remota, collega l'URL dichiarato e il tipo di transport alla proprietà dell'endpoint verificata in modo indipendente e a un digest dell'evidenza attendibile della connessione o del deployment.

Il codice della lezione supporta entrambi i tipi di sorgente e calcola l'hash della sorgente scelta insieme alla sorgente del Registry, al nome del server, alla versione del Registry, al digest del record e al digest dell'evidenza. Il digest di provenienza che ne risulta è un puntatore compatto all'intero insieme di evidenze. Non sostituisce la conservazione delle evidenze.

Non accettare mai un digest fornito solo dall'artefatto che stai cercando di verificare. Calcolalo a un confine di fetch attendibile, oppure ricevilo da un servizio di pacchetti di cui convalidi il risultato della verifica.

### 3. Fissa la decisione, non solo la versione

Le versioni del Registry sono identificatori di pubblicazione univoci. I metadati pubblicati sono immutabili. Un record modificato richiede una nuova versione. Il versionamento semantico è raccomandato, ma il Registry non lo impone e non accetta intervalli di versione.

Quindi `^1.4` non è un pin di ammissione. E non lo è nemmeno «latest». Un pin utile contiene:

```json
{
  "server": "com.example/inventory",
  "version": "1.0.0",
  "recordDigest": "...",
  "source": {"kind": "package", "registryType": "pypi"},
  "sourceDigest": "...",
  "toolsetDigest": "...",
  "provenanceDigest": "...",
  "registryStatus": "active"
}
```

Fissare più livelli ti permette di individuare quale confine è cambiato. Un cambio del digest del record sotto la stessa versione del Registry è un errore di integrità del Registry. Un cambio del digest della sorgente sotto la stessa coordinata di pacchetto o lo stesso deployment remoto è un errore di integrità della sorgente di esecuzione. Un cambio del digest del toolset è drift a runtime.

### 4. Rilevamento del drift live

L'ammissione dovrebbe osservare il server che riceverà davvero il traffico. Chiama `server/discover`, elenca o ottieni in altro modo i descrittori dei tool esposti attraverso il tuo percorso attendibile, e verifica che:

- `2026-07-28` sia in `supportedVersions`
- tutte le capability richieste localmente siano presenti
- ogni descrittore di tool abbia l'identità e la superficie di schema richieste
- il digest normalizzato del descrittore corrisponda al pin ammesso nei controlli successivi

Il valore opzionale `_meta["io.modelcontextprotocol/serverInfo"]` nel risultato è contesto di visualizzazione, log e debug dichiarato dal server stesso. Registralo come evidenza diagnostica, ma non usarlo mai per stabilire namespace, proprietà del pacchetto, proprietà dell'endpoint, ammissione o qualsiasi altra decisione di sicurezza. Un alias diretto `serverInfo` fuori da `_meta` non è il campo del contratto e non va promosso a evidenza diagnostica.

Normalizza solo i campi il cui ordine non ha significato. L'esempio ordina l'elenco dei tool per nome stabile prima di calcolare l'hash, quindi un cambio innocuo nell'ordine dell'elenco non causa drift. Non scarta nessun campo del descrittore. Un nuovo tool, uno schema modificato, una descrizione modificata o nuove annotazioni cambiano il pin.

L'esempio tratta come drift i descrittori malformati e qualsiasi cambio del digest del descrittore, mette in quarantena il pin, rimuove la sua route attiva e blocca quella versione come target di rollback. Una policy di produzione può consentire una modifica editoriale solo attraverso una nuova revisione, perché le descrizioni influenzano la scelta dei tool da parte del modello. I metadati «estetici» possono cambiare il comportamento dell'agent.

### 5. Lo stato del Registry è stato live

L'API del Registry allega un oggetto `_meta` a livello di risposta accanto a ogni record di server. I campi gestiti dal Registry stanno sotto `_meta["io.modelcontextprotocol.registry/official"]`. Passa all'ammissione l'oggetto `_meta` della risposta e leggi `_meta["io.modelcontextprotocol.registry/official"].status`. Un valore diretto `_meta.status` non è la forma ufficiale sul wire. Non confondere i metadati della risposta con il `_meta` del record di pubblicazione. Lo stato può essere:

- `active`: restituito per impostazione predefinita e idoneo all'ammissione locale
- `deprecated`: ancora individuabile con un avviso, ma non più una scelta automatica sicura
- `deleted`: nascosto per impostazione predefinita, mentre il record storico resta disponibile nelle viste dei record eliminati o incrementali

Sincronizza lo stato dopo l'ammissione. Se una versione attiva diventa deprecata o eliminata, metti in quarantena il suo pin e smetti di instradarle nuovo lavoro. Conserva le evidenze. L'eliminazione dall'elenco predefinito non ti autorizza a cancellare il tuo audit trail.

I metadati personalizzati forniti dal publisher stanno solo sotto `_meta.io.modelcontextprotocol.registry/publisher-provided` in un record di pubblicazione. I metadati di risposta gestiti dal Registry sono separati. Non lasciare che un publisher imposti il proprio stato ufficiale.

### 6. Rollback significa ripristinare la route

Una pubblicazione immutabile non viene modificata durante il rollback. Il rollback sceglie un pin già ammesso e attualmente idoneo e cambia la route attiva.

Un target sicuro deve:

1. Avere un record di ammissione completato.
2. Avere ancora uno stato Registry `active` secondo la tua policy.
3. Non essere in quarantena per evidenze di runtime o di sicurezza.
4. Risolvere ancora al pacchetto fissato e all'insieme di descrittori live.
5. Superare gli health check correnti.

L'esempio si concentra sulle prime tre condizioni. Un vero reconciler dovrebbe scaricare di nuovo il pacchetto e ricontrollare l'endpoint live prima dell'attivazione.

### 7. Aggiungi un ledger di ammissione

Un database di ammissione dice che cosa è attivo. Un ledger spiega perché.

Ogni voce dell'esempio contiene una sequenza, l'ora, l'evento, il server, la versione, l'esito, i motivi, le evidenze, l'hash della voce precedente e il proprio hash. Cambiare un esito più vecchio rompe la verifica di quella voce e di ogni collegamento successivo.

È a prova di manomissione nel senso di tamper-evident, non magicamente tamper-proof. Ancora periodicamente le testate del ledger in un dominio di fiducia separato, come metadati di release firmati o uno storage write-once. Limita chi può aggiungere voci. Tieni fuori dalle evidenze token di autorizzazione, credenziali dei pacchetti, argomenti dei tool e dati di endpoint privati.

## Costruiscilo

Il controller eseguibile è in `code/main.py`. Usa solo la libreria standard di Python.

Parti dalla dimostrazione finita:

```bash
cd phases/13-tools-and-protocols/30-mcp-registry-supply-chain-and-drift
python3 code/main.py
npx tsx code/main.ts
```

La dimostrazione esegue cinque operazioni:

1. Ammette `1.0.0` con namespace, provenienza del pacchetto, protocollo, capability e tool coerenti.
2. Ammette `1.1.0` e lo rende attivo.
3. Osserva a runtime un tool delete inatteso.
4. Osserva lo stato del Registry di `1.1.0` diventare `deprecated`.
5. Ripristina il routing sul pin `1.0.0`, ancora ammesso.

Forma attesa:

```json
{
  "admitted": [true, true],
  "driftAllowed": false,
  "rollbackAllowed": true,
  "activeVersion": "1.0.0",
  "ledgerValid": true
}
```

Leggi l'implementazione in quest'ordine:

1. `namespace_for_domain()` e `namespace_matches()` stabiliscono l'autorità esatta sui nomi.
2. `digest()` e `normalized_tools()` producono evidenze deterministiche.
3. `RegistryAdmissionController.admit()` unisce pubblicazione, provenienza, runtime e policy.
4. `check_live()` confronta una nuova osservazione con il pin.
5. `observe_registry_status()` mette in quarantena le versioni il cui stato nel Registry cambia.
6. `rollback()` attiva solo un target già ammesso e idoneo.
7. `AdmissionLedger.verify()` rileva le modifiche alla storia registrata.

## Usalo

Metti il controller tra discovery e routing:

```text
Registry sync -> artifact verifier -> live discovery -> admission controller -> route table
                                               |                 |
                                               v                 v
                                          evidence store    admission ledger
```

Usa identità separate per questi compiti. Un worker di sincronizzazione del Registry ha bisogno dell'accesso in lettura ai metadati. Un verificatore di artefatti ha bisogno dell'accesso al fetch dei pacchetti. Un reconciler delle route ha bisogno del permesso di attivare un pin approvato. Nessuno di loro ha bisogno di tutte le credenziali.

Rendi esplicito lo stato di rollout. «Approved» significa che le evidenze hanno superato la policy. «Active» significa che la route lo seleziona al momento. «Quarantined» significa che non può ricevere nuovo lavoro. «Superseded» significa che è attiva un'altra versione ammessa. Non codificare tutti e quattro i significati in un solo booleano.

Esegui l'ammissione prima di esporre un server in `tools/list`. Altrimenti un client può scoprire un tool nell'intervallo tra la pubblicazione e la valutazione della policy.

## Laboratorio interattivo

Vedrai fallire un confine alla volta.

### Lab A: collisione di namespace

Apri una shell Python dalla directory del codice:

```bash
cd phases/13-tools-and-protocols/30-mcp-registry-supply-chain-and-drift/code
python3 -q
```

Poi esegui:

```python
from main import namespace_matches
namespace_matches("com.example/inventory", "com.example")
namespace_matches("com.exampleevil/inventory", "com.example")
```

Il primo risultato è `True`; il secondo è `False`. Sostituisci in locale il confronto esatto con `startswith` e osserva perché il secondo nome supera il confine. Ripristina il confronto esatto prima di continuare.

### Lab B: drift del descrittore

```python
from main import *
times = iter(f"2026-08-21T12:00:{n:02d}+00:00" for n in range(10))
c = RegistryAdmissionController(clock=lambda: next(times))
meta = {OFFICIAL_META_KEY: {"status": "active"}}
c.admit(sample_record("1.0.0"), meta, "com.example", evidence_for("1.0.0"), sample_live("1.0.0"))
c.check_live("com.example/inventory", "1.0.0", sample_live("1.0.0", True))
```

Ispeziona i motivi e lo stato della route. Il pacchetto e il record del Registry non sono cambiati. È cambiata la superficie dei tool a runtime, quindi il controller ha messo in quarantena e disattivato il pin. Per questo il controllo della supply chain deve continuare dopo l'installazione.

### Lab C: stato e rollback

Ammetti `1.1.0`, marcalo come deprecato e prova entrambi i target di rollback:

```python
c.admit(sample_record("1.1.0"), meta, "com.example", evidence_for("1.1.0"), sample_live("1.1.0"))
c.observe_registry_status("com.example/inventory", "1.1.0", "deprecated")
c.rollback("com.example/inventory", "1.1.0", "unsafe retry")
c.rollback("com.example/inventory", "1.0.0", "restore known release")
c.ledger.verify()
```

Il target in quarantena viene rifiutato. Il pin attivo precedente viene accettato. Il ledger resta valido.

## Laboratorio pratico

Estendi il controller con un gate di approvazione a due persone.

Requisiti:

- Conserva le approvazioni come riferimenti a evidenze firmate, non come nomi modificabili nel pin.
- Richiedi due identità di reviewer diverse per un toolset che contiene un tool con `destructiveHint: true`.
- Rifiuta le identità di reviewer duplicate.
- Conserva nel ledger il tentativo di ammissione originale quando l'approvazione è incompleta.
- Aggiungi test per zero, una, duplicate e due approvazioni distinte.
- Non registrare nei log firme, credenziali o argomenti completi e privati dei tool.

Successo significa che un tool distruttivo non può diventare attivo finché entrambe le identità non hanno approvato i digest esatti di record, pacchetto e toolset.

## Artefatto fornito

Questa lezione include `outputs/skill-mcp-registry-admission.md`. Usalo come runbook riutilizzabile e autonomo quando esamini una nuova versione del Registry o indaghi su un drift. Definisce input, regole di rifiuto, bundle di evidenze, riconciliazione dello stato e prova di rollback, senza dipendere dai nomi delle classi dell'esempio.

## Verificalo

Esegui la dimostrazione e la suite deterministica:

```bash
cd phases/13-tools-and-protocols/30-mcp-registry-supply-chain-and-drift
python3 code/main.py
npx tsx code/main.ts
python3 -m unittest discover -s code/tests -v
```

La verifica deve dimostrare che:

- i confini esatti del namespace rifiutano i prefissi ingannevoli
- solo lo stato del Registry ufficiale con namespace può rendere idonea una versione
- le evidenze di pacchetto e di remoto non verificate o non coerenti vengono rifiutate
- i metadati del publisher non possono impersonare i metadati gestiti dal Registry
- l'ordine dei tool viene normalizzato senza nascondere le modifiche ai descrittori
- le strutture malformate di pacchetti e tool vengono rifiutate in modo sicuro
- `serverInfo` resta diagnostico e non fornisce mai autorità di ammissione
- il drift del descrittore mette in quarantena, disattiva e blocca il rollback verso il pin
- i cambi di stato mettono in quarantena i pin attivi
- il rollback non può scegliere una versione in quarantena o sconosciuta
- la manomissione del ledger viene rilevata

## Modalità di guasto in produzione

| Guasto | Perché succede | Risposta richiesta |
|---|---|---|
| Il nome sembra valido ma il namespace non è mai stato autenticato | La policy si è fidata del testo del record | Rifiuta finché un verificatore di namespace attendibile fornisce il prefisso esatto |
| La stessa coordinata di pacchetto restituisce byte nuovi | Upstream modificabile o distribuzione compromessa | Ferma l'attivazione, conserva entrambi i digest, indaga sul confine del fetch |
| «Latest» cambia senza revisione | La selezione flottante è sfuggita al pin | Risolvi solo versioni e digest esatti già ammessi |
| Compare un nuovo tool dopo l'approvazione | Drift a runtime o un deployment diverso | Metti in quarantena la route e cattura una nuova osservazione del descrittore |
| Una versione deprecata resta attiva | La sincronizzazione dello stato manca o è in ritardo | Riconcilia lo stato a intervalli regolari e prima dell'attivazione |
| Un record eliminato sparisce dalla sync predefinita | Il client ha richiesto solo i record attivi | Usa una riconciliazione incrementale o che tiene conto dei record eliminati e conserva la storia locale |
| Il target del rollback non è mai stato ammesso | Il controllo delle route e lo stato di approvazione sono scollegati | Rifiuta il rollback ed esegui una nuova ammissione per il target |
| Il ledger si verifica in locale dopo che un attaccante ha riscritto tutte le voci | La catena di hash non ha un ancoraggio esterno | Pubblica le testate firmate del ledger in un dominio di fiducia separato |
| Le evidenze contengono bearer token o argomenti dei tool | Il logging ha copiato intere richieste | Oscura i dati al momento della raccolta e conserva solo la prova minima |

## Regola operativa

La pubblicazione risponde a «questa identità può pubblicare questo nome?». L'ammissione risponde a «eseguiremo proprio questo artefatto ed esporremo proprio questo comportamento?». Tieni separate le due decisioni, fissa ogni join e fai in modo che il rollback scelga in base alle evidenze, non alla memoria.

## Letture consigliate

- [Official Registry server.json requirements](https://github.com/modelcontextprotocol/registry/blob/main/docs/reference/server-json/official-registry-requirements.md)
- [Official Registry OpenAPI contract](https://registry.modelcontextprotocol.io/openapi.yaml)
- [MCP 2026-07-28 server discovery](https://modelcontextprotocol.io/specification/2026-07-28/server/discover)
