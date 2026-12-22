# Conformità — SOC 2, HIPAA, GDPR, PCI-DSS, EU AI Act, ISO 42001

> Nel 2026 coprire più framework normativi è il requisito minimo per i contratti enterprise. **EU AI Act**: in vigore dal 1° agosto 2024. La maggior parte dei requisiti per i sistemi ad alto rischio diventa applicabile il 2 agosto 2026. Sanzioni fino a 15M € o al 3% del fatturato annuo globale per gli obblighi dei sistemi ad alto rischio (art. 99(4)); fino a 35M € o al 7% per le pratiche di IA vietate (art. 99(3)). Si applica a livello globale se servi utenti UE. **Colorado AI Act**: in vigore dal 30 giugno 2026 (rinviato da febbraio 2026 dalla SB25B-004) — valutazioni d'impatto per i sistemi ad alto rischio, diritto di ricorrere contro le decisioni dell'IA. La Virginia ha norme simili per credito/lavoro/alloggio/istruzione. **SOC 2 Type II**: requisito B2B de facto per l'IA (Type II, non Type I, per il fintech). **GDPR**: la più alta sanzione documentata specifica per l'IA è di 30.5M € contro Clearview AI (autorità olandese, set. 2024); il Garante italiano ha comminato 15M € a OpenAI a dicembre 2024 (poi annullati in appello a marzo 2026). La redazione (redaction) dei dati personali in tempo reale durante l'inferenza è lo standard difendibile; la pulizia in post-elaborazione non basta. **HIPAA**: vincolo del settore sanitario — non puoi inviare PHI a servizi di IA esterni senza un BAA. **PCI-DSS**: la copertura del livello di interazione con l'IA richiede configurazione + accordi contrattuali, non è automatica. **ISO 42001**: standard emergente di governance dell'IA, requisito di procurement in crescita accanto a ISO 27001. Profilo di riferimento: OpenAI mantiene SOC 2 Type 2, ISO/IEC 27001:2022, ISO/IEC 27701:2019, GDPR/CCPA/HIPAA (BAA)/FERPA, PCI-DSS per i componenti di pagamento di ChatGPT. La mappatura tra framework riduce la fatica da audit: i controlli di accesso si mappano su ISO 27001 A.5.15-5.18, GDPR art. 32, HIPAA §164.312(a).

**Type:** Learn
**Languages:** (Python, TypeScript optional: compliance is policy + process, not code)
**Prerequisites:** Phase 17 · 25 (Security), Phase 17 · 13 (Observability)
**Time:** ~60 minutes

## Obiettivi di apprendimento

- Elencare i sette framework del 2026 rilevanti per i prodotti LLM e abbinare ciascuno a un segmento di clientela.
- Citare la tempistica di applicazione dell'EU AI Act (in vigore da agosto 2024; applicazione per l'alto rischio da agosto 2026) e il doppio massimale delle sanzioni (15M € / 3% per gli obblighi ad alto rischio, 35M € / 7% per le pratiche vietate).
- Spiegare perché la pulizia dei dati personali in post-elaborazione non basta per il GDPR e indicare la redazione in tempo reale a livello di inferenza come standard difendibile.
- Descrivere la mappatura dei controlli tra framework (per esempio, il controllo degli accessi si mappa su ISO 27001 A.5.15-5.18 + GDPR art. 32 + HIPAA §164.312(a)).

## Il problema

L'ufficio acquisti di un cliente enterprise chiede SOC 2 Type II, GDPR, HIPAA BAA, ISO 27001 e una "dichiarazione di conformità all'EU AI Act". Il tuo team ha SOC 2 Type I. Sei a sei mesi dal Type II e non hai ancora iniziato i registri dell'articolo 30 del GDPR.

Coprire più framework non è un problema degli LLM: è un problema del SaaS enterprise, con sovrapposizioni specifiche per gli LLM. Nel 2026 i team di procurement vogliono una matrice con una riga per framework e una colonna per controllo, non un PDF.

## Il concetto

### I sette framework

| Framework | Ambito | Requisito specifico per gli LLM |
|-----------|-------|--------------------------|
| SOC 2 Type II | Base per il SaaS B2B | Controlli di processo verificati su 6-12 mesi |
| HIPAA | Sanità USA | BAA obbligatorio; i PHI non possono uscire dall'infrastruttura senza un accordo firmato |
| GDPR | Utenti UE | Redazione dei dati personali in tempo reale; diritti degli interessati; registri dell'articolo 30 |
| PCI-DSS | Dati di pagamento | Configurazione + contratti per l'IA che tocca i pagamenti |
| EU AI Act | Servire utenti UE | Classificazione per livello di rischio; sistemi ad alto rischio: valutazione di conformità, documentazione, logging |
| Colorado AI Act | Servire residenti del Colorado | Valutazioni d'impatto; diritto di ricorso |
| ISO 42001 | Governance dell'IA | Emergente; si abbina a ISO 27001 |

### Tempistica dell'EU AI Act

- 1° agosto 2024: entrata in vigore.
- 2 febbraio 2025: applicazione delle pratiche di IA vietate.
- 2 agosto 2026: applicazione per i sistemi ad alto rischio (valutazione di conformità, documentazione, logging).
- Agosto 2027: sistemi ad alto rischio nei prodotti soggetti a normativa armonizzata.

Livelli di rischio: Inaccettabile (vietato), Alto rischio (conformità + logging), Rischio limitato (trasparenza), Rischio minimo (nessun vincolo). La maggior parte del SaaS B2B con LLM è a rischio limitato; l'alto rischio scatta per lavoro, credito, istruzione, forze dell'ordine, migrazione, servizi essenziali.

Sanzioni (articolo 99): fino a 15M € o al 3% del fatturato annuo globale per le violazioni degli obblighi dei sistemi ad alto rischio (art. 99(4)); fino a 35M € o al 7% per le pratiche di IA vietate (art. 99(3)); si applica il valore più alto.

### GDPR — la redazione in tempo reale è lo standard

La pulizia in post-elaborazione (oscurare i dati personali dopo che l'LLM li ha visti) non è una posizione difendibile: il modello ha già visto i dati. La redazione in tempo reale a livello di inferenza è lo standard del 2026:

- Riconoscimento delle entità prima della chiamata all'LLM.
- Tokenizzazione coerente (approccio Mesh) che preserva la semantica.
- Conserva solo i prompt redatti + i dati grezzi con consenso opt-in.

Applicazione recente: i 30.5M € contro Clearview AI (autorità olandese, set. 2024) sono la più alta sanzione GDPR specifica per l'IA documentata finora; i 15M € contro OpenAI (Garante italiano, dic. 2024) sono la più alta sanzione specifica per un LLM, anche se è stata annullata in appello a marzo 2026 e la sentenza resta sotto ulteriore esame. Le difese basate sulla post-elaborazione sono fallite in sede di audit.

### HIPAA — il BAA non è opzionale

Non puoi inviare PHI a servizi di IA esterni senza un Business Associate Agreement firmato. Tutte e tre le piattaforme LLM degli hyperscaler (Bedrock, Azure OpenAI, Vertex) offrono BAA. L'API diretta di OpenAI offre il BAA. L'API diretta di Anthropic offre il BAA. Verifica prima di inviare PHI.

### SOC 2 Type II

Type I: controlli progettati e documentati.
Type II: controlli che funzionano in modo efficace per 6-12 mesi.

Nel 2026 il procurement B2B richiede di default il Type II. Il Type I è un punto di partenza; il Type II è il cancello.

Fattori comuni dell'audit: log degli accessi (chi ha visto cosa), gestione delle modifiche (come è stato rilasciato), valutazioni del rischio (trimestrali), risposta agli incidenti (è stata testata?). Il log di audit della Phase 17 · 25 è direttamente riutilizzabile.

### Mappatura tra framework

Una sola policy di controllo degli accessi soddisfa più controlli di diversi framework:

| Controllo | Framework |
|---------|-----------|
| Logging degli accessi | ISO 27001 A.5.15-5.18, GDPR art. 32, HIPAA §164.312(a) |
| Gestione delle modifiche | ISO 27001 A.8.32, PCI DSS Req. 6, ambito di notifica delle violazioni HIPAA |
| Cifratura in transito | ISO 27001 A.8.24, GDPR art. 32, HIPAA §164.312(e) |
| Gestione dei segreti | ISO 27001 A.8.19, PCI DSS Req. 8, SOC 2 CC6.1 |

Gli strumenti di compliance (Drata, Vanta, Secureframe) automatizzano questa mappatura. Su larga scala vale il costo.

### ISO 42001 — emergente

Pubblicato a fine 2023. Requisito di procurement in crescita accanto a ISO 27001. Framework per la governance dell'IA che comprende gestione del rischio, qualità dei dati, trasparenza e supervisione umana.

### Il profilo di riferimento di OpenAI

OpenAI mantiene SOC 2 Type 2, ISO/IEC 27001:2022, ISO/IEC 27701:2019, GDPR/CCPA/HIPAA (BAA)/FERPA, PCI-DSS per i componenti di pagamento di ChatGPT. Più o meno è il requisito minimo enterprise del 2026.

### Numeri da ricordare

- Sanzioni EU AI Act: fino a 15M € / 3% (obblighi ad alto rischio, art. 99(4)); fino a 35M € / 7% (pratiche vietate, art. 99(3)).
- Applicazione dell'alto rischio nell'EU AI Act: 2 agosto 2026.
- Più alta sanzione GDPR documentata specifica per l'IA: 30.5M €, Clearview AI (autorità olandese, set. 2024).
- Più alta sanzione GDPR specifica per un LLM: 15M €, OpenAI (Garante italiano, dic. 2024; annullata in appello a marzo 2026).
- Finestra del SOC 2 Type II: 6-12 mesi di controlli in funzione.
- Data di entrata in vigore del Colorado AI Act: 30 giugno 2026 (rinviata da febbraio 2026 dalla SB25B-004).

```figure
i4-control-matrix
```

## Usalo

`code/main.py` è un foglio di mappatura della conformità in Python: dato un controllo, elenca i framework che soddisfa.

## Mettilo in produzione

Questa lezione produce `outputs/skill-compliance-matrix.md`. Dati il segmento di clientela e la geografia, specifica i framework e i controlli richiesti.

## Esercizi

1. Il tuo primo cliente enterprise richiede SOC 2 Type II, HIPAA BAA e una dichiarazione EU AI Act. Qual è la postura di conformità minima praticabile per vincere l'accordo?
2. Classifica tre prodotti LLM ipotetici nei livelli di rischio dell'EU AI Act. Cosa cambia con l'alto rischio?
3. Hai inviato per errore PHI a un provider senza BAA. Ripercorri la risposta all'incidente.
4. Discuti se ISO 42001 sia "necessario nel 2026" per un vendor di IA del mid-market.
5. Mappa i campi del tuo log di audit LLM (Phase 17 · 25) su almeno tre controlli di framework.

## Termini chiave

| Termine | Cosa si dice | Cosa significa davvero |
|------|----------------|------------------------|
| SOC 2 Type II | "Controlli verificati" | Controlli in funzione per 6-12 mesi, attestati in modo indipendente |
| HIPAA BAA | "Contratto sanitario" | Business Associate Agreement; richiesto per i PHI |
| GDPR | "Privacy UE" | La redazione dei dati personali in tempo reale è lo standard difendibile del 2026 |
| EU AI Act | "Regole UE sull'IA" | Applicazione dell'alto rischio da agosto 2026; 15M € / 3% (obblighi ad alto rischio) — 35M € / 7% (pratiche vietate) |
| Colorado AI Act | "Legge statale USA sull'IA" | In vigore dal 30 giugno 2026 (rinviata dalla SB25B-004); valutazioni d'impatto |
| ISO 42001 | "Governance dell'IA" | Framework emergente per rischio e trasparenza dell'IA |
| ISO 27001 | "ISMS per la sicurezza" | Base del sistema di gestione della sicurezza delle informazioni |
| Valutazione di conformità | "Pacchetto documentale EU AI" | Requisito per l'alto rischio: documentazione, test, logging |
| Mappatura tra framework | "Un controllo, molti framework" | Una sola policy soddisfa i controlli di più framework |

## Letture consigliate

- [OpenAI Security and Privacy](https://openai.com/security-and-privacy/) — profilo di conformità di riferimento.
- [GuardionAI — LLM Compliance 2026: ISO 42001, EU AI Act, SOC 2, GDPR](https://guardion.ai/blog/llm-compliance-guide-iso-42001-eu-ai-act-soc2-gdpr-2026)
- [Dsalta — SOC 2 Type 2 Audit Guide 2026: 10 AI Controls](https://www.dsalta.com/resources/ai-compliance/soc-2-type-2-audit-guide-2026-10-ai-powered-controls-every-saas-team-needs)
- [EU AI Act official text](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) — fonte primaria.
- [Colorado AI Act](https://leg.colorado.gov/bills/sb24-205) — fonte primaria.
- [ISO/IEC 42001:2023](https://www.iso.org/standard/81230.html) — standard per i sistemi di gestione dell'IA.
