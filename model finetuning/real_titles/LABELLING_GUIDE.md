# Labelling guide: is this headline about a protest action?

You get Italian news headlines (and the outlet name). For each one, output **1** or **0**.
Judge from the headline alone. Do not guess what the article might say. Do not use keyword rules:
the same word can be a 1 or a 0 depending on what the headline reports.

## The one question

> Does the headline report, announce, call for, or follow up on **a specific collective protest action**?

**Collective protest action** means people acting together in public to make a political, social or labour claim:
march (corteo), demonstration (manifestazione), strike (sciopero), sit-in, presidio (picket / rally),
occupation of a school, university or building by students, workers or movements, blockade, flash mob,
banner or stunt by an activist group, human chain, torchlight procession or vigil held as protest,
protest rally, boycott day, hunger strike as protest, "mobilitazione" with a date or an action.

**Follow-ups count**: police charges, clashes, arrests, injuries, trials, acquittals, fines and evictions that
arise from a protest, a strike, an occupation or an activist action are 1. So are postponed, cancelled or
revoked strikes and demonstrations. Protests abroad count the same as protests in Italy.

## Decide in this order

1. Is there a **group** doing, planning or having done something **in public** (or a court / police
   follow-up of such an action)? If no: **0**.
2. Is the action a **protest action** from the list above, and not just talk? If it is only words
   (statement, complaint, appeal, press conference, petition, open letter, letter to the minister,
   "chiede", "denuncia", "critica", "attacca", "pronti a scendere in piazza"): **0**.
3. Is the headline **about that action** (reports it, announces it with a date or place, or follows it up)?
   If the headline only names a cause (war, climate, contracts, housing) with no action: **0**.
4. Otherwise: **1**.

If you are still unsure because the headline is vague: choose **1** only when a protest action is clearly
implied by the words ("in piazza", "in corteo", "sciopero", "presidio", "occupato", "blocco"). If not clearly
implied: **0**.

## Things that are 1

| Type | Headline | Why |
|---|---|---|
| Strike, announced or done | "Call center in sciopero, domani sit-in a Cagliari" | strike and sit-in |
| Strike calendar | "Scioperi, il calendario di novembre: il 13 agitazioni a Milano e Venezia, il 20 mobilitazione nazionale" | dated strikes |
| Dated call, even all caps or terse | "27 OTTOBRE – SCIOPERO DEI LAVORATORI GSA" | dated strike call |
| Dated call, slogan style | "Il 14 novembre l'antifascismo di Parma mostri il meglio di sè" | dated call to the piazza |
| Dated call | "3 Ottobre 2026 MARCIA S.AMBROGIO-AVIGLIANA" | dated march |
| Strike + rally | "CRM/BPO, SCIOPERO NAZIONALE E PRESIDIO A MATERA" | strike and presidio |
| March with numbers | "100 mila in piazza solo a Torino" | people in the piazza |
| March with numbers | "TRE ANNI DALL'INIZIO DEL GENOCIDIO, 10.000 IN PIAZZA A MILANO!" | demonstration |
| Workers in the street | "Fonderie Pisano, gli operai in corteo a Roma: attesa per il tavolo al Ministero" | corteo |
| Group protest | "Protesta dei tassisti a Milano, sfilata di auto fino alla prefettura" | protest procession |
| Group protest | "Palermo, agricoltori in piazza donano frutta e verdura: «Ignorati dalla politica»" | farmers in piazza |
| Union mobilisation with action | "Medici e infermieri contro il Governo: «Tutti in piazza il 5 dicembre»" | dated call to the piazza |
| Union mobilisation | "«Governo affama-pensionati», Spi nelle piazze di 15 città della Capitanata" | piazza protests |
| National mobilisation, even as a note | "Corridoio Tirrenico: il Comune di Castiglione della Pescaia partecipa domani 13 novembre alla mobilitazione nazionale di Roma" | joins a demonstration |
| Mobilisation against a cost | "Isole minori, mobilitazione contro il caro traghetti: «Il costo dei collegamenti non sia un ostacolo alla vita quotidiana»" | mobilitazione as action |
| Calls for piazze | "10, 100, 1000 Piazze per la pace" | demonstrations |
| Occupation by students / movements | "Tentata l'occupazione del liceo classico Dante Alighieri" | school occupation |
| Occupation by a movement | "Roma, il Social Forum dell'Abitare occupa simbolicamente l'hotel Thompson nell'ex sede del Pci" | symbolic occupation |
| Occupation by activists | "Antagonisti a Botteghe Oscure: occupato il palazzo degli Angelucci" | occupation |
| Student protest | "Pisa: Rivendicazioni della Sapienza Occupata. «Noi la guerra non la paghiamo»" | occupied university |
| Student protest | "Edificio 12 in fermento. Lotte all'Università di Palermo" | student struggles |
| Activist stunt | "Bollette: Greenpeace srotola striscione anti-gas sul Gazometro di Roma" | banner action |
| Activist stunt | "«Questo caldo è una scelta politica»: il messaggio proiettato da Extinction Rebellion sulla Mole Antonelliana" | action by a movement |
| Human chain / parade | "13 Giugno 2020 – Catena umana lungo le Zattere: «Venezia fu-turistica»!" | human chain |
| Protest parade | "Climate Pride, sabato street parade a Roma" | protest parade |
| Boycott day | "Il 6 novembre si boicotta Conad: aggiornamenti dagli Orti Urbani e Bosco Ospizio" | boycott action |
| Clashes at a march | "Barcellona, tensione al corteo dello sciopero: scontri e arresti" | clashes at a march |
| Protest abroad | "In Bangladesh proteste contro lo sfruttamento dell'industria della moda. La petizione di «Abiti Puliti»" | protests |
| Protest abroad | "Spagna, Unai Sordo: «Casa, lavoro e diritti. Le ragioni di uno sciopero»" | strike |
| Protest abroad | "SPAGNA:HUELGA GENERAL 11N@0" | general strike |
| Strike won | "UNA BELLA VITTORIA CON SCIOPERO ALLA MIGROS DI VERONA !" | strike |
| Strike | "LE COOPERATIVE SOCIALI VANNO IN SCIOPERO" | strike |
| Arrests after clashes | "Askatasuna, tutte le carte sui due attivisti calabresi arrestati dopo gli scontri a Torino" | arrests after clashes |
| Measures against activists | "Torino: misure cautelari contro gli attivisti di Askatasuna" | follow-up of protest actions |
| Court, protest-related | "Manifestarono contro la tendopoli a Lampedusa: assolti «perché non è reato» vicesindaco, ex sindaco e attivista" | trial for a demonstration |
| Court, prison revolt | "Rivolta alla Dozza a inizio Covid, detenuti rischiano fino a cinque anni" | trial for a collective revolt |
| Fine after an activist action | "Ultima Generazione, la bravata agli Uffizi costa cara, stangata da 140mila euro" | follow-up of an action |
| Fines for demonstrating | "Dal 24 febbraio 30 sanzioni amministrative per cortei e manifestazioni solo a Torino. Nasce la cassa di Resistenza Legale" | fines for marches |
| Trial of protesters | "APPELLO PROCESSO SOVRANO: COME CRIMINALIZZARE IL CONFLITTO SOCIALE. RICHIESTE LE CONDANNE" | trial of protesters |
| Something found before a march | "Botti illegali in salotto e cantina prima del corteo: maxi sequestro a Torino" | arises from a corteo |
| Eviction of an occupied place | "NAPOLI: OTTENUTI 10 GIORNI DI RINVIO ALLO SGOMBERO DI PALAZZO MIRAGLIA" | occupied building, movement |
| Review of a protest day | "Torino. Un primo Maggio tra luci e tante ombre" | May Day march |
| Event in the piazza, implied | "A Napoli, contro la disumanizzazione e la cultura della morte" | demonstration implied |
| Resume the fight | "Riprendere la mobilitazione al carcere di Melfi" | call to mobilise |

## Things that are 0

| Type | Headline | Why |
|---|---|---|
| Complaint / statement | "Caro traghetti, i sindaci contestano i rincari del 18%: la Regione esclude aumenti sulle proprie corse" | officials talking, no action (compare with the island mobilisation above, which is 1) |
| "Rivolta" as a figure of speech | "Tribunale di Bassano, rivolta degli avvocati: «La politica pensa agli accordi...»" | complaint, no action |
| Residents complaining | "Funerale-show, la rivolta di via Maqueda: «Siamo stanchi di essere lasciati soli»" | complaint |
| Residents complaining | "«Installiamo triangoli di ferro anti-sbandati sulle panchine. Siamo prigionieri in casa», il grido dei residenti di piazzetta Costantini" | complaint |
| Families complaining | "San Benedetto, tagli alle ore di assistenza per i figli disabili: la denuncia delle famiglie" | denunciation, no action |
| Union / party statement | "UIL BASILICATA: «EMERGENZA SFRATTI, LA CASA È UN DIRITTO DA TUTELARE»" | statement |
| Union statement | "Allarmi bomba, la Uil: «I presidi e il personale non devono essere lasciati soli...»" | statement ("presidi" = headteachers) |
| Union statement | "Questura, ufficio immigrazione in garage? Affondo del Siulp a Crotone" | statement |
| Party statement | "PCI Veneto: familiari e Pilat per abolire le rette RSA" | political position |
| Party statement | "Strisce blu a Mondello e Sferracavallo, Forza Italia chiede nuove agevolazioni" | request |
| Local politicians ask | "Milis, Paulilatino e Bauladu chiedono alla Provincia di intervenire sulla strada 17" | request |
| Doctors' opinion | "CPR a Castel Volturno, medici e mediche della Campania contro Piantedosi" | criticism |
| Press conference | "Resistenza legale contro le sanzioni amministrative e la repressione del dissenso – Conferenza Stampa" | press conference |
| Appeal / petition | "pc 10 novembre - NO alla pena di morte per i prigionieri politici indiani - appello internazionale" | appeal |
| Open letter | "Elly Schlein, chiedi la libertà dei testimoni dell'orrore a Kiev!" | appeal |
| Presidio = a service | "Edicole, l'Odg Molise sostiene il contributo regionale: «Presidio essenziale per il diritto all'informazione»" | "presidio" = local service |
| Presidi = headteachers | "Allarme bomba, molti presidi non hanno abboccato: «Mail comica, studenti nelle aule»" | headteachers |
| Presidi = headteachers | "Caos e reazioni in ordine sparso: «Noi presidi senza indicazioni»" | headteachers |
| Bomb hoaxes | "Allarmi bomba in una ventina di scuole del Friuli-Venezia Giulia: Roberti chiede una risposta ferma" | not a protest |
| Politics, meeting | "Allarmi bomba nelle scuole, giovedì le opposizioni a palazzo Chigi" | political meeting |
| Political quarrel | "Scontro aperto sul manuale di storia: Valditara ne chiede il ritiro, Laterza fa muro" | quarrel, no action |
| Politics | "Attacco alle scuole: Piantedosi assente, ingiustificato" | opinion |
| Diplomatic protest | "USA: sanzioni a due aziende cinesi per legami con Cuba, Pechino protesta" | a government's protest note |
| War / foreign news | "RUSSIA: droni colpiscono porto petrolifero di Ust-Luga sul Baltico" | war |
| Crime | "Bomba artigianale contro il portone di casa: notte di paura per un pensionato di 67 anni" | crime |
| Crime / police | "Nuovo sgombero dei magazzini in Porto vecchio: identificate 47 persone" | police operation, no protest stated |
| Squatting as crime | "Occupano abusivamente l'ex patronato, quattro denunciati" | illegal squatting reported as crime, not a claim |
| Charity event | "Solidarietà, in 400 contro la violenza sulle donne: La Sgambatella fa il record di partecipanti" | charity walk |
| Health day | "Lamezia, il 19 novembre giornata dedicata allo screening ginecologico gratuito" | health event |
| Society news | "Unicam e Cus fanno squadra contro la sedentarietà: una palestra allestita dagli studenti" | "contro" is not a protest |
| Mayor / assessor | "Cartelli stradali abbattuti a raffica a Grugliasco, lo sfogo dell'assessore" | one person venting |
| Prosecutors | "Inchiesta sisma, Acquaroli per oltre due ore davanti ai pm" | investigation |
| Court, not protest | "Continua l'accanimento nei confronti di Sara: da venerdì sera ai domiciliari" | personal case |
| Foreign repression, no action | "A Taiwan continua la dura repressione dei comunisti e delle forze favorevoli alla riunificazione" | no action |
| Abstract | "Noi in trincea contro le tre mafie di Milano. Un mostro a più teste che fa impresa" | metaphor |
| "Occupazione" = jobs | "Occupazione, a ottobre +12.000 posti: cala la disoccupazione" | employment |
| Strike words, no action yet | "Ex Ilva, i sindacati: «Pronti a tutto»" | statement |
| Sports march | "Camminata di 10 km per la Giornata dello sport" | not a protest |

## Rules for the tricky cases

- **"stato di agitazione"**: 1 only if the headline names an action (strike, presidio, assembly in the
  piazza). A bare "proclamato lo stato di agitazione" or "i sindacati in stato di agitazione" is 0.
- **"pronti a scendere in piazza", "minaccia lo sciopero", "valuta la mobilitazione"**: 0, still only words. 
  A dated announcement ("sciopero il 20 novembre", "tutti in piazza il 5 dicembre") is 1.
- **"presidio"**: protest picket = 1. Hospital post, police post, "presidio sanitario", "presidio di legalità"
  as a service, "presidi" meaning headteachers = 0.
- **"occupazione / occupato"**: occupation of a school, university, building or factory by students, workers or
  a movement = 1. Employment = 0. Illegal squatting reported only as a crime = 0.
- **"protesta" / "proteste"**: a group or crowd protesting (even without details) = 1. One person, one official,
  a government or a company "protests" or "protesta" in words = 0.
- **"rivolta", "scontro", "polemica", "tensione"**: 1 only for physical street events (revolt in a prison, clashes
  at a march). Political quarrels and verbal clashes = 0.
- **"mobilitazione"**: 1 when it describes an event or action (a demonstration, a call with a date, a
  national day, "scende in piazza"). 0 when it is a vague "mobilitazione generale" of institutions,
  charity, volunteering or an appeal.
- **Courts, fines, arrests**: 1 when they arise from a protest, a strike, an occupation or an activist
  action (clashes, blockade, banner, march). 0 when the case is ordinary crime with no protest in it.
- **Commemorations, processions, festivals, vigils for the dead with no claim**: 0. A torchlight procession
  or vigil held as a protest ("fiaccolata contro", "veglia per chiedere giustizia") = 1.
- **Charity**: walks, runs, food drives, solidarity concerts: 0 even if the headline says "marcia" or "mobilitazione".
- **Sports and culture**: derby, fans' march before a match, concerts, exhibitions: 0. Ultras clashing with
  police on the street are crime/sports news: 0 unless the headline says they protested.
- **Strikes in the news calendar** (transport, schools, health, "Scioperi della settimana"): 1.
- **Foreign headlines in English, Spanish, French**: apply the same rules.
- **Aggregators / party sites** (Il Manifesto, Contropiano, Pc, Osservatorio Repressione, Infoaut, Cub):
  same rules. Terse all-capital headlines with a date or an action are often 1.
- **Obituary, horoscope, advert, TV, weather, politics, economics, crime, accidents, war, health**: 0.

## Checklist before answering each headline

1. Is a group acting in public, or a follow-up of such an action (court, fine, arrest, eviction)? 
2. Is the action a strike, march, rally, presidio, occupation, blockade, banner stunt, boycott, vigil as protest?
3. Is the headline about that action, not just the cause or a statement?
4. If vague: is the action clearly implied? If not, 0.

## Output

Write a TSV with header `id<TAB>label`, one row per input line, using the **id from the first column** of the
input, not the row number. Labels are only `0` or `1`. Check that the number of rows equals the number of
input lines and that no id is missing or duplicated.
