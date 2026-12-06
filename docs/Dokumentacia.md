# Bridging the Gap in Text-Based Emotion Detection

Projekt z predmetu [Spracovanie prirodzeného jazyka](https://peter.bednar.website.tuke.sk/nlp/index.html) na TUKE. Tímový projekt má dve etapy: v prvej sme navrhli riešenie a implementovali baseline, v druhej sme baseline rozšírili vlastnými experimentmi a vyhodnotili ich.

Git repozitár: https://github.com/Sputaiok1925/emotion-detection-semeval11

Použitie LLM a AI agentov je zdokumentované v samostatnej prílohe: [Príloha A – Použitie LLM a AI agentov](Priloha_A_LLM.md).

## Obsah

1. [Prehľad projektu](#1-prehľad-projektu)
2. [Dáta](#2-dáta)
3. [Existujúce metódy](#3-existujúce-metódy)
4. [Baseline riešenie](#4-baseline-riešenie)
5. [Metodika vyhodnotenia](#5-metodika-vyhodnotenia)
6. [Rozšírenie datasetu](#6-rozšírenie-datasetu)
7. [Fine-tuning BERT](#7-fine-tuning-bert)
8. [Experimenty s RoBERTa](#8-experimenty-s-roberta)
9. [Výsledky experimentov](#9-výsledky-experimentov)
10. [Aplikácia](#10-aplikácia)
11. [Reprodukovateľnosť](#11-reprodukovateľnosť)
12. [Diskusia a obmedzenia](#12-diskusia-a-obmedzenia)
13. [Záver](#13-záver)
14. [Príspevky členov tímu](#14-príspevky-členov-tímu)
15. [Použitie LLM a AI agentov](#15-použitie-llm-a-ai-agentov)
16. [Zdroje](#16-zdroje)

---

## 1. Prehľad projektu

**Formulácia problému.** Rozpoznávanie emócií v texte je náročné, pretože rovnaké slová môžu v rôznom kontexte vyjadrovať rôzne emócie a jeden text často obsahuje viac emócií naraz. Jednoduché prístupy (slovníky, bag-of-words) kontext zachytávajú slabo, kým hlboké modely vyžadujú výrazne viac výpočtových zdrojov.

**Motivácia.** Text je jednou z najčastejších foriem komunikácie. Bez emotikonov a iných explicitných signálov je však ťažké určiť, akú emóciu autor vyjadruje. Chceli sme preskúmať NLP metódy na detekciu emócií, nájsť rozumný kompromis medzi kvalitou klasifikácie, zložitosťou modelu a výpočtovou náročnosťou a získať praktickú skúsenosť s návrhom a vyhodnotením NLP systému.

**Úloha.** Riešime úlohu **SemEval-2025 Task 11, Track A – multi-label emotion detection** pre angličtinu [18]. Pre každý text sa nezávisle rozhoduje o prítomnosti piatich emócií: *anger, fear, joy, sadness, surprise*. Text môže mať žiadnu, jednu alebo viac emócií.

**Ciele projektu.**

1. *1. etapa:* implementovať baseline – predtrénovaný BERT so zmrazeným enkóderom a samostatnými logistickými regresiami.
2. *2. etapa:* porovnať baseline s modelmi, ktoré sa na úlohu doučujú (fine-tuning):
   - BERT s 0, 4 a 12 odmrazenými vrstvami,
   - RoBERTa – predtrénovaný model doučený na GoEmotions (bez ďalšieho tréningu) a vlastný fine-tuning `roberta-base`,
3. overiť, či pomôže rozšírenie trénovacích dát o strojovo preložené nemecké a španielske príklady,
4. všetky modely vyhodnotiť jednotnou metodikou na rovnakom anglickom teste a sprístupniť ich v aplikácii Streamlit.

## 2. Dáta

### 2.1 Zdroj

Používame dataset **BRIGHTER** [19] (Hugging Face: `brighter-dataset/BRIGHTER-emotion-categories`), konkrétne anglickú časť (`eng`), ktorá je dátovým základom SemEval-2025 Task 11 [18]. BRIGHTER je mnohojazyčný ručne anotovaný dataset pre 28 jazykov z rôznych domén. Celý dataset používa šesť emócií (vrátane *disgust*), **anglická časť pre Track A však obsahuje len päť emócií** (anger, fear, joy, sadness, surprise), preto rozpoznávame päť emócií. Každý riadok obsahuje `id`, `text` a päť binárnych stĺpcov.

### 2.2 Čistenie dát

Skript `daniil_part/src/data_preparation.py`:

- odstráni duplicitné texty v rámci každej časti (ponechá prvý výskyt),
- odstráni z train texty, ktoré sa presne zhodujú s textom v dev alebo test (ochrana proti úniku dát),
- overí, že po čistení medzi časťami nie je žiadny spoločný text,
- uloží štatistiky do `daniil_part/reports/`.

Pri načítaní boli dev aj test zdvojené (každý príklad dvakrát), preto je počet odstránených duplicít v týchto častiach vysoký.

| Časť | Pred čistením | Odstránené duplicity | Odstránené prieniky s dev/test | Po čistení |
|---|---:|---:|---:|---:|
| train | 2 764 | 6 | 3 | **2 755** |
| dev | 230 | 115 | 0 | **115** |
| test | 5 528 | 2 766 | 0 | **2 762** |

Oficiálne rozdelenie train/dev/test teda zostalo zachované, ale **veľkosti častí sa čistením zmenili**. Naše výsledky preto nie sú priamo porovnateľné s oficiálnym leaderboardom.

### 2.3 Štatistika vyčistených dát

| Časť | Texty | Bez emócie | Viac emócií | Slov (priemer / medián / max) |
|---|---:|---:|---:|---|
| train | 2 755 | 236 (8,6 %) | 1 384 (50,2 %) | 15,5 / 13 / 89 |
| dev | 115 | 13 (11,3 %) | 56 (48,7 %) | 15,0 / 12 / 54 |
| test | 2 762 | 292 (10,6 %) | 1 381 (50,0 %) | 15,8 / 13 / 87 |

Podiel textov s danou emóciou:

| Emócia | train | dev | test |
|---|---:|---:|---:|
| anger | 331 (12,0 %) | 16 (13,9 %) | 322 (11,7 %) |
| fear | 1 606 (58,3 %) | 62 (53,9 %) | 1 541 (55,8 %) |
| joy | 674 (24,5 %) | 31 (27,0 %) | 670 (24,3 %) |
| sadness | 874 (31,7 %) | 34 (29,6 %) | 881 (31,9 %) |
| surprise | 836 (30,3 %) | 31 (27,0 %) | 798 (28,9 %) |

Triedy sú výrazne nevyvážené: *fear* je v polovici textov, *anger* len v ~12 %. Dev obsahuje iba 115 textov (anger len 16-krát), čo ovplyvňuje spoľahlivosť výberu hyperparametrov a prahov (pozri kapitolu 12).

## 3. Existujúce metódy

Detekcia emócií v texte sa skúma už dlho a prístupy k nej sa vyvíjali podobne ako celé NLP – od ručne zostavených slovníkov cez klasické strojové učenie až po veľké predtrénované modely. Nižšie stručne opisujeme hlavné skupiny metód a to, čo z nich vyplýva pre náš projekt.

### Slovníkové metódy

Najjednoduchšia myšlienka je mať slovník, ktorý ku každému slovu priraďuje emócie, a text ohodnotiť podľa toho, aké slová obsahuje. Takto fungujú napríklad NRC Emotion Lexicon, ktorý Mohammad a Turney zostavili pomocou crowdsourcingu [6], alebo WordNet-Affect. Výhodou je, že netreba nič trénovať a výpočet je okamžitý. Slabinou je kontext: veta *„I'm not afraid at all“* obsahuje slovo spojené so strachom, hoci strach nevyjadruje. Prehľadová štúdia Kusala a kol. [7] preto uvádza, že slovníkové metódy majú problém s negáciou, iróniou a neformálnym jazykom, ktorý je v dátach zo sociálnych sietí bežný.

### Klasické strojové učenie

Ďalším krokom je nechať model, aby sa súvislosti medzi slovami a emóciami naučil z anotovaných dát. Text sa prevedie na vektor (bag-of-words alebo TF-IDF) a nad ním sa trénuje napríklad logistická regresia alebo SVM. Raschka [9] takúto kombináciu odporúča ako prvý, praktický baseline pre klasifikáciu textu – je rýchla, jednoduchá a často prekvapivo dobrá. Poradie slov a ich význam v kontexte však takáto reprezentácia nezachytí. Ako veľký je to rozdiel, ilustruje štúdia na datasete GoEmotions [10]: TF-IDF so SVM tam dosiahol presnosť 72,1 %, kým doučený BERT 85,2 %. Ide o výsledok jedného experimentu, no smer rozdielu je typický.

### Neurónové siete (CNN, RNN)

Neurónové siete pracujú s hustými vektormi slov a samy sa učia, ktoré vzory v texte sú dôležité. Kim [11] ukázal, že aj pomerne jednoduchá konvolučná sieť dosiahla v roku 2014 najlepšie výsledky na štyroch zo siedmich úloh klasifikácie viet. Rekurentné siete, najmä LSTM [13], zase čítajú text slovo po slove a dokážu si pamätať, čo bolo predtým. Raschka [9] na sentimentovom datasete IMDb uvádza približne 90 % pre CNN a 86 % pre LSTM – ide síce o sentiment, nie o emócie, ale dobre to ukazuje, kam sa tieto modely posunuli oproti bag-of-words.

### Transformery

Zásadnou zmenou bola architektúra Transformer [3], ktorá namiesto postupného čítania sleduje vzťahy medzi všetkými slovami naraz pomocou mechanizmu attention. Na nej stavia BERT [12]: model sa najprv predtrénuje na obrovskom množstve textu a potom sa dá prispôsobiť konkrétnej úlohe. RoBERTa [4] neskôr ukázala, že pri rovnakej architektúre veľa závisí aj od toho, ako sa model predtrénuje – na koľkých dátach, ako dlho a s akými nastaveniami.

Predtrénovaný model sa dá pre našu úlohu použiť viacerými spôsobmi, ktoré sa líšia tým, koľko sa toho trénuje:

- **Zmrazený BERT a samostatný klasifikátor.** BERT tu slúži len ako „prekladač“ textu na vektor – buď sa vezme vektor špeciálneho tokenu `[CLS]`, alebo priemer vektorov všetkých tokenov – a nad týmito vektormi sa trénuje napríklad logistická regresia [8, 16]. Vektory stačí vypočítať raz, takže tréning je rýchly a nenáročný. Galal a kol. [16] ukázali, že na niektorých úlohách je takýto prístup konkurencieschopný s plným doučením. Model sa však nemôže prispôsobiť emóciám – vidí ich len cez to, čo sa BERT naučil pri predtrénovaní. Práve tento prístup sme zvolili ako baseline.
- **Doučenie (fine-tuning).** Nad BERT sa pridá klasifikačná vrstva a trénuje sa spolu s ním, takže sa reprezentácie prispôsobia úlohe [12]. Výsledky bývajú lepšie (pozri spomínaných 85,2 % v [10]), za cenu výrazne vyšších nárokov na výpočet a pamäť [8].
- **Adaptéry a LoRA.** Kompromis medzi oboma možnosťami: pôvodné váhy zostanú zmrazené a trénuje sa len malé množstvo nových parametrov. Houlsby a kol. [14] sa s adaptérmi dostali na benchmarku GLUE do 0,8 percentuálneho bodu od plného doučenia, pričom pridali len 3,6 % parametrov. LoRA [15] sleduje rovnaký cieľ pomocou malých nízkorozmerných matíc.
- **Sentence-BERT** [5] je príbuzný, ale iný prístup: BERT alebo RoBERTa sa dodatočne trénuje tak, aby z neho vychádzali vetné vektory vhodné na porovnávanie podobnosti viet. Pre klasifikáciu emócií ho nepoužívame, no jeho autori systematicky porovnali `[CLS]` a mean pooling, čo je relevantné aj pre náš baseline.

Existujú aj multimodálne systémy, ktoré k textu pridávajú reč alebo obraz [7]. Náš projekt pracuje len s textom, preto ich nerozoberáme.

### 3.1 Čo robili účastníci SemEval-2025 Task 11

Úloha, ktorú riešime, bola súčasťou súťaže SemEval-2025 a Track A (multi-label detekcia emócií) pritiahol najviac tímov zo všetkých troch trackov [18]. Pri čítaní systémových článkov pre angličtinu sme si všimli, že sa v nich opakovane objavuje doučený RoBERTa. Tím NITK-VITAL [24] ho trénoval s *focal loss*, aby model nepodceňoval zriedkavé emócie. Tím Lotus [25] doplnil trénovacie texty o vysvetlenia vygenerované modelom Llama-3, ktoré mali pomôcť pri nejednoznačných vetách. Team A [26] porovnával anglické modely typu RoBERTa s mnohojazyčným XLM-RoBERTa.

Takmer všetky tímy riešili rovnaký problém ako my – emócie sú v dátach zastúpené veľmi nerovnomerne. To nás viedlo k tomu, aby sme aj v našich modeloch vážili triedy a prahy rozhodovania volili pre každú emóciu zvlášť.

### 3.2 Prečo RoBERTa

Pre druhú etapu sme popri BERT chceli vyskúšať aj RoBERTa, a to z troch dôvodov:

1. **Porovnateľný model.** RoBERTa-base má rovnaký počet vrstiev (12) aj rovnakú skrytú dimenziu (768) ako BERT-base, nie je však úplne rovnako veľká: má približne 125 mil. parametrov oproti približne 110 mil. pri BERT-base. Rozdiel pochádza hlavne z väčšieho slovníka (BPE s 50 265 tokenmi oproti WordPiece s 30 522 tokenmi), a teda väčšej vrstvy embeddingov. Okrem toho sa RoBERTa predtrénovala inak – na viac dátach, dlhšie, s dynamickým maskovaním a bez úlohy predikcie nasledujúcej vety [4]. Rozdiel vo výsledkoch preto nemožno pripísať len predtrénovaniu; ide o porovnanie dvoch modelov podobnej architektúry a rádovo rovnakej veľkosti, ktoré sa líšia predtrénovaním aj tokenizérom.
2. **Overený prístup.** Ako ukazuje predchádzajúca časť, doučený RoBERTa patril medzi najčastejšie a najúspešnejšie riešenia anglického Tracku A [24, 25].
3. **Hotový emočný model.** Na Hugging Face je dostupný RoBERTa už doučený na datasete GoEmotions [17, 21]. Mohli sme si teda položiť zaujímavú otázku: stačí vziať model, ktorý „pozná emócie“ z iného datasetu, alebo ho treba doučiť na našich dátach?

## 4. Baseline riešenie

### 4.1 Architektúra

1. **Tokenizácia.** Text sa tokenizuje tokenizérom `bert-base-uncased` (verzia pripnutá na commit `86b5e09…`), maximálna dĺžka 128 tokenov, padding s attention maskou.
2. **Kontextová reprezentácia.** Predtrénovaný enkóder BERT so **zmrazenými** váhami vytvorí vektor pre každý token.
3. **Reprezentácia textu.** Porovnali sme dva spôsoby poolingu:
   - **mean pooling** – priemer vektorov tokenov bez paddingu,
   - **CLS pooling** – vektor špeciálneho tokenu `[CLS]`.
   Vektory (768 dimenzií) sa vypočítajú raz a uložia (`artem_part/bert-base-uncased_len128/{mean,cls}`).
4. **Klasifikácia.** Vektory sa štandardizujú (`StandardScaler` fitovaný len na train) a pre každú emóciu sa trénuje samostatná binárna **logistická regresia** (5 nezávislých klasifikátorov), takže text môže dostať viac emócií.
5. **Prahovanie.** Pravdepodobnosti sa prevedú na binárne značky prahom 0,5 alebo prahmi zvolenými pre každú emóciu na dev.

Kód: `myroslav_part/classifier.py`, `train.py`, `tune_thresholds.py`; extrakcia príznakov: `artem_part/frozen_bert/encoder.py`, `extract_features.py`.

### 4.2 Ladenie na dev

Na dev (pri prahu 0,5) sme prehľadali mriežku:

- regularizácia `C` ∈ {0,0001; 0,0003; 0,001; 0,003; 0,01; 0,1; 1},
- vyváženie tried `class_weight` ∈ {None, balanced}.

| Pooling | Najlepšie bez vyváženia (dev macro-F1) | Najlepšie s `balanced` (dev macro-F1) | Zvolené |
|---|---|---|---|
| mean | C = 0,01 → 0,645 | C = 0,0003 → **0,692** | C = 0,0003, balanced |
| CLS | C = 0,1 → 0,651 | C = 0,0003 → **0,686** | C = 0,0003, balanced |

Vyváženie tried zlepšilo dev macro-F1 o približne 4–5 p. b., čo zodpovedá silnej nevyváženosti (najmä *anger*). Silná regularizácia (malé `C`) je potrebná, pretože 768-rozmerné príznaky a len 2 755 trénovacích textov vedú k preučeniu.

Následne sa pre každú emóciu zvolil prah z mriežky 0,10–0,90 (krok 0,05) maximalizáciou F1 na dev:

| Pooling | Prahy (anger, fear, joy, sadness, surprise) | Dev macro-F1 pri 0,5 | Dev macro-F1 s prahmi |
|---|---|---:|---:|
| mean | 0,60 / 0,30 / 0,60 / 0,50 / 0,60 | 0,692 | 0,739 |
| CLS | 0,50 / 0,35 / 0,50 / 0,50 / 0,50 | 0,686 | 0,693 |

Hodnoty s prahmi sú na dev optimistické, pretože prahy sa volili na tých istých 115 textoch. Ako **hlavný baseline** sme zvolili variant **mean pooling**, ktorý mal na dev lepší výsledok. Na teste bol vyhodnotený iba tento variant (CLS model je dostupný v aplikácii).

### 4.3 Výsledky baseline na teste (2 762 textov)

| Prahy | Macro-F1 | Micro-F1 | Exact match |
|---|---:|---:|---:|
| 0,5 | 0,657 | 0,689 | 0,334 |
| ladené na dev | **0,662** | **0,707** | **0,357** |

| Emócia (prahy z dev) | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| anger | 0,489 | 0,562 | 0,523 | 322 |
| fear | 0,663 | 0,969 | 0,787 | 1 541 |
| joy | 0,681 | 0,640 | 0,660 | 670 |
| sadness | 0,638 | 0,750 | 0,690 | 881 |
| surprise | 0,690 | 0,617 | 0,651 | 798 |

Pri *fear* model takmer vždy predikuje prítomnosť (recall 0,97 pri precision 0,66; 760 falošne pozitívnych z 1 221 negatívnych textov) – nízky prah 0,30 v kombinácii s vysokým výskytom triedy.

## 5. Metodika vyhodnotenia

### 5.1 Metriky

| Metrika | Popis |
|---|---|
| **Macro-F1** | Hlavná metrika (aj v SemEval-2025 Task 11). Priemer F1 cez päť emócií, každá emócia má rovnakú váhu bez ohľadu na početnosť. |
| **Micro-F1** | F1 zo súčtu TP, FP a FN cez všetky emócie; zohľadňuje početnosť tried (dominuje *fear*). |
| **Exact match** | Podiel textov, pri ktorých sa zhoduje všetkých päť značiek naraz. Prísna metrika pre multi-label úlohu. |
| **Precision / Recall / F1** | Pre každú emóciu zvlášť. |
| **Support** | Počet textov v teste, v ktorých sa emócia skutočne vyskytuje; pomáha interpretovať F1 jednotlivých emócií. |

Všetky modely sa vyhodnocujú spoločnou funkciou `daniil_part/evaluation.py` (`evaluate(y_true, probabilities, thresholds)`), ktorá počíta všetky uvedené metriky a ukladá `metrics.json` a `classification_report.csv`.

### 5.2 Pravidlá experimentov

- **train** sa používa len na učenie, **dev** na výber hyperparametrov, najlepšej epochy a prahov, **test** iba na finálne vyhodnotenie po zafixovaní všetkých rozhodnutí.
- **Prahy** sa volia pre každú emóciu zvlášť na dev (mriežka hodnôt, maximalizácia F1). Keďže dev má len 115 textov, uvádzame vždy aj výsledok s pevným prahom 0,5.
- **Rovnaké testovacie príklady a prahy.** Všetky modely sa hodnotia na rovnakom anglickom teste. Modely trénované na `data/processed` sa pôvodne hodnotili na 2 762 textoch, modely trénované na `data/extended` na 2 761 textoch; rozdiel je jediný príklad (`eng_test_track1_155`) s neplatným textom `#name?`, ktorý príprava rozšíreného datasetu odstraňuje. Pre súhrnné porovnanie v kapitole 9 sme preto všetky modely vyhodnotili na **2 761 spoločných textoch** (uložené pravdepodobnosti `test_proba.npy` sme vyfiltrovali podľa `id`) a **s prahmi zvolenými na dev** pre každý model. Preložené nemecké a španielske testy sa na hodnotenie **nepoužívajú**.
- **Jedna zmena na experiment.** Pri porovnaní BERT konfigurácií sa mení vždy len jeden faktor (počet odmrazených vrstiev alebo trénovacie dáta).
- **Viac seedov a štatistický test.** BERT konfigurácie sme spustili s tromi seedmi (42, 43, 44) a uvádzame priemer ± smerodajnú odchýlku. Rozdiely medzi modelmi overujeme párovým bootstrapom na teste (1 000 prevzorkovaní, 95 % interval rozdielu macro-F1).

## 6. Rozšírenie datasetu

**Motivácia.** Anglický train má len 2 755 textov. Chceli sme overiť, či viac trénovacích dát – aj keď strojovo preložených – zlepší doučené modely.

**Postup** (`daniil_part/src/prepare_extended_data.py`, `translate_texts.py`):

1. Načítali sa nemecké (`deu`) a španielske (`esp`) časti train a test z BRIGHTER (dev sa nepoužil).
2. Odstránili sa prázdne a neplatné texty (`<unset>`, `#name?`) a príklady bez všetkých piatich značiek.
3. Texty sa preložili do angličtiny modelmi **OPUS-MT** [20] `Helsinki-NLP/opus-mt-de-en` a `Helsinki-NLP/opus-mt-es-en`. Dlhé texty sa delia na časti namiesto orezania. Značky emócií sa preberajú bez zmeny.
4. Preklady sa pridali k anglickému train. Odstránili sa rovnaké texty (4 312 duplicít) a overilo sa, že žiadny text z train nie je v anglickom teste.
5. Anglický dev (115) a test (2 761) zostali nezmenené.

**Kontrola prekladov** (`daniil_part/reports/extended/translation_review/`):

- všetkých 8 896 dvojíc originál – preklad sa automaticky skontrolovalo heuristikami na prázdny výstup, podozrivý pomer dĺžok, stratu negácie a opakované znaky,
- dvojice označené heuristikami a náhodná vzorka 25 dvojíc na jazyk (`random.Random(42)`, poradie vloženia do cache) sa porovnali s originálom **s pomocou AI**, nie rodenými hovoriacimi,
- **139 prekladov bolo opravených s pomocou AI** (doplnenie vynechaného obsahu, oprava zjavných významových chýb). Pri oprave sa nepozerali značky emócií a žiadna značka sa nezmenila. Všetky opravy sú v `corrections.csv` (pozri Prílohu A).

Nejde teda o ľudsky overený preklad a sémanticky sa neskontrolovali všetky dvojice.

**Opätovná príprava dát s opravami.** Preklady sa ukladajú do cache `daniil_part/data/translation_cache/deu_to_eng.json` a `esp_to_eng.json` vo formáte `{"model": "...", "translations": {"<originál>": "<preklad>"}}`. Cache nie je v repozitári, preto pri príprave dát od začiatku treba opravy z `corrections.csv` použiť znova:

1. Spustiť prípravu raz, aby sa vytvorila cache: `python -m daniil_part.src.prepare_extended_data` (z koreňa repozitára).
2. Prepísať v cache preklady podľa `corrections.csv`, párované podľa (`language`, `original_text`):

   ```python
   import json, pandas as pd
   from pathlib import Path
   cache = Path("daniil_part/data/translation_cache")
   fixes = pd.read_csv("daniil_part/reports/extended/translation_review/corrections.csv", keep_default_na=False)
   for lang, group in fixes.groupby("language"):
       path = cache / f"{lang}_to_eng.json"
       data = json.loads(path.read_text(encoding="utf-8"))
       for row in group.itertuples():
           assert row.original_text in data["translations"], row.original_text[:60]
           data["translations"][row.original_text] = row.new_translation
       path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
   ```

3. Spustiť prípravu znova. Skript použije preklady z cache a model už neprekladá. Výsledok by mal mať 11 640 trénovacích a 2 761 testovacích textov (`daniil_part/reports/extended/final_sizes.json`).

Ak sa niektorý originál v cache nenájde (`assert` zlyhá), nová cache sa líši od pôvodnej a výsledok treba skontrolovať ručne.

**Výsledok:**

| | Pôvodný train | Rozšírený train |
|---|---:|---:|
| Počet textov | 2 755 | **11 640** |
| Bez emócie | 8,6 % | 18,5 % |
| Viac emócií | 50,2 % | 24,0 % |
| Slov (priemer / max) | 15,5 / 89 | 22,9 / 151 |

| Emócia | Rozšírený train | Anglický test |
|---|---:|---:|
| anger | 23,8 % | 11,6 % |
| fear | 22,4 % | 55,8 % |
| joy | 25,4 % | 24,3 % |
| sadness | 21,2 % | 31,9 % |
| surprise | 16,9 % | 28,9 % |

Rozdelenie emócií v rozšírenom train sa výrazne líši od anglického testu (najmä *fear*: 22 % vs. 56 %). Nemecká časť má navyše 30,7 % textov bez emócie (angličtina 8,6 %, španielčina 8,8 %) a emócia *disgust* zo zdrojových dát sa nespracúva. Tieto rozdiely ovplyvňujú výsledky (kapitola 9).

## 7. Fine-tuning BERT

**Architektúra** (`artem_part/frozen_bert/finetune.py`): text → `bert-base-uncased` → mean pooling (bez paddingu) → dropout 0,1 → jedna lineárna vrstva s 5 výstupmi → sigmoid. Doučený model **nahrádza** logistickú regresiu, nie je jej vstupom.

**Odmrazené vrstvy.** Porovnali sme tri konfigurácie:

| Konfigurácia | Čo sa trénuje | Trénovateľné parametre | Čas tréningu na seed* |
|---|---|---:|---:|
| 0 vrstiev | len výstupná vrstva (kontrolný beh) | 3 845 | ~42 s |
| 4 vrstvy | horné 4 vrstvy BERT + výstupná vrstva | 28,4 mil. | ~75 s |
| 12 vrstiev | celý BERT + výstupná vrstva | 109,5 mil. | ~135 s |

\* GPU v Google Colab, hodnoty `train_seconds` v `metrics.json`.

**Parametre tréningu:** 4 epochy, batch 32, max. 128 tokenov, AdamW, learning rate 2·10⁻⁵ pre BERT a 1·10⁻³ pre výstupnú vrstvu, binárna cross-entropia s váhami tried `pos_weight` vypočítanými z train, seedy 42, 43, 44. Najlepšia epocha sa volí podľa dev macro-F1 pri prahu 0,5, potom sa na dev zvolia prahy. Hyperparametre fine-tuningu sme nelaďovali (predvolené hodnoty).

**Experimenty:**

- `ft0_processed_mean`, `ft4_processed_mean`, `ft12_processed_mean` – vplyv počtu odmrazených vrstiev na pôvodnom anglickom train,
- `ft4_extended_mean` – 4 vrstvy na rozšírenom train (vplyv prekladových dát).

**Výsledky na teste** (priemer ± smerodajná odchýlka cez 3 seedy; pôvodné vyhodnotenie z `artem_part/reports/final_evaluation/summary.csv` – modely na `data/processed` na 2 762 textoch, rozšírený model na 2 761 textoch; porovnanie všetkých modelov za rovnakých podmienok je v kapitole 9):

| Konfigurácia | Dev macro-F1 (0,5) | Test macro-F1 (0,5) | Test macro-F1 (prahy z dev) | Micro-F1 (0,5) | Exact match (0,5) |
|---|---:|---:|---:|---:|---:|
| Baseline (zmrazený BERT + LR) | 0,692 | 0,657 | 0,662 | 0,689 | 0,334 |
| 0 vrstiev | 0,671 | 0,632 ± 0,001 | 0,635 ± 0,011 | 0,667 | 0,295 |
| 4 vrstvy | 0,707 | 0,692 ± 0,003 | 0,696 ± 0,003 | 0,722 | 0,394 |
| **12 vrstiev** | **0,722** | **0,705 ± 0,005** | **0,702 ± 0,009** | **0,735** | **0,420** |
| 4 vrstvy, rozšírený train | 0,718 | 0,687 ± 0,002 | 0,684 ± 0,003 | 0,724 | 0,373 |

**Párový bootstrap** (test, prah 0,5, 1 000 prevzorkovaní):

| Porovnanie | Rozdiel macro-F1 | 95 % interval | Záver |
|---|---:|---|---|
| 4 vrstvy vs. baseline | +0,035 | [+0,028; +0,043] | významný rozdiel |
| 12 vrstiev vs. baseline | +0,048 | [+0,039; +0,056] | významný rozdiel |
| 12 vrstiev vs. 4 vrstvy | +0,013 | [+0,007; +0,019] | malý, ale významný |
| 4 vrstvy: anglický vs. rozšírený train | +0,006 | [−0,003; +0,015] | nerozlíšiteľné od nuly |

**Zistenia:**

- Fine-tuning jasne prekonáva zmrazené príznaky. Odmrazenie 12 vrstiev zlepšilo macro-F1 o 4,8 p. b. oproti baseline.
- Tréning 4 horných vrstiev dosiahol približne 73 % zlepšenia 12 vrstiev (0,035 z 0,048) za približne 56 % času.
- Kontrolný beh s 0 vrstvami je horší ako logistická regresia – samotná lineárna vrstva trénovaná 4 epochy je pravdepodobne nedotrénovaná, kým logistická regresia sa optimalizuje do konvergencie.
- Preložené nemecké a španielske dáta nepriniesli merateľné zlepšenie, hoci dev macro-F1 bolo vyššie (0,718 vs. 0,707) – príklad, prečo nemožno spoliehať na 115 dev textov.
- Prahy ladené na dev pri doučených modeloch výsledok na teste prakticky nemenia (rozdiel v rámci smerodajnej odchýlky).

## 8. Experimenty s RoBERTa

### 8.1 Predtrénovaný model GoEmotions (bez tréningu)

Model `SamLowe/roberta-base-go_emotions` [21] má 28 nezávislých výstupov (sigmoid) pre emócie GoEmotions [17]. Váhy sme nemenili (`daniil_part/roberta/evaluate_pretrained.py`). Porovnali sme na dev štyri spôsoby, ako z 28 emócií získať našich päť:

- **direct** – priamo výstupy GoEmotions s rovnakým názvom (anger, fear, joy, sadness, surprise),
- **max**, **mean**, **noisy-OR** – agregácia všetkých emócií GoEmotions, ktoré oficiálne Ekmanovo mapovanie [27] priraďuje danej emócii (napr. *joy* ← joy, amusement, excitement, …).

| Spôsob | Dev macro-F1 | Dev micro-F1 | Dev exact match |
|---|---:|---:|---:|
| **direct** | **0,632** | 0,659 | 0,296 |
| max | 0,615 | 0,654 | 0,278 |
| mean | 0,613 | 0,654 | 0,261 |
| noisy-OR | 0,608 | 0,654 | 0,261 |

Najlepšie vyšlo priame mapovanie, preto sme ho použili ďalej. Model priraďuje textom z BRIGHTER veľmi nízke pravdepodobnosti, preto bolo potrebné rozšíriť mriežku prahov aj pod 0,05:

| Prahy | Test macro-F1 | Micro-F1 | Exact match |
|---|---:|---:|---:|
| 0,5 | 0,164 | 0,175 | 0,153 |
| ladené na dev, mriežka od 0,05 | 0,370 | 0,384 | 0,224 |
| ladené na dev, mriežka aj pod 0,05 (0,0075 / 0,002 / 0,005 / 0,015 / 0,0075) | **0,551** | 0,597 | 0,219 |

Ani po rekalibrácii prahov model nedosiahne baseline (0,551 vs. 0,662). GoEmotions a BRIGHTER majú odlišné anotačné pravidlá aj domény (Reddit vs. rôzne zdroje), takže dobrý výsledok na jednom datasete negarantuje dobrý výsledok na druhom. Tento experiment ukazuje, že doučenie na cieľových dátach je nevyhnutné.

### 8.2 Vlastný fine-tuning RoBERTa

Skript `daniil_part/roberta/finetune.py` používa pôvodný `FacebookAI/roberta-base` [22] (nie checkpoint GoEmotions) a rovnaké funkcie ako BERT fine-tuning (pooling, zmrazovanie, optimalizátor, predikcia, prahy). Celý enkóder a nová výstupná vrstva s 5 výstupmi sa trénujú spolu.

**Parametre:** 12 odmrazených vrstiev, 4 epochy, max. 128 tokenov, batch 8 s gradient accumulation 4 (efektívny batch 32), AdamW, learning rate 2·10⁻⁵ (enkóder) a 1·10⁻³ (výstupná vrstva), mixed precision, váhy tried z train, seed 42, trénovacie dáta: **rozšírený train** (11 640 textov), GPU NVIDIA RTX 5060 (~70–80 s na epochu).

| Epocha | Trénovacia strata | Dev macro-F1 (0,5) |
|---:|---:|---:|
| 1 | 0,770 | 0,706 |
| 2 | 0,540 | 0,709 |
| **3** | 0,421 | **0,737** |
| 4 | 0,337 | 0,737 |

Najlepšia epocha: 3; prahy z dev: anger 0,5, fear 0,7, joy 0,25, sadness 0,7, surprise 0,5 (dev macro-F1 0,766).

### 8.3 Dodatočné doučenie

Z najlepšieho checkpointu sme spustili ďalšie 3 epochy s nižšími learning rate (1·10⁻⁵ enkóder, 2·10⁻⁴ výstupná vrstva) a novým stavom optimalizátora. Pôvodný checkpoint sa zahrnul do porovnania na dev, takže horšia epocha ho nemohla nahradiť.

| Epocha | Trénovacia strata | Dev macro-F1 (0,5) |
|---:|---:|---:|
| 3 (východiskový checkpoint) | – | 0,737 |
| 4 | 0,353 | 0,719 |
| **5** | 0,292 | **0,741** |
| 6 | 0,244 | 0,724 |

Trénovacia strata ďalej klesá, ale dev macro-F1 kolíše – znak začínajúceho preučenia.

### 8.4 Výsledky RoBERTa na teste (2 761 textov, prahy z dev)

| Model | Macro-F1 | Micro-F1 | Exact match |
|---|---:|---:|---:|
| RoBERTa GoEmotions (bez tréningu) | 0,551 | 0,597 | 0,219 |
| **RoBERTa fine-tuning (4 epochy, najlepšia 3.)** | **0,713** | **0,745** | 0,414 |
| RoBERTa + dodatočné doučenie (najlepšia 5. epocha) | 0,712 | 0,745 | **0,423** |

Dodatočné doučenie zlepšilo dev o 0,3 p. b., na teste však macro-F1 zostalo prakticky rovnaké (−0,1 p. b.); mierne sa zlepšil iba exact match. Do aplikácie sa použil checkpoint po dodatočnom doučení.

## 9. Výsledky experimentov

### 9.1 Súhrnná tabuľka

Všetky modely sú vyhodnotené za rovnakých podmienok: na **2 761 spoločných anglických testovacích textoch**, **s prahmi zvolenými na dev** pre každý model a spoločnou funkciou `evaluation.py`. BERT konfigurácie: priemer ± smerodajná odchýlka z 3 seedov; RoBERTa: 1 seed.

| # | Metóda | Trénovacie dáta | Macro-F1 | Micro-F1 | Exact match |
|---|---|---|---:|---:|---:|
| 1 | Zmrazený BERT (mean) + LR – **baseline** | EN (2 755) | 0,662 | 0,707 | 0,357 |
| 2 | RoBERTa GoEmotions, bez tréningu | – | 0,551 | 0,597 | 0,219 |
| 3 | BERT fine-tuning, 0 vrstiev | EN | 0,636 ± 0,011 | 0,680 | 0,306 |
| 4 | BERT fine-tuning, 4 vrstvy | EN | 0,697 ± 0,003 | 0,731 | 0,417 |
| 5 | BERT fine-tuning, 12 vrstiev | EN | 0,702 ± 0,009 | 0,734 | 0,415 |
| 6 | BERT fine-tuning, 4 vrstvy | EN+DE+ES (11 640) | 0,684 ± 0,003 | 0,720 | 0,372 |
| 7 | RoBERTa fine-tuning, 12 vrstiev | EN+DE+ES (11 640) | **0,713** | **0,745** | 0,414 |
| 8 | RoBERTa + dodatočné doučenie | EN+DE+ES (11 640) | 0,712 | 0,745 | **0,423** |

Riadky 1 a 3–6 sú prepočítané z uložených pravdepodobností (`artem_part/reports/finetune/*/test_proba.npy`) po odstránení textu `eng_test_track1_155` a s prahmi uloženými v `metrics.json` každého behu; riadky 2, 7 a 8 boli vyhodnotené priamo na 2 761 textoch (`daniil_part/reports/`). Oproti hodnotám na 2 762 textoch sa výsledky menia najviac o 0,001.

### 9.2 Porovnanie s baseline

| Metóda | Δ Macro-F1 | Δ Micro-F1 | Δ Exact match |
|---|---:|---:|---:|
| BERT 4 vrstvy | +0,035 | +0,024 | +0,060 |
| BERT 12 vrstiev | +0,040 | +0,027 | +0,058 |
| RoBERTa fine-tuning | **+0,051** | **+0,038** | +0,057 |
| RoBERTa GoEmotions | −0,111 | −0,110 | −0,138 |

**Interpretácia:**

- Najlepší výsledok dosiahol doučený **RoBERTa** (macro-F1 0,713), o 5,1 p. b. lepší než baseline. Exact match vzrástol z 0,357 na 0,414.
- Rozdiel medzi RoBERTa (0,713) a BERT s 12 vrstvami (0,702 ± 0,009; jednotlivé seedy 0,691 – 0,712) je približne 1 p. b. a najlepší seed BERT dosahuje prakticky rovnakú hodnotu. RoBERTa sme trénovali len s jedným seedom a na rozšírenom train, takže **nemožno jednoznačne tvrdiť, že RoBERTa je lepší model** – bolo by potrebné viac seedov, rovnaké trénovacie dáta a bootstrap.
- So štatistickým testom (párový bootstrap, prah 0,5, kapitola 7) je potvrdené zlepšenie BERT s 4 aj 12 vrstvami oproti baseline.
- Rozšírenie dát pri BERT nepomohlo (0,684 vs. 0,697), pri RoBERTa sme vplyv dát samostatne neoverili.
- Model doučený na inom emočnom datasete (GoEmotions) bez prispôsobenia zaostáva aj za baseline.

### 9.3 Výsledky pre jednotlivé emócie

F1 na 2 761 spoločných testovacích textoch, prahy z dev (BERT: priemer z 3 seedov):

| Emócia | Support | Baseline | RoBERTa GoEmotions | BERT 12 vrstiev | RoBERTa fine-tuning |
|---|---:|---:|---:|---:|---:|
| anger | 321 | 0,524 | 0,455 | **0,590** | **0,590** |
| fear | 1 540 | 0,787 | 0,731 | 0,801 | **0,825** |
| joy | 670 | 0,660 | 0,508 | **0,702** | 0,700 |
| sadness | 880 | 0,690 | 0,668 | 0,724 | **0,751** |
| surprise | 798 | 0,652 | 0,393 | 0,695 | **0,699** |

Precision a recall doučeného RoBERTa:

| Emócia | Precision | Recall | F1 |
|---|---:|---:|---:|
| anger | 0,558 | 0,626 | 0,590 |
| fear | 0,790 | 0,864 | 0,825 |
| joy | 0,581 | 0,879 | 0,700 |
| sadness | 0,746 | 0,757 | 0,751 |
| surprise | 0,596 | 0,845 | 0,699 |

**Analýza:**

- **anger** je najťažšia emócia vo všetkých modeloch (F1 0,46–0,59). Je najzriedkavejšia (~12 %) a v dev má len 16 pozitívnych príkladov, takže prah je odhadnutý nespoľahlivo. Fine-tuning ju zlepšil najviac v absolútnych číslach (+6,6 p. b.).
- **fear** má najvyššie F1, čiastočne kvôli vysokej početnosti (56 % textov). Baseline ju predikoval takmer vždy (recall 0,97); doučené modely majú vyváženejší pomer precision/recall.
- **surprise** fine-tuning zlepšil o 4–5 p. b., naopak model GoEmotions ju takmer nerozpoznáva (0,393) – *surprise* je v GoEmotions anotovaná inak.
- **joy** a **surprise** majú pri RoBERTa vysoký recall, ale nízku precision (napr. joy 0,58 / 0,88). Prah 0,25 pre joy zvolený na 31 dev príkladoch je pravdepodobne príliš nízky.
- BERT a RoBERTa sú si pri jednotlivých emóciách veľmi blízko: RoBERTa je výraznejšie lepší pri *fear* (+2,4 p. b.) a *sadness* (+2,7 p. b.), pri ostatných emóciách sa líšia najviac o 0,4 p. b.

## 10. Aplikácia

Aplikácia `app/app.py` (Streamlit) umožňuje zadať anglický text a porovnať predikcie viacerých modelov naraz.

**Spustenie:**

```bash
pip install -r requirements.txt
git lfs pull                 # váhy modelov sú uložené cez Git LFS
streamlit run app/app.py     # alebo: bash scripts/run_app.sh
```

**Pripojené modely** (výber cez `multiselect`, predvolený je prvý):

| Názov v aplikácii | Súbory | Popis |
|---|---|---|
| BERT CLS pooling (logistic regression) | `app/models/bert_logreg/logreg_cls.joblib`, `thresholds_cls.json` | baseline s CLS poolingom; BERT enkóder sa stiahne pri prvom použití |
| BERT mean pooling (logistic regression) | `app/models/bert_logreg/logreg_mean.joblib`, `thresholds_mean.json` | hlavný baseline |
| BERT fine-tuned | `app/models/bert_encoder/` | BERT s 12 odmrazenými vrstvami (seed 42, samostatný beh s uložením modelu `ft12_processed_mean_saved_cpu_seed42`), prahy z dev v `emotion_config.json` |
| RoBERTa fine-tuned (.pt) | `app/models/pytorch/model.pt` | RoBERTa po dodatočnom doučení (najlepšia 5. epocha), prahy z dev |

**Použitie:**

1. V poli *Models to compare* vyberte jeden alebo viac modelov.
2. Do poľa *Text to analyze* zadajte anglický text, napr. *„I am so happy to see you, but worried about tomorrow.“*
3. Kliknite na *Detect emotions*.

**Čo aplikácia zobrazí:**

- pre každý model zoznam predikovaných emócií – tých, ktorých pravdepodobnosť dosiahla prah daného modelu (jeden text môže dostať viac emócií, napr. *joy* aj *fear*),
- súhrn: koľko a aký podiel vybraných modelov predikovalo každú emóciu,
- porovnávaciu tabuľku modelov (🟢 predikovaná / ⚪ nepredikovaná emócia).

Pravdepodobnosti ani istotu modelov aplikácia nezobrazuje.

**Rozdiel oproti vyhodnoteniu.** Ak žiadna emócia neprekročí prah, aplikácia **vždy vráti emóciu s najvyššou pravdepodobnosťou** (`argmax`), takže text v aplikácii nikdy nezostane bez emócie. Pri vyhodnotení na teste sa to nerobí – tam text môže dostať aj nulu emócií (v teste je 10,6 % takých textov). Predikcie v aplikácii sa preto pri textoch bez emócie líšia od predikcií, z ktorých sú vypočítané metriky v kapitole 9.

Aplikácia slúži na demonštráciu; nie je verejne nasadená a nebola testovaná používateľmi mimo tímu.

## 11. Reprodukovateľnosť

### 11.1 Štruktúra projektu

```
emotion-detection-semeval11/
├── app/                      Streamlit aplikácia
│   ├── app.py
│   └── models/               váhy modelov (Git LFS)
│       ├── bert_logreg/      baseline LR (CLS, mean) + prahy
│       ├── bert_encoder/     doučený BERT (safetensors, tokenizér, emotion_config.json)
│       └── pytorch/          doučený RoBERTa (model.pt)
├── data/                     kópia dát z daniil_part/data/ pre skripty BERT a baseline
│   ├── processed/            vyčistené anglické dáta (train 2 755 / dev 115 / test 2 762)
│   └── extended/             rozšírený train 11 640 + anglický dev 115 a test 2 761
├── daniil_part/              účastník 1: dáta, evaluácia, RoBERTa
│   ├── data/                 výstup prípravy dát (originál; obsah zhodný s data/)
│   │   ├── processed/
│   │   ├── extended/
│   │   └── translation_cache/   cache prekladov (vzniká pri príprave, nie je v Gite)
│   ├── src/                  data_preparation.py, prepare_extended_data.py, translate_texts.py, …
│   ├── roberta/              evaluate_pretrained.py, finetune.py
│   ├── frozen_bert/          kópia funkcií fine-tuningu, ktoré používa RoBERTa
│   ├── evaluation.py         spoločná evaluácia
│   └── reports/              štatistiky, kontrola prekladov, výsledky RoBERTa
├── artem_part/               účastník 2: BERT
│   ├── frozen_bert/          encoder.py, extract_features.py, finetune.py, bootstrap_compare.py, testy
│   ├── bert-base-uncased_len128/{mean,cls}/   predpočítané príznaky (Git LFS)
│   └── reports/              finetune/ (pravdepodobnosti, metriky) a final_evaluation/ (summary.csv)
├── myroslav_part/            účastník 3: baseline klasifikátory
│   ├── classifier.py, train.py, tune_thresholds.py
│   ├── outputs/              dev pravdepodobnosti a predikcie
│   └── reports/runs_log.jsonl   záznam všetkých behov
├── docs/                     dokumentácia a Príloha A
├── scripts/                  run.sh, run_app.sh
└── requirements.txt          závislosti aplikácie
```

### 11.2 Závislosti

- Python 3.13 (testované 3.13.8 a 3.14), `numpy`, `pandas`, `scikit-learn==1.9.1`, `joblib`, `torch`, `transformers`, `safetensors`, `streamlit`.
- Aplikácia: `requirements.txt` v koreni. Jednotlivé časti majú vlastné `requirements*.txt` (`daniil_part/`, `artem_part/frozen_bert/`).
- Fine-tuning vyžaduje GPU (BERT: Google Colab T4; RoBERTa: RTX 5060, PyTorch 2.14.1+cu130). Pre preklady sa pri prvom spustení stiahnu modely OPUS-MT.
- Verzia `bert-base-uncased` je pripnutá na revíziu `86b5e0934494bd15c9632b12f734a8a67f723594`.

### 11.3 Príkazy

Po presune súborov do priečinkov účastníkov sa skripty líšia v tom, odkiaľ berú cesty. Preto sa **všetky príkazy spúšťajú z koreňa repozitára** a skripty, ktoré importujú balík `daniil_part`, sa spúšťajú cez `python -m`.

```bash
git lfs pull                                   # príznaky, pravdepodobnosti a váhy modelov

# 1. Príprava dát → daniil_part/data/ a daniil_part/reports/
python daniil_part/src/data_preparation.py
python -m daniil_part.src.prepare_extended_data          # preklad DE/ES, na CPU môže trvať dlho
# opravy prekladov z corrections.csv: pozri kapitolu 6
cp -r daniil_part/data/processed daniil_part/data/extended data/   # skripty BERT a baseline čítajú data/

# 2. Zmrazené príznaky BERT → features/bert-base-uncased_len128/{mean,cls}
python artem_part/frozen_bert/extract_features.py --data-dir data/processed --out-dir features \
    --model bert-base-uncased --revision 86b5e0934494bd15c9632b12f734a8a67f723594 \
    --max-length 128 --batch-size 32
# alebo bez prepočtu: mkdir -p features && cp -r artem_part/bert-base-uncased_len128 features/

# 3. Baseline → models/, reports/runs_log.jsonl a outputs/ v koreni
python myroslav_part/train.py --pooling mean
python myroslav_part/train.py --pooling cls
python myroslav_part/train.py --pooling mean --final     # jediné vyhodnotenie na teste

# 4. Fine-tuning BERT (0 / 4 / 12 vrstiev, 3 seedy) → runs/<tag>/, potom skopírovať do artem_part/reports/finetune/
python artem_part/frozen_bert/finetune.py --data-dir data/processed --unfreeze-layers 12 \
    --seeds 42,43,44 --eval-test --revision 86b5e0934494bd15c9632b12f734a8a67f723594
python artem_part/frozen_bert/evaluate_runs.py --runs-dir artem_part/reports/finetune \
    --out artem_part/reports/final_evaluation
python artem_part/frozen_bert/export_baseline_proba.py models/logreg_mean.joblib \
    features/bert-base-uncased_len128/mean artem_part/reports/finetune/baseline_logreg_mean/seed_0
python artem_part/frozen_bert/bootstrap_compare.py artem_part/reports/finetune/ft12_processed_mean data/processed \
    artem_part/reports/finetune/baseline_logreg_mean data/processed

# 5. RoBERTa → daniil_part/reports/ a daniil_part/runs/
python -m daniil_part.roberta.evaluate_pretrained                    # GoEmotions, bez tréningu
python -u -m daniil_part.roberta.finetune --device cuda              # vlastný fine-tuning
python -u -m daniil_part.roberta.finetune --device cuda \
    --continue-from daniil_part/runs/roberta_extended_ft12_seed42/model.pt --epochs 3   # dodatočné doučenie

# 6. Aplikácia
streamlit run app/app.py                       # alebo: bash scripts/run_app.sh
```

Poznámky k cestám:

- `daniil_part/src/*` a `daniil_part/roberta/*` počítajú cesty od priečinka `daniil_part/` (čítajú `daniil_part/data/`, zapisujú do `daniil_part/reports/` a `daniil_part/runs/`). Skripty `prepare_extended_data`, `evaluate_pretrained` a `roberta.finetune` importujú `daniil_part.…`, preto pri spustení cez `python cesta/skript.py` zlyhajú na `ModuleNotFoundError`; treba `python -m` z koreňa.
- `myroslav_part/train.py` a skripty v `artem_part/frozen_bert/` používajú cesty relatívne k aktuálnemu priečinku (`data/`, `features/`, `models/`, `runs/`), preto sa spúšťajú z koreňa a potrebujú `data/` a `features/` v koreni.
- `scripts/run.sh` obsahuje `streamlit run app.py`, čo z koreňa nefunguje; správny je `scripts/run_app.sh`.

Ďalšie podrobnosti sú v README súboroch častí (`artem_part/frozen_bert/README.md`, `daniil_part/README_EXTENDED.md`, `daniil_part/roberta/README.md`); cesty v nich pochádzajú z obdobia pred presunom do priečinkov účastníkov.

### 11.4 Parametre a výstupy

- Každý beh BERT fine-tuningu ukladá `summary.json` s argumentmi, verziami knižníc a SHA-256 hashmi dátových súborov.
- Baseline zapisuje každý beh do `myroslav_part/reports/runs_log.jsonl` (C, class_weight, prahy, verzie knižníc, čas).
- RoBERTa ukladá `config.json`, `history.json`, `metrics.json` a `classification_report.csv` do `daniil_part/reports/roberta_finetune/`.

### 11.5 Umiestnenie váh

- Modely pre aplikáciu sú v `app/models/` a v repozitári sú uložené cez **Git LFS** (`*.safetensors`, `*.npy`, `model.pt`); po klonovaní treba spustiť `git lfs pull`.
- Checkpointy počas tréningu sa ukladajú do `runs/` (BERT) a `daniil_part/runs/` (RoBERTa); nie sú v Gite.
- Tréning na GPU nie je bit po bite deterministický; opakovaný beh s rovnakým seedom dá veľmi podobné, nie identické čísla.

## 12. Diskusia a obmedzenia

- **Chyby prekladu.** Preklady OPUS-MT sme kontrolovali len heuristikami a na vzorke, pričom porovnanie s originálom aj 139 opráv sa robili s pomocou AI; nejde o ľudsky overený preklad. Niektoré texty môžu stále obsahovať chybný význam, nejednoznačný slang alebo stratené emotikony. Značky emócií sa prenášajú z originálu, hoci preklad môže emóciu oslabiť alebo zmeniť.
- **Posun rozdelenia v rozšírených dátach.** Rozšírený train má iné rozdelenie emócií ako anglický test (fear 22 % vs. 56 %), nemecká časť má 30,7 % textov bez emócie. Pravdepodobne aj preto rozšírenie dát pri BERT nepomohlo.
- **Nevyváženosť tried.** *anger* má v teste len 322 pozitívnych príkladov a vo všetkých modeloch najnižšie F1. Váženie tried pomohlo baseline, ale problém neodstránilo; focal loss [24] ani iné metódy sme neskúšali.
- **Malý dev.** Dev má 115 textov (anger 16, joy a surprise po 31). Výber C, epochy a prahov je preto hlučný: napr. rozšírený BERT mal lepší dev, ale horší test, a prahy ladené na dev pri doučených modeloch test nezlepšili.
- **Možné preučenie.** Pri RoBERTa klesá trénovacia strata až na 0,24, kým dev macro-F1 kolíše (0,719–0,741). Dodatočné doučenie nezlepšilo test.
- **Rozdiely medzi behmi.** BERT 12 vrstiev má medzi seedmi rozptyl macro-F1 až 1 p. b. (0,698–0,709). RoBERTa sme spustili len s jedným seedom, preto jeho rozdiel oproti BERT (~1 p. b.) nepovažujeme za preukázaný.
- **Neúplne kontrolované porovnanie.** RoBERTa bol trénovaný na rozšírenom train, BERT 12 vrstiev na pôvodnom. Hyperparametre fine-tuningu (learning rate, počet epôch) sme nelaďovali.
- **Porovnateľnosť.** Dáta sú vyčistené verzie oficiálnych častí, takže výsledky nie sú priamo porovnateľné s oficiálnym leaderboardom SemEval. Test s 2 761 a 2 762 textami sa líši jedným neplatným príkladom.
- **Aplikácia** je lokálna demonštrácia, nebola verejne nasadená ani testovaná externými používateľmi.

## 13. Záver

- **Ciele 1. etapy** sme splnili: implementovali sme baseline (zmrazený BERT + 5 logistických regresií) s výberom poolingu, ladením regularizácie, vyvážením tried a prahmi z dev. Baseline dosiahol na teste macro-F1 **0,662**.
- **Ciele 2. etapy** sme splnili: rozšírili sme train zo 2 755 na 11 640 textov prekladom, porovnali fine-tuning BERT s 0, 4 a 12 vrstvami, otestovali predtrénovaný RoBERTa GoEmotions a vlastný fine-tuning RoBERTa, všetko jednotnou evaluáciou.
- **Zlepšenie oproti baseline:** najlepší model (doučený RoBERTa) dosiahol macro-F1 **0,713** (+5,1 p. b.), micro-F1 0,745 (+3,8 p. b.) a exact match 0,414 (+5,7 p. b.). Doučený BERT s 12 vrstvami dosiahol za rovnakých podmienok 0,702 (+4,0 p. b.); pri pevnom prahu 0,5 je jeho zlepšenie +4,8 p. b. a párový bootstrap ho potvrdil ako štatisticky významné.
- **Hlavné poznatky:** fine-tuning je jasne lepší než zmrazené príznaky; tréning len 4 horných vrstiev dá väčšinu zlepšenia za približne polovicu času; strojovo preložené dáta z iných jazykov nepriniesli merateľné zlepšenie; model doučený na inom emočnom datasete bez prispôsobenia nestačí.
- **Ďalšia práca:** viac seedov a bootstrap pre RoBERTa, RoBERTa na pôvodnom anglickom train, väčšia validačná množina vyčlenená z train, focal loss pre zriedkavé emócie a ladenie hyperparametrov.

## 14. Príspevky členov tímu

| Člen tímu | Rola | Vykonaná práca |
|---|---|---|
| Danil Sputai (GitHub: Sputaiok1925) | Účastník 1 – dáta a evaluácia | načítanie a čistenie BRIGHTER, štatistiky dát, spoločná evaluácia `evaluation.py`, rozšírenie datasetu prekladom DE/ES a kontrola prekladov, experimenty s RoBERTa (GoEmotions, agregácia emócií, fine-tuning, dodatočné doučenie) |
| Artem Polianetsky (GitHub: Archi) | Účastník 2 – BERT | zmrazený BERT enkóder, extrakcia príznakov (mean, CLS), fine-tuning BERT s 0/4/12 vrstvami na pôvodných aj rozšírených dátach, 3 seedy, párový bootstrap, uloženie modelu pre aplikáciu, automatické testy |
| Myroslav Yatsenko | Účastník 3 – klasifikátory | baseline: 5 logistických regresií na zmrazených príznakoch, porovnanie mean/CLS poolingu, ladenie C a vyváženia tried, ladenie prahov na dev, záznam behov, uloženie modelov |
| Dmytro Varich | Účastník 4 – aplikácia a dokumentácia | aplikácia Streamlit, integrácia všetkých modelov, prehľad existujúcich metód a dokumentácia 1. etapy, zlúčenie vetiev |

## 15. Použitie LLM a AI agentov

Pri projekte sme používali LLM a AI agentov (napr. ChatGPT, GitHub Copilot, Claude) na rešerš, písanie a ladenie kódu, opravu prekladov a úpravu dokumentácie. Podrobný popis – použité nástroje a modely, účel, prompty a relevantné výstupy – je v samostatnej prílohe [Príloha A – Použitie LLM a AI agentov](Priloha_A_LLM.md).

## 16. Zdroje

[1] Sailunaz, K., Dhaliwal, M., Rokne, J., & Alhajj, R. (2018). *Emotion detection from text and speech: a survey.* Social Network Analysis and Mining, 8, 1–26.

[2] Batbaatar, E., Li, M., & Ryu, K. H. (2019). *Semantic-emotion neural network for emotion recognition from text.* IEEE Access, 7, 111866–111878.

[3] Vaswani, A., et al. (2017). *Attention Is All You Need.* Advances in Neural Information Processing Systems, 30. https://papers.nips.cc/paper/7181-attention-is-all-you-need

[4] Liu, Y., et al. (2019). *RoBERTa: A Robustly Optimized BERT Pretraining Approach.* arXiv:1907.11692. https://arxiv.org/abs/1907.11692

[5] Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* Proceedings of EMNLP-IJCNLP 2019, 3982–3992. https://doi.org/10.18653/v1/D19-1410

[6] Mohammad, S. M., & Turney, P. D. (2013). *Crowdsourcing a Word–Emotion Association Lexicon.* Computational Intelligence, 29(3), 436–465. https://doi.org/10.1111/j.1467-8640.2012.00460.x

[7] Kusal, S., Patil, S., Choudrie, J., Kotecha, K., Vora, D., & Pappas, I. (2022). *A Review on Text-Based Emotion Detection—Techniques, Applications, Datasets, and Future Directions.* arXiv:2205.03235. https://arxiv.org/abs/2205.03235

[8] Singh, S. K. (2025, August 2). *Using BERT: Strategies for Text Classification.* Medium. https://medium.com/@shubham.ksingh.cer14/using-bert-strategies-for-text-classification-32f9c211576d

[9] Raschka, S. (2026, September 29). *Language Models for Text Classification: From Bag-of-Words to Jev.* https://magazine.sebastianraschka.com/p/classifier-history-and-jev

[10] Sagar, P., Ruban, S., & Vimalrajan, M. (2025). *Improving Fine-Grained Emotion Detection in Text with BERT and GoEmotions.* Premier Journal of Science, 15, 100204. https://doi.org/10.70389/PJS.100204

[11] Kim, Y. (2014). *Convolutional Neural Networks for Sentence Classification.* Proceedings of EMNLP 2014, 1746–1751. https://doi.org/10.3115/v1/D14-1181

[12] Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding.* Proceedings of NAACL-HLT 2019, 4171–4186. https://doi.org/10.18653/v1/N19-1423

[13] Hochreiter, S., & Schmidhuber, J. (1997). *Long Short-Term Memory.* Neural Computation, 9(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735

[14] Houlsby, N., et al. (2019). *Parameter-Efficient Transfer Learning for NLP.* Proceedings of ICML 2019, 2790–2799. https://proceedings.mlr.press/v97/houlsby19a.html

[15] Hu, E. J., et al. (2021). *LoRA: Low-Rank Adaptation of Large Language Models.* arXiv:2106.09685. https://arxiv.org/abs/2106.09685

[16] Galal, O., Abdel-Gawad, A. H., & Farouk, M. (2024). *Rethinking of BERT Sentence Embedding for Text Classification.* Neural Computing and Applications, 36, 20245–20258. https://doi.org/10.1007/s00521-024-10212-3

[17] Demszky, D., et al. (2020). *GoEmotions: A Dataset of Fine-Grained Emotions.* Proceedings of ACL 2020, 4040–4054. https://doi.org/10.18653/v1/2020.acl-main.372

[18] Muhammad, S. H., Ousidhoum, N., Abdulmumin, I., et al. (2025). *SemEval-2025 Task 11: Bridging the Gap in Text-Based Emotion Detection.* Proceedings of the 19th International Workshop on Semantic Evaluation (SemEval-2025), 2558–2569. https://aclanthology.org/2025.semeval-1.327/

[19] Muhammad, S. H., Ousidhoum, N., Abdulmumin, I., et al. (2025). *BRIGHTER: BRIdging the Gap in Human-Annotated Textual Emotion Recognition Datasets for 28 Languages.* Proceedings of ACL 2025 (Volume 1: Long Papers), 8895–8916. https://doi.org/10.18653/v1/2025.acl-long.436 ; dataset: https://brighter-dataset.github.io/

[20] Tiedemann, J., & Thottingal, S. (2020). *OPUS-MT – Building open translation services for the World.* Proceedings of EAMT 2020, 479–480. https://aclanthology.org/2020.eamt-1.61/ ; modely: https://huggingface.co/Helsinki-NLP/opus-mt-de-en, https://huggingface.co/Helsinki-NLP/opus-mt-es-en

[21] SamLowe. *roberta-base-go_emotions* [model]. Hugging Face. https://huggingface.co/SamLowe/roberta-base-go_emotions

[22] FacebookAI. *roberta-base* [model]. Hugging Face. https://huggingface.co/FacebookAI/roberta-base

[23] Google. *bert-base-uncased* [model], revízia 86b5e09. Hugging Face. https://huggingface.co/google-bert/bert-base-uncased

[24] Kesanam, A., Venkata Ravi Ram, G., et al. (2025). *NITK-VITAL at SemEval-2025 Task 11: Focal-RoBERTa: Addressing Class Imbalance in Multi-Label Emotion Classification.* Proceedings of SemEval-2025, 1077–1081. https://aclanthology.org/2025.semeval-1.142/

[25] Ranjbar, N., & Baghbani, H. (2025). *Lotus at SemEval-2025 Task 11: RoBERTa with Llama-3 Generated Explanations for Multi-Label Emotion Classification.* arXiv:2502.19935. https://arxiv.org/abs/2502.19935

[26] Sahil, P. S., & Jamatia, A. (2025). *Team A at SemEval-2025 Task 11: Breaking Language Barriers in Emotion Detection with Multilingual Models.* arXiv:2502.19856. https://arxiv.org/abs/2502.19856

[27] Google Research. *GoEmotions – Ekman mapping* (`ekman_mapping.json`). https://github.com/google-research/google-research/blob/master/goemotions/data/ekman_mapping.json
