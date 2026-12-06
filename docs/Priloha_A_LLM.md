# Príloha A – Použitie LLM a AI agentov

Táto príloha dokumentuje každé použitie veľkých jazykových modelov (LLM) a AI agentov v projekte *Bridging the Gap in Text-Based Emotion Detection*, ako to vyžaduje zadanie projektu. Pre každé použitie uvádzame nástroj alebo model, účel, použité prompty a relevantné výstupy, ako aj to, ako tím výstup overil.

Všetky výstupy AI sme považovali za návrhy: kód sme spúšťali a overovali na dátach, čísla vo výsledkoch pochádzajú zo skriptov v repozitári (nie z odpovedí modelov) a texty dokumentácie sme kontrolovali voči výsledkom.

> **Poznámka pre tím pred odovzdaním:** položky označené **[DOPLNIŤ]** musí doplniť člen tímu, ktorý nástroj používal (presný prompt a výstup, prípadne odkaz na zdieľanú konverzáciu). Nedokumentované použitie môže znížiť hodnotenie.

## Prehľad

| # | Nástroj / model | Kto | Účel | Etapa |
|---|---|---|---|---|
| A.1 | ChatGPT [DOPLNIŤ verziu] | [DOPLNIŤ] | rešerš literatúry, úprava textu dokumentácie 1. etapy | 1 |
| A.2 | GitHub Copilot [DOPLNIŤ model] | [DOPLNIŤ] | dopĺňanie kódu pri implementácii | 1, 2 |
| A.3 | Claude (claude.ai) | Myroslav Yatsenko | plán úlohy účastníka 3, kód baseline klasifikátorov, pomoc s Gitom | 1 |
| A.4 | [DOPLNIŤ nástroj] | Danil Sputai | výberová kontrola strojových prekladov a ich oprava (139 opráv) | 2 |
| A.5 | Claude Opus 5.5 (claude.ai) | Myroslav Yatsenko | doplnenie dokumentácie 2. etapy v slovenčine a štruktúra tejto prílohy | 2 |
| A.6 | [DOPLNIŤ] | Artem Polianetsky, Dmytro Varich | [DOPLNIŤ – napr. kód fine-tuningu, aplikácia Streamlit] | 1, 2 |

---

## A.1 ChatGPT – rešerš a úprava dokumentácie

- **Nástroj / model:** ChatGPT, [DOPLNIŤ model, napr. GPT-…]
- **Účel:** vyhľadanie a zhrnutie existujúcich prístupov k detekcii emócií (kapitola 3), jazyková úprava textu dokumentácie 1. etapy.
- **Prompty:**
  ```
  [DOPLNIŤ – presné znenie promptov]
  ```
- **Relevantné výstupy:** [DOPLNIŤ – stručne, čo model vrátil a čo sa prevzalo]
- **Overenie:** citované čísla a tvrdenia sme overili v pôvodných zdrojoch [3–17]; v texte dokumentácie je pri číslach uvedené, že platia len pre konkrétny experiment danej štúdie.

## A.2 GitHub Copilot – implementácia

- **Nástroj / model:** GitHub Copilot, [DOPLNIŤ model a IDE]
- **Účel:** automatické dopĺňanie kódu pri písaní skriptov.
- **Prompty:** [DOPLNIŤ – Copilot pracuje prevažne s inline návrhmi; uveďte, pre ktoré súbory sa používal, a prípadné prompty v Copilot Chat]
- **Relevantné výstupy:** [DOPLNIŤ]
- **Overenie:** kód je pokrytý testami (`artem_part/frozen_bert/test_encoder.py`, `test_finetune.py`) a výsledky sú vyhodnotené spoločnou funkciou `evaluation.py`.

## A.3 Claude – baseline klasifikátory (účastník 3)

- **Nástroj / model:** Claude (claude.ai), konverzácia „Задание для участника 3: модель эмоций“ (november 2026).
- **Účel:** vysvetlenie úlohy účastníka 3 z tímového plánu, návrh a kód baseline klasifikátorov (`myroslav_part/classifier.py`, `train.py`, `tune_thresholds.py`), pomoc s inštaláciou Pythonu a prácou s Gitom (vetvy, pull request).
- **Vstup:** tímový plán (`Emotion_Project_Team_Plan.docx`) a snímky obrazovky vetiev repozitára.
- **Úvodný prompt** (originál v ruštine):
  ```
  мы создаем модель для определения эмоций человека по-тексту .У меня задание для
  участника номер 3 ,вот файлы который мне передал прошлый участник .На скриншотах
  ветки проекта , если тебе что-то надо скинуть -попроси .А теперь я жду от тебя
  четко и ястно что мне делать для выполнения задания
  ```
  Preklad: *„Vytvárame model na určenie emócií človeka z textu. Mám úlohu účastníka č. 3, tu sú súbory, ktoré mi odovzdal predchádzajúci účastník. Na snímkach sú vetvy projektu; ak potrebuješ niečo poslať, povedz. Teraz od teba čakám jasne a zrozumiteľne, čo mám urobiť na splnenie úlohy.“*
- **Ďalšie prompty:** postupné otázky na klonovanie repozitára, inštaláciu Pythonu, spúšťanie skriptov a riešenie chýb Gitu; výstupy príkazov (`git branch -a`, README účastníka 2, výpis tréningu) sa vkladali do konverzácie.
- **Relevantné výstupy:**
  - plán úlohy po krokoch: kontrola vstupu (zhoda id medzi príznakmi a značkami), 5 binárnych logistických regresií s prahom 0,5 ako prvý výsledok, mriežka `C` × `class_weight` na dev, prahy 0,1–0,9 pre každú emóciu na dev, test nepoužívať na výber;
  - kód triedy `EmotionClassifier` (štandardizácia fitovaná len na train, 5 × `LogisticRegression`, prahy, uloženie cez `joblib`), skriptov `train.py` (mriežka, záznam behov do `runs_log.jsonl`) a `tune_thresholds.py`;
  - Claude sám upozornil na chybu vo svojom kóde (duplicitná hodnota `C=1.0` v mriežke) a opravil ju; upozornil tiež, že dev macro-F1 po ladení prahov (0,739) je optimistické, keďže dev má len 115 textov.
- **Overenie:** skripty spustil účastník 3 lokálne (Python 3.13.8, scikit-learn 1.9.1); výsledky (dev macro-F1 0,692 pre mean a 0,686 pre CLS pri C = 0,0003, balanced) sú zaznamenané v `myroslav_part/reports/runs_log.jsonl`. Kód skontrolovali ostatní členovia tímu v pull requeste.

## A.4 Oprava strojových prekladov

- **Nástroj / model:** [DOPLNIŤ]
- **Účel:** výberová kontrola prekladov OPUS-MT z nemčiny a španielčiny voči originálu a oprava zjavných chýb (vynechaný obsah, chybný význam).
- **Postup:** všetkých 8 896 dvojíc sa najprv preverilo automatickými heuristikami (prázdny výstup, pomer dĺžok, strata negácie, opakované znaky); dvojice označené heuristikami a náhodnú vzorku 25 dvojíc na jazyk porovnala s originálom AI (nie rodený hovoriaci) a navrhla opravy problematických prekladov.
- **Prompty:**
  ```
  [DOPLNIŤ – presné znenie promptu]
  ```
- **Relevantné výstupy:** 139 opravených prekladov, zaznamenaných v `daniil_part/reports/extended/translation_review/corrections.csv` (stĺpce: jazyk, originál, pôvodný preklad, nový preklad, dôvod, poznámka *„AI-assisted review; not a human gold translation“*). Príklad:

  | Originál (DE) | Pôvodný preklad OPUS-MT | Opravený preklad |
  |---|---|---|
  | „…hat das kind noch eine normale anzahl an armen und beinen“ | „…the child still has a normal number of poor and legs“ | „…the child still has a normal number of arms and legs“ |

- **Obmedzenia a overenie:** značky emócií sa pri oprave nepoužívali ani nemenili; preklady sa znovu negenerovali. Pôvodné súbory cache sú zálohované. Opravy nie sú ľudsky certifikovaným prekladom a neboli sémanticky skontrolované všetky dvojice (pozri kapitolu 12 dokumentácie).

## A.5 Claude – dokumentácia 2. etapy

- **Nástroj / model:** Claude Opus 5.5 (claude.ai, agentický režim s prístupom k nástrojom), 6. 12. 2026.
- **Účel:** doplnenie dokumentácie o 2. etapu a jej preklad do slovenčiny; návrh štruktúry tejto prílohy.
- **Vstup:** zadanie projektu (`Projektove_zadanie.pdf`), odkaz na repozitár a zoznam požadovaných zmien pripravený tímom.
- **Prompt** (originál v ruštine):
  ```
  https://github.com/Sputaiok1925/emotion-detection-semeval11.git
  к этому проекту надо доделать документацию , на словацком
  ```
  Preklad: *„K tomuto projektu treba dokončiť dokumentáciu, v slovenčine.“*
  K promptu bol priložený tímový zoznam úprav (v ruštine), napr.:
  ```
  Dataset Extension — перевод немецкого и испанского датасетов, проверка переводов,
  увеличение train с 2 755 до 11 640 примеров.
  BERT Fine-tuning — архитектура, разморозка 0, 4 и 12 слоёв, параметры обучения ...
  RoBERTa Experiments — проверка GoEmotions, сравнение способов объединения эмоций ...
  Experimental Results — общая таблица метрик всех методов, сравнение с baseline ...
  Appendix A — Use of LLMs and AI Agents ...
  ```
- **Ďalšie prompty v tej istej konverzácii:** „сделай текст в документации используя какие-то иследования более естевственным и человечным“ (*prepíš text o výskumoch prirodzenejšie*), požiadavka na prezentáciu projektu a tímový zoznam opráv (veľkosť RoBERTa vs. BERT, AI pri kontrole prekladov a návod na `corrections.csv`, porovnanie na 2 761 spoločných textoch s prahmi z dev, správanie aplikácie bez emócie nad prahom, príkazy po presune súborov, priezviská).
- **Čo agent urobil:** naklonoval repozitár, prečítal existujúcu dokumentáciu, README jednotlivých častí, kód a súbory s výsledkami (`metrics.json`, `summary.csv`, `classification_report.csv`, štatistiky dát, `runs_log.jsonl`), vyhľadal na webe bibliografické údaje nových zdrojov [18–27] a napísal `docs/Dokumentacia.md` a túto prílohu.
- **Relevantné výstupy:** súbory `docs/Dokumentacia.md` a `docs/Priloha_A_LLM.md`. Všetky čísla v tabuľkách sú prevzaté zo súborov s výsledkami v repozitári; agent navyše prepočítal metriky BERT modelov a baseline na 2 761 spoločných testovacích textoch z uložených `test_proba.npy` a prahov v `metrics.json` (kapitola 9) a vypočítal rozdiely voči baseline a percentá zo štatistík dát. Agent vytvoril aj prezentáciu projektu.
- **Overenie tímom:** [DOPLNIŤ – kto a ako skontroloval text, čísla a zdroje]

## A.6 Ďalšie použitie

[DOPLNIŤ – každý člen tímu uvedie ďalšie použitie LLM alebo AI agentov (napr. pri fine-tuningu BERT, skriptoch RoBERTa, aplikácii Streamlit, README súboroch) v rovnakom formáte: nástroj/model, účel, prompty, relevantné výstupy, overenie. Ak člen tímu AI nepoužil, uvedie to.]
