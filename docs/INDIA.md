# Indian history and religious traditions

Medium v8 is an English-language local experiment. Small continues to serve production. The new material is introductory and selective. It does not cover all periods, Indian religions, schools or local practices.

## What the model learned

| Area | Lessons | Try asking |
| --- | ---: | --- |
| Indian history | 16 | Who was Ashoka? What were his edicts? |
| Hinduism | 8 | What is bhakti? What is puja? |
| Buddhism | 8 | What are the Four Noble Truths? What is the path? |
| Jainism | 8 | Who was Mahavira? What did he teach? |
| Comparisons and shared terms | 4 | What are the Three Jewels? In Jainism? What about Buddhism? |

The [training material](../training/medium_india.py) contains 44 new openings and 44 details. It attributes beliefs to traditions and distinguishes religious accounts from historical events. The [context rules](../backend/app/india.py) handle selected references to the preceding topic, including a choice between Buddhist and Jain uses of the Three Jewels. The assistant should not rank religions. Support for Latin-script diacritics does not imply fluency in Hindi, Sanskrit or other Indian languages.

The decoder and topic vectors were trained from the pinned v4 base while replaying the previous material. The classifier includes the v7 prompts. The experiment used 24 epochs, 648 optimizer steps and a 48-token generation limit. The final export includes 180 topics, 432 vectors and 1,003 classifier examples. It does not store the training replies in a response table. The classifier and vector selection still limit what it can say.

## Evaluation

Version ac60dc5609480494 is the final local candidate. The [initial evaluation](results/india-first.json) scored 42/44 development prompts and 10/20 additional prompts. Both groups informed the next round of classifier examples. The [final dialogue evaluation](results/india-dialogues.json) scored 43/44 and 19/20 respectively, but only 10/20 on a separately reserved set. The remaining ten requests received clarifications, including questions about the aim of Quit India and the four Vedas.

All 44 opening and follow-up pairs and eight linked conversations matched their references. All 16 unsupported or ranking questions received clarifications. The [API evaluator](../training/india_eval.py) checks the response text, decoder source and reading link for supported prompts. These are authored English probes without independent scholarly grading.

The [regression report](results/india-regression.json) covers 1,003 training routes, 432 decoder targets, 18 earlier exact replies, 32 unsupported requests and six conversations. All of those checks passed. Earlier wording groups stayed at 36/40 and 17/18. The full backend suite passed 131 tests with one Mangum deprecation warning.

## Sources and scope

The lessons are original summaries. The reference field provides one relevant reading for each new topic, including its follow-up. These are curated links, not live searches or evidence of independent expert review.

- Archaeology and regional history draw on UNESCO's entries for [Dholavira](https://whc.unesco.org/en/list/1645/), [Chola temples](https://whc.unesco.org/en/list/250/) and [Hampi](https://whc.unesco.org/en/list/241/).
- Empire and government draw on the Metropolitan Museum's accounts of the [Mauryas](https://www.metmuseum.org/essays/mauryan-empire-ca-323-185-b-c) and [early Mughals](https://www.metmuseum.org/essays/the-art-of-the-mughals-before-1600), and the Panipat district's [first battle account](https://panipat.gov.in/first-battle/).
- Colonial rule, resistance and independence draw on the National Army Museum's accounts of [Company rule](https://www.nam.ac.uk/explore/armies-east-india-company), [1857](https://www.nam.ac.uk/explore/why-did-indian-mutiny-happen) and [Partition](https://www.nam.ac.uk/explore/independence-and-partition-1947), alongside the [Raj Ghat chronology](https://rajghat.gov.in/chronology) and an [Indian government overview](https://www.indiainla.gov.in/page/know-your-india/).
- Hindu traditions draw on Harvard's Pluralism Project readings on [the Vedas](https://pluralism.org/veda-scripture-and-authority), [the Bhagavad Gita](https://pluralism.org/bhagavad-gita), [bhakti](https://pluralism.org/bhakti-the-way-of-devotion), [dharma](https://pluralism.org/dharma-the-social-order) and [worship](https://pluralism.org/lamp-offerings-hindu-worship).
- Buddhist traditions draw on [Bodh Gaya](https://whc.unesco.org/en/list/1056/), [the Four Noble Truths](https://pluralism.org/four-noble-truths), [the Eightfold Path](https://pluralism.org/eightfold-noble-path), [nirvana](https://pluralism.org/nirvana) and [the Three Treasures](https://pluralism.org/the-three-treasures).
- Jain traditions draw on [Mahavira](https://pluralism.org/bhagavan-mahavira), [anekantavada](https://pluralism.org/anekantavada-the-relativity-of-views), [the vows](https://pluralism.org/mahavratas) and [an ethic for living](https://pluralism.org/an-ethic-for-living).

## Reproduction

Use the project environment and new output directories. The local trained export is in runs/medium-v8-final. Intermediate decoder weights are in runs/medium-v8-core.

~~~powershell
python -m training.medium_decoder --base runs/medium-v4 --out runs/repro-india-core --depth --india --epochs 24
python -m training.medium_export --base runs/repro-india-core --parent runs/medium-v4 --out runs/repro-india --compose
python -m training.india_eval runs/repro-india --out runs/india-dialogues.json
python -m training.medium_generation_eval runs/repro-india --parent runs/medium-v4 --out runs/india-regression.json
python -m pytest backend -q
~~~
