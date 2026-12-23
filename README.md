# Clinical RAG

A patient's record can run to many pages. This project writes a short summary of it and answers questions about it, and for every statement it shows where in the record that statement comes from. You click the source, and the passage lights up.

It runs on your own computer. No patient text is sent to an online AI service.

**[Look at it in your browser](https://pg1910.github.io/clinical-rag/)**, there is nothing to install. The online version has the finished summaries of all 80 example patients. When you ask a question there, it finds the matching passages. The version you run yourself also writes the answer.

![The app: the patients on the left, the summary in the middle, and the record on the right with one passage marked.](screenshot.png)

## The idea

Language models write well, but they sometimes state things that are not true. In a medical record that is a real problem, because a wrong dose or the wrong side of the body looks just as convincing as the right one. So this project works in three steps:

1. **Find.** It searches the patient's record for the passages that matter, by the words they use and by their meaning. It only looks at this one patient.
2. **Write.** A language model gets those passages, and nothing else, and writes short statements. Each one has to name its source.
3. **Check.** Ordinary code, not another AI model, compares each statement with its source. Numbers, sides of the body, yes and no, and the names of drugs and diseases have to match. What doesn't match is taken out, and you can see what was removed and why.

This way of working is called retrieval-augmented generation, or RAG.

## How well does it work?

I tested it on 80 patient records. I used 28 of them to choose the settings, so only the other 52 count here.

**Finding the right passage.** 593 questions with a known answer:

| | Answer is in the first five passages |
| --- | --- |
| My first version of this project | 70% |
| Searching by words only | 87% |
| Searching by meaning only | 82% |
| **Both together, as used here** | **90%** |

**Writing summaries.** A separate model, which is not part of this project, judged whether the record supports each statement. Most of the gain comes from searching first and naming a source, and a smaller part from the check. The price is that a few more facts are left out:

| | Statements supported by the record | Key facts covered |
| --- | --- | --- |
| The same language model alone, without search or check | 77% | 71% |
| This project before the check | 97% | 74% |
| **This project** | **98%** | **68%** |

**Catching mistakes.** I planted mistakes in correct statements to see whether the check notices:

| Planted mistake | Caught |
| --- | --- |
| Wrong number, dose or date | 92% |
| Left and right swapped | 67% |
| Other sides swapped, such as upper and lower | 72% |
| Yes turned into no, or the other way round | 91% |
| A drug or finding the patient never had | 95% |

It also removes 11% of the statements that are true.

**Answering questions.** It answered 93% of the questions that the record can answer, and 53% got an answer that fully matches the reference. That comparison is strict: an answer with only part of the facts counts as wrong. When the record had no answer, it said so 78% of the time.

The Benchmark page of the app has the full tables, with the uncertainty of each number.

## Run it on your computer

You need [Python](https://www.python.org/downloads/) 3.10 or newer.

1. Download this repository (green **Code** button, then **Download ZIP**) and unzip it.
2. On Windows, double-click `start.bat`. On a Mac or Linux, run `sh start.sh` in the folder.

The first start installs what the app needs, which takes a few minutes. After that it opens in your browser at http://127.0.0.1:8000, with all the finished summaries.

To have new summaries and answers written, you also need the language model:

1. Install [Ollama](https://ollama.com), a free program that runs language models on your own computer.
2. Run `ollama pull gemma3:4b` once. It downloads about 3 GB.

Without it, the app still answers your questions, by quoting the closest sentences in the record. The first question takes longer, because the search model (about 130 MB) is downloaded then.

If you prefer to start it by hand:

```
pip install -r requirements.txt
python -m clinical_rag
```

If your graphics card has 4 GB, copy `.env.example` to `.env` and set `OLLAMA_NUM_GPU=99`. On my laptop that made it four times faster.

## What is in the folders

| Folder | What is in it |
| --- | --- |
| `clinical_rag/` | The search, the writing, the check and the app's server |
| `web/` | The page you see |
| `data/` | The 80 records and the finished summaries and answers |
| `benchmarks/` | The scripts that measure everything, and their results |
| `tests/` | Automatic checks |

To run the tests and repeat the measurements:

```
pip install -r requirements-dev.txt
python -m pytest
python -m benchmarks.retrieval
python -m benchmarks.checker
python -m benchmarks.generation write
python -m benchmarks.generation score
```

Only `generation write` needs Ollama. It takes about half an hour on my laptop.

To update the online version:

```
pip install ghp-import
python -m clinical_rag.export
ghp-import --no-jekyll --push site
```

## What it can't do

- The check compares words. It doesn't understand medicine, so a statement can pass and still be misleading.
- It is careful, so it also throws out some statements that are true but worded differently from the record.
- The reference summaries I compare with were written by GPT-4, not by a doctor.
- The records are published case reports. Everyday hospital notes are messier, and I haven't tested it on those.
- I found some mistakes in my code by reading summaries of the 52 test patients, so results on completely new patients may be a little lower.

## About the data

The records come from [Augmented Clinical Notes](https://huggingface.co/datasets/AGBonnet/augmented-clinical-notes) by EPFL (MIT licence). They are published case reports, not private hospital data. The conversations between doctor and patient in that dataset were generated by a computer.

The headings use the font Libre Baskerville (licence in `web/fonts`).

## Please note

This is a demonstration and not a medical device. Please don't use it to treat patients.
