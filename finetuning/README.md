# Fine-tuning a local LLM

Everything needed to adapt **Qwen3.5-4B** to aerodynamics. Run all commands from the repository root.

## Stages

1. **Continued pre-training** (`pretraining/`): train `Qwen/Qwen3.5-4B-Base` on aerodynamics reports, so that it learns the domain.
2. **Instruction tuning** (later): teach the resulting model to follow instructions.

## Continued pre-training

| Step | Status |
| :--- | :--- |
| 1. Collect NASA NTRS report texts (`harvest_ntrs.py`) | Ready |
| 2. Clean, filter by OCR quality and remove duplicates (`clean_corpus.py`) | Ready |
| 3. Hold out reports for evaluation (`split_corpus.py`) | Ready |
| 4. Tokenize and pack the training data (`prepare_data.py`) | Ready |
| 5. Build a domain evaluation and score the base model | Questions written; scoring to do |
| 6. Train on a GPU | To do |

### 1. Collect the data

```bash
# Metadata of all reports in the chosen subjects (10 minutes to over an hour, depending on how busy NTRS is)
uv run python -m finetuning.pretraining.harvest_ntrs metadata

# A random pilot sample, then everything that passes the filters
uv run python -m finetuning.pretraining.harvest_ntrs download --limit 300
uv run python -m finetuning.pretraining.harvest_ntrs download
```

`download` can be stopped and rerun: it skips reports that are already saved. A higher `--limit` extends the earlier sample.

The output goes to `finetuning/data/ntrs/`, which git ignores:

- `metadata.jsonl`: every report found
- `text/<id>.txt`: raw extracted text
- `manifest.jsonl`: the downloaded reports, with title, type, rights and size
- `download_params.json`: the filters and seed of the last run

### Data choices

The filters are constants at the top of `harvest_ntrs.py`.

- **Text instead of PDFs.** NTRS already provides extracted text for almost every report, at a small fraction of the PDF size. Some older scans have poor OCR, which step 2 must filter out.
- **Both category spellings.** NTRS files different reports under "X and Y" and "X And Y".
- **Relevance.** The subject categories are broad, so a report must also mention wing, airfoil or wind tunnel aerodynamics in its title or abstract (`RELEVANT_PATTERN`). To collect more, widen the pattern and rerun `download`.
- **Rights.** Only reports marked for public use are kept, and reports that NTRS flags as containing third-party material are dropped.
- **Held-out data.** The app's data, which its evaluation also uses, comes from Ohio State University (OSU) wind tunnel tests on the L303 airfoil (`data/merged_data_L303.csv`). Reports that name Ohio State in the title, abstract or author affiliations are not downloaded, and step 2 drops any report that mentions Ohio State or `OSU` in its full text.

### 2. Clean the data

```bash
uv run python -m finetuning.pretraining.clean_corpus
```

This takes about 5 minutes and writes to `finetuning/data/ntrs/clean/`:

- `corpus.jsonl`: one line per kept report, with `id`, `title` and `text`
- `rejected.jsonl`: every dropped report, with the reason and its quality measures
- `clean_report.json`: counts per reason and the thresholds used

Each report is cleaned, then checked. Cleaning removes:

- the markup some reports come with
- lines that are mostly numbers or symbols, such as tables and OCR noise
- short lines repeated on every page, such as running headers
- lines of fewer than 4 words, such as figure labels and scraps of jumbled scans

Scans with one word per line are rejoined first, and words hyphenated across lines are put back together.

A report is then dropped, for the first reason that applies, if it:

1. mentions Ohio State or `OSU` anywhere in its text, to keep the evaluation data out
2. has fewer than 2,000 characters left
3. has fewer than 60% ordinary words, which usually means a bad scan
4. has more than 15% single letters, as in letter-spaced scans such as "t h e"
5. is the same text as a report already kept, apart from case, spacing and punctuation

The thresholds were set by reading samples on both sides of them. They are constants at the top of `clean_corpus.py`.

### 3. Hold out reports for evaluation

```bash
uv run python -m finetuning.pretraining.split_corpus
```

This takes about 2 minutes. It picks 500 reports at random (seed 42) and keeps them out of training. Volumes and versions of one study share most of their text, so reports with the same first title words are held out together.

Related reports can also have different titles, such as a conference paper and its journal version, or a paper and the proceedings volume that contains it. So any training report that repeats at least 5% of a held-out report's text is excluded from training too. Repeats are found by comparing runs of 13 words. Runs that 3 or more training reports share, such as NASA's standard front matter, count as boilerplate. Excluding a report can turn such shared text into a copy, so the check repeats until it finds nothing new. Right now this excludes 100 training reports; before, 26 held-out reports had at least a fifth of their text in training.

It writes `clean/heldout.jsonl` and `clean/heldout_ids.json`, which lists the held-out IDs and, under `overlap`, the excluded training reports with the share of each held-out report they repeat. The corpus itself is not changed.

### 4. Tokenize and pack the training data

```bash
uv run --group finetuning python -m finetuning.pretraining.prepare_data
```

This takes about a minute. The first run downloads the `Qwen/Qwen3.5-4B-Base` tokenizer from Hugging Face. It:

1. leaves out the held-out reports and the training reports that repeat their text, and stops if any of these IDs is missing from the corpus
2. puts about 1% of the remaining reports, again in whole title groups, in a validation split for tracking the loss during training
3. tokenizes each report and ends it with the end-of-text token
4. joins the tokens of each split and cuts them into blocks of 2,048 tokens, dropping the last partial block

The output goes to `finetuning/data/ntrs/tokens/`:

- `train.bin`, `val.bin`: token IDs as unsigned 32-bit integers, one block after the other. Read them with `numpy.memmap(path, dtype="<u4").reshape(-1, 2048)`.
- `prepare_params.json`: tokenizer name and commit, block size, seed, counts per split and the validation report IDs

Current size: 8,185 training reports with 89.6M tokens (43,768 blocks), and 83 validation reports with 1.1M tokens (536 blocks).

Blocks cross report boundaries, as usual for pre-training; the end-of-text token marks where one report ends. The training step should shuffle the blocks.

Source: NASA STI Program, [NASA Technical Reports Server](https://ntrs.nasa.gov).
