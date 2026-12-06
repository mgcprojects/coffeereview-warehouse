# Specialty Coffee Review Warehouse with a Fine-Tuned Tasting-Note Model

Mauricio Gonzalez

CS 7050 Data Warehouse and Mining, Section W01, Fall 2026

Instructor: Ferosh Jacob

Kennesaw State University

Specialty coffee is heavily influenced by the published score it's given by trusted sources, and these scores usually come with a description of their tasting notes, which usually aren't being added up. In this project I've developed a warehouse over the CoffeeReview.com archive, which comes with 7,041 published reviews from February 1997 to February 2023, so that the questions a roaster or a buyer would ask become queries. I've analyzed how far a written note carries the score.

## Results

The ETL cleans four free-text fields in a staging layer with hand-written rules, and 7,037 reviews load into a star schema with date, roaster, origin and roast-level dimensions. From these reviews, 6,361 gained both Agtron readings, which give the coffee's roast color, 5,354 a single-origin country and 4,821 a comparable USD price per 100 g, 1,073 of them converted from 16 other currencies at the review year's rate. The OLAP queries gave me an average score that rises from 79.91 in 1997 to 93.28 in 2022, with roast level being a greater factor in these scores than their origin. In contrast, Bisecting K-means on reviews going from 2017 to 2023 finds five flavor clusters that split on quality more than on roast.

I've used Naive Bayes for the text, which predicts the score band with a macro-F1 of 0.714 and misses the rating by 1.79 points, against 2.82 for always guessing the mean. After a QLoRA fine-tune of Qwen2.5-1.5B-Instruct, every measure of the score improves a lot, with a macro-F1 of 0.802 and a miss of 0.99 points, while the same model untuned does worse than Naive Bayes (Table 1).

| Arm | MAE (points) | Macro-F1 | Band accuracy |
|---|---|---|---|
| Mean-prediction baseline | 2.82 | 0.168 | 0.336 |
| Majority-band baseline | 3.32 | 0.199 | 0.426 |
| Naive Bayes | 1.79 | 0.714 | 0.714 |
| Zero-shot | 6.01 | 0.299 | 0.360 |
| Few-shot | 2.81 | 0.524 | 0.605 |
| QLoRA fine-tune | 0.99 | 0.802 | 0.798 |

*Table 1. The four arms and the two baselines on the 1,056 test reviews, all scored by the same code.*

When comparing the fine-tune's text-based predictions against the published grades, it showed no bias in how different countries' coffees are described. When comparing beans from the same year, roast level, and price range, Colombian coffees scored 0.47 points lower on average than other single-origin coffees.

## What's in This Repository

The three notebooks hold the project from start to finish with their outputs, and they're meant to be read in order. They import the project's own code from etl/, model/ and analysis/, so the code stays in one copy. Notebook 1 builds the coffee_dw database, notebook 2 loads the winning arm into it, and notebook 3 reads it.

| Notebook | What it does |
|---|---|
| FP_DM_1_warehouse | Profiles the raw file, loads staging, conforms the four dirty fields and builds the star schema. It then shows what the ETL recovered, runs the 13 OLAP queries, and runs the checks that tie the layers together |
| FP_DM_2_models | Sets the three score bands, scores the two baselines, shows how Naive Bayes was tuned and scores it on test. It then scores the three language-model arms from their prediction files along with what the GPU run cost, and loads the winning arm into the fact table |
| FP_DM_3_analysis | Clusters the 2017 to 2023 reviews with basic and bisecting K-means and drills down through the clusters. It then answers the Colombia sourcing questions, and reads the divergence of all four arms |

*Table 2. The three notebooks.*

| Folder | What it has |
|---|---|
| [notebooks/](notebooks/) | The three notebooks, already run and with their outputs |
| [etl/](etl/), [sql/](sql/) | The warehouse, with the profile of the raw file, the hand-written parsers for the four dirty fields, the exchange rates, the manual lookup list of roaster names, and the numbered SQL files for staging, conformed staging, the star schema and the 13 OLAP queries |
| [model/](model/) | The split, the baselines, Naive Bayes, the three language-model arms, the QLoRA training and the load back into the fact table. RUN-ON-GPU.md explains how I ran the arms that need a GPU |
| [analysis/](analysis/) | The clustering, the Colombia queries and the divergence analysis |
| [results/model/](results/model/) | The prediction files and run logs of every arm, including the ones from the GPU run that notebook 2 reads. Everything else under results/ is written by the notebooks when they run |
| [data/](data/) | The training, validation and test split. The raw archive is downloaded separately, as data/README.md explains |

*Table 3. The folders of this repository.*

## Running the Project

1. Download the archive into data/raw/reviews_feb_2023.csv, as data/README.md explains.
2. Install PostgreSQL 16 and start it, so that psql works from the terminal. The notebooks create the coffee_dw database if it's missing.
3. Set up Python and open the notebooks with the commands below.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt jupyterlab
.venv/bin/python -m ipykernel install --user --name cs7050-final-coffeereview --display-name "CS7050 Final Project (CoffeeReview)"
.venv/bin/jupyter lab
```

Once that's done, run notebooks 1, 2 and 3 in order, which takes about a minute in total.

The zero-shot, few-shot and QLoRA arms need a CUDA GPU and an environment of their own with the packages in model/requirements-gpu.txt, and the steps are in model/RUN-ON-GPU.md. Their predictions are already in results/model/, so notebooks 2 and 3 run without a GPU. I ran them on an RTX 2060 with 6 GB of graphics memory, which took about 47 GPU minutes.

## Data Source

The data comes from a CoffeeReview.com archive as scraped and published on [Kaggle](https://www.kaggle.com/datasets/patkle/coffeereviewcom-over-7000-ratings-and-reviews) by patkle, and the [web scraper](https://github.com/patkle/CoffeeReview-Scrapy-Project) used to collect it is publicly available. I've used it for coursework only.
