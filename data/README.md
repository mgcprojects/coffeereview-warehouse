# The Data

The data comes from a CoffeeReview.com archive as scraped and published on Kaggle by patkle, which contains 7,041 reviews from February 1997 to February 2023. The raw archive isn't kept in this repository, but both the dataset and the web scraper used to collect it are publicly available.

- Dataset: https://www.kaggle.com/datasets/patkle/coffeereviewcom-over-7000-ratings-and-reviews
- Scraper: https://github.com/patkle/CoffeeReview-Scrapy-Project

The Kaggle page lists its license as "Other (specified in description)" and the description names no terms, so I've used it for coursework only and credited both.

To run the notebooks, download the archive from Kaggle, which needs a free account, and save its CSV file here as data/raw/reviews_feb_2023.csv.

The training, validation and test split that every model uses is in data/splits/split_v1.csv, with one row per review URL. It's split 70/15/15 by band with a fixed random seed of 42.
