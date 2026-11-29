# Does financial news sentiment improve stock closing-price estimates?

This project compares two long short-term memory (LSTM) models for **Apple (AAPL), Amazon (AMZN), and Tesla (TSLA)**. Both see the previous three trading sessions’ closing prices. One also receives a daily sentiment score derived from financial news. The research question is whether that extra input helps estimate the target session’s closing price.

The largest improvement in the study report was for **Tesla**, where mean absolute error fell from **$8.67 to $5.42**. Amazon showed a much smaller change, and a separate saved Amazon run favored the price-only model.

## Experimental design

The two notebooks in the repository implement the Amazon comparison as follows.

| | Price-only LSTM | LSTM with news sentiment |
| --- | --- | --- |
| Price input | Three consecutive closing prices | Same three closing prices |
| News input | None | One VADER compound score for all news on the target date |
| Architecture | 64-unit LSTM → two 32-unit ReLU layers → one predicted close | Same price branch, with half the sentiment score added to each LSTM output feature before the dense layers |
| Training in the notebooks | Adam, learning rate 0.001, 100 epochs | Adam, learning rate 0.00012, 100 epochs |

The study used **1,258 trading sessions per stock**, from October 15, 2018 through October 13, 2023. Three-session windows yield **1,255 target closes per stock**. The study identifies Yahoo Finance as the price source. The repository contains the Amazon price file. The study archive also contains the Apple and Tesla price histories and their windowed inputs.

The news file contains **54,547 financial news records**. The sentiment notebook joins each headline to its description, groups the resulting text by publication date, and scores the combined text once per day with NLTK’s VADER analyzer. All three stocks use the same market-wide news signal. The study attributes the news data to [FIN111K](https://github.com/WilliamBeckhauser/FIN111K).

## Results reported in the study

MAE is the average absolute difference between the estimated and observed close. RMSE gives more weight to large misses. Both are expressed in US dollars per share. The percentage reduction uses the price-only MAE as its denominator.

| Stock | Price-only MAE | With news MAE | MAE reduction | Price-only RMSE | With news RMSE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Apple | $3.99 | $2.79 | 30.1% | $4.95 | $3.39 |
| Amazon | $1.95 | $1.88 | 3.6% | $2.54 | $2.48 |
| Tesla | $8.67 | $5.42 | 37.5% | $10.98 | $7.55 |

### A closer look at the Amazon run

The notebooks assign the first 1,004 targets to training, the next 125 to test (October 14, 2022–April 14, 2023), and the final 126 to validation (April 17–October 13, 2023). The saved test outputs and a simple benchmark calculated from the included CSV give the following comparison on those same 125 test dates.

| Amazon model | MAE | RMSE |
| --- | ---: | ---: |
| Price-only LSTM, saved output | $2.022 | $2.724 |
| Previous close carried forward | $2.039 | $2.753 |
| LSTM with news, saved output | $2.084 | $2.774 |

On this run, yesterday’s close came within **two cents of the price-only LSTM’s MAE** and outperformed the sentiment model. The study report and saved notebooks give different Amazon results. Two design choices matter when interpreting the comparison. The models use different learning rates, and the news is grouped by date without a market-close cutoff. A target day’s score can therefore include articles published after the close.

To reproduce the benchmark, run this cell after the chronological split in the price-only notebook.

```python
previous_close = X_test[:, -1, 0]
error = y_test - previous_close
print(f"MAE: ${np.abs(error).mean():.3f} | RMSE: ${np.sqrt((error ** 2).mean()):.3f}")
```

### What changes on a later test period?

The archived per-stock experiments reserve the **last 126 sessions** (April 17–October 13, 2023) for testing. On that period, the saved Tesla notebook reports MAE of **$8.00** for its price-only network and **$6.46** for its sentiment variant. Carrying forward Tesla’s previous close gives **$5.42** on the same dates. The sentiment variant improved on the other network in this run, while the simpler forecast had the lowest error. The networks also differ in capacity and training settings.

The archived Apple notebook needs a correction before its sentiment result can be reproduced. It computes a combined price-and-sentiment vector, then passes the price-only vector to the first dense layer. The Apple figures and table above document the original study.

## Predicted and observed closes

Blue is the model estimate and orange is the observed close. The Apple plots show both models underestimating the summer peak. The figures cover April–October 2023. The archived per-stock experiments use this period for testing, while the Amazon notebooks in the repository use it for validation.

| Stock | Price-only LSTM | LSTM with news sentiment |
| --- | --- | --- |
| Apple | ![Apple closing prices and price-only LSTM estimates](docs/results/aapl-price.png) | ![Apple closing prices and sentiment LSTM estimates](docs/results/aapl-sentiment.png) |
| Amazon | ![Amazon closing prices and price-only LSTM estimates](docs/results/amzn-price.png) | ![Amazon closing prices and sentiment LSTM estimates](docs/results/amzn-sentiment.png) |
| Tesla | ![Tesla closing prices and price-only LSTM estimates](docs/results/tsla-price.png) | ![Tesla closing prices and sentiment LSTM estimates](docs/results/tsla-sentiment.png) |

## Explore the notebooks

Start with [the price-only notebook](lstm.ipynb), which reads [the Amazon price history](Data/AMZN.csv) and writes `windowed_df.csv`. Then open [the sentiment notebook](LSTM+sentiment.ipynb), which combines those price windows with [the headlines and descriptions](Data/Data2.csv). Both notebooks include saved outputs.

To rerun locally, start Jupyter from the repository root in a Python environment with the following dependencies.

```shell
python -m pip install jupyterlab tensorflow pandas numpy matplotlib scikit-learn nltk
python -m nltk.downloader vader_lexicon
python -m jupyterlab
```

The committed notebooks rely on state from an earlier session. Make these small edits before using **Restart Kernel and Run All**.

1. In the price-only notebook, read `Data/AMZN.csv` and export with `windowed_df.to_csv("windowed_df.csv", index=False)`. This keeps the saved row index out of the price features.
2. In the sentiment notebook, add `import numpy as np`, read `Data/Data2.csv`, and replace the two date-conversion assignments with the following lines in their respective cells.

   ```python
   df["Publication Date"] = pd.to_datetime(df["Publication Date"], format="%d-%m-%Y")
   windowed_df["Target Date"] = pd.to_datetime(windowed_df["Target Date"], format="%Y-%m-%d")
   ```

3. Replace `astype(np.float)` with `astype(np.float32)`. Before splitting the sentiment array, replace the `np.expand_dims` line with `X_sentiment = X_sentiment.reshape(-1, 1, 1)` to match the model’s declared input shape.
