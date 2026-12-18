# Data

The project uses the **Metro Interstate Traffic Volume** dataset (UCI Machine Learning
Repository, ID 492; creator John Hogue, donated 2019-05-06; DOI 10.24432/C5X60B; licence CC BY 4.0):
<https://archive.ics.uci.edu/dataset/492/metro+interstate+traffic+volume>

Hourly westbound I-94 traffic volume recorded by MN DoT ATR station 301 (roughly midway
between Minneapolis and St Paul, MN; timestamps in local CST), combined with hourly weather and holiday labels.

The raw data is **not committed** to the repository. To download it:

```bash
python scripts/download_data.py      # or: scripts/run_all.py downloads it automatically
```

This fetches the official zip from
`https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip`
and writes `data/raw/Metro_Interstate_Traffic_Volume.csv`.

Manual alternative:

```bash
mkdir -p data/raw && cd data/raw
curl -L -o metro.zip "https://archive.ics.uci.edu/static/public/492/metro+interstate+traffic+volume.zip"
unzip metro.zip && gunzip Metro_Interstate_Traffic_Volume.csv.gz
sha256sum Metro_Interstate_Traffic_Volume.csv
# expected: 749c90d720360a4215bb15345526073c079ba4cc95e3fa558796d083f85fce9e
```

## Raw file facts (verified from the downloaded file)

| Property | Value |
|---|---|
| Rows x columns | 48,204 x 9 |
| Date range | 2012-10-02 09:00 to 2018-09-30 23:00 |
| Empty cells | none (`holiday` uses the string `None` for "no holiday") |
| Fully identical rows | 17 |
| Repeated timestamps | 7,629 (one row per weather condition in that hour; traffic identical) |
| Unique hourly timestamps | 40,575 |
| Hours missing from the 52,551-hour span | 11,976 (largest gap: Aug 2014 to Jun 2015) |
| Invalid readings | 10 rows with `temp = 0 K`, 1 row with `rain_1h = 9831.3 mm` |

See `src/data_loader.py` for how each issue is handled.
