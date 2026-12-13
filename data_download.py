
from pybaseball import batting_stats_range

early_season = batting_stats_range("2026-03-25","2026-04-30")
rest_season = batting_stats_range("2026-05-01","2026-09-27")


early_season.to_csv("data/raw/2026_early_season.csv", index=False)
rest_season.to_csv("data/raw/2026_rest_season.csv", index=False)
