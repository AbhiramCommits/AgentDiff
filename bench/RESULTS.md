# agentdiff benchmark scoreboard

Written by `python -m agentdiff bench` from the files in `bench/results/`.

| corpus | config | reviews | precision | recall | F1 | bug located (any category) | false alarms per clean diff | mean latency | mean cost | failed calls |
|---|---|---|---|---|---|---|---|---|---|---|
| corpus | deepseek-flash@v1@high | 36 | 0.58 | 0.75 | 0.65 | 24 of 24 | 0.33 | 2.7 s | $0.00036 | 0 |
| corpus | deepseek-v4-pro@v1@high | 36 | 0.65 | 0.62 | 0.64 | 21 of 24 | 0.00 | 10.6 s | $0.00195 | 1 |
| corpus | deepseek-flash@v1@low | 36 | 0.56 | 0.62 | 0.59 | 21 of 24 | 0.08 | 2.1 s | $0.00025 | 0 |
| corpus_hard | deepseek-v4-pro@v1@high | 18 | 0.89 | 0.89 | 0.89 | 18 of 18 | 0.00 | 19.7 s | $0.00414 | 0 |
| corpus_hard | deepseek-flash@v1@high | 18 | 0.70 | 0.89 | 0.78 | 18 of 18 | 0.00 | 4.2 s | $0.00067 | 0 |
| corpus_hard | deepseek-flash@v1@low | 18 | 0.65 | 0.83 | 0.73 | 16 of 18 | 0.00 | 3.4 s | $0.00052 | 0 |

What the gate did with every finding:

| corpus | config | findings | no patch | did not apply | tests failed | coverage dropped | accepted | verified by a test |
|---|---|---|---|---|---|---|---|---|
| corpus | deepseek-flash@v1@high | 31 | 8 | 4 | 0 | 3 | 16 | 15 |
| corpus | deepseek-v4-pro@v1@high | 23 | 3 | 0 | 0 | 3 | 17 | 11 |
| corpus | deepseek-flash@v1@low | 27 | 8 | 0 | 1 | 3 | 15 | 14 |
| corpus_hard | deepseek-v4-pro@v1@high | 18 | 0 | 6 | 0 | 3 | 9 | 8 |
| corpus_hard | deepseek-flash@v1@high | 23 | 5 | 2 | 0 | 2 | 14 | 13 |
| corpus_hard | deepseek-flash@v1@low | 23 | 5 | 3 | 0 | 3 | 12 | 12 |
