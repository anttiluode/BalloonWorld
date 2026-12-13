# BalloonWorld: first run

40 test lives x 5 episodes x 60 s, identical worlds for every controller. A catch is being within 1.2 of the spot where the balloon comes out of a tree at the moment it comes out. Reversals are always announced by a wobble about a second before the tree; 10% of passes wobble too.

|Controller|Catch rate [95% CI over lives]|Pass|Stop|Reversal, episode 1|Reversal, episodes 4-5|Thinking share|Remembering share|Looked back after surprise|Learned the wobble|Reversals foreseen / false|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|reflex (motion predictor)|0.17 [0.16, 0.18]|0.02 (31/1264)|0.41 (128/315)|0.33 (28/84)|0.40 (90/223)|0.00|0.000|0.00|0.00|0 / 0|
|fixed schedule|0.42 [0.41, 0.44]|0.34 (426/1264)|0.67 (212/315)|0.29 (24/84)|0.57 (126/223)|0.16|0.033|0.28|1.00|258 / 77|
|uncertainty threshold|0.42 [0.41, 0.44]|0.33 (417/1264)|0.66 (207/315)|0.35 (29/84)|0.58 (130/223)|0.23|0.019|0.90|1.00|285 / 80|
|learned|0.42 [0.40, 0.44]|0.37 (471/1264)|0.79 (248/315)|0.32 (27/84)|0.33 (73/223)|0.12|0.000|0.00|0.00|0 / 0|
|geometric (ecg.json loop)|0.33 [0.31, 0.34]|0.32 (408/1264)|0.45 (141/315)|0.24 (20/84)|0.31 (69/223)|0.46|0.083|0.84|1.00|229 / 54|
|threshold, no memory|0.39 [0.37, 0.41]|0.35 (437/1264)|0.67 (210/315)|0.26 (22/84)|0.36 (81/223)|0.19|0.000|0.00|0.00|0 / 0|
|learned, no memory|0.38 [0.37, 0.40]|0.34 (433/1264)|0.67 (212/315)|0.24 (20/84)|0.33 (73/223)|0.28|0.000|0.00|0.00|0 / 0|
|geometric, no memory|0.36 [0.34, 0.37]|0.33 (416/1264)|0.51 (160/315)|0.31 (26/84)|0.33 (74/223)|0.31|0.048|0.77|0.00|0 / 0|
|geometric decisions replayed from another life|0.32 [0.30, 0.33]|0.30 (385/1264)|0.44 (140/315)|0.21 (18/84)|0.28 (62/223)|0.46|0.083|0.55|1.00|210 / 61|