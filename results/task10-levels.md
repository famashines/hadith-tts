# Task 10: the level of the last sound of voice 1 before a pause

Result: pass.

400 `b1` training texts (the values were tuned on them). Level of the last sound before a pause in dB against the speech of the clip, in four quarters;
each cell is a mean difference ± 95% interval over the places. All model audio has the tail of 44 dB. A place counts if the teacher and each model audio have a pause
of 4 frames or more there (not asked at the clip end) and 4 frames or more for the sound. The limits are in "Task 10" of the plan of version 0.2.

| Place | Last sound | Places | Compared | Quarter 1 | Quarter 2 | Quarter 3 | Quarter 4 | Result |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| end | all | 399 | voice 1, lift of voice 0, against teacher | -2.2 ± 0.5 | -2.4 ± 0.6 | -1.9 ± 0.7 | +2.9 ± 0.7 |  |
| end | all | 399 | voice 1, own lift, against teacher | -1.1 ± 0.5 | -0.2 ± 0.6 | -0.2 ± 0.7 | +3.2 ± 0.7 | pass |
| end | all | 399 | voice 1, own lift, against voice 0, shipped | -0.1 ± 0.5 | +0.1 ± 0.5 | -2.2 ± 0.5 | -3.8 ± 0.4 |  |
| end | ʔ b t θ d f k h q x ħ tˤ | 149 | voice 1, lift of voice 0, against teacher | -1.4 ± 0.8 | -0.2 ± 1.0 | +2.5 ± 1.0 | +7.4 ± 1.2 |  |
| end | ʔ b t θ d f k h q x ħ tˤ | 149 | voice 1, own lift, against teacher | -1.3 ± 0.8 | -0.3 ± 1.0 | +1.1 ± 1.0 | +4.0 ± 1.2 | pass |
| end | ʔ b t θ d f k h q x ħ tˤ | 149 | voice 1, own lift, against voice 0, shipped | +0.5 ± 1.0 | -0.3 ± 1.0 | -2.3 ± 0.9 | -4.9 ± 0.7 |  |
| end | n m | 84 | voice 1, lift of voice 0, against teacher | -3.7 ± 0.9 | -4.1 ± 0.9 | -5.1 ± 1.2 | +0.4 ± 1.1 |  |
| end | n m | 84 | voice 1, own lift, against teacher | -1.6 ± 0.9 | +0.8 ± 0.9 | -0.4 ± 1.3 | +3.9 ± 1.1 | pass |
| end | n m | 84 | voice 1, own lift, against voice 0, shipped | +0.1 ± 0.8 | +1.6 ± 0.8 | -1.8 ± 0.8 | -3.2 ± 0.7 |  |
| end | vowel | 81 | voice 1, lift of voice 0, against teacher | -1.1 ± 1.0 | -2.3 ± 1.2 | -3.6 ± 1.6 | -0.7 ± 1.2 |  |
| end | vowel | 81 | voice 1, own lift, against teacher | +0.1 ± 1.0 | -0.4 ± 1.2 | -1.8 ± 1.6 | +0.7 ± 1.2 | pass |
| end | vowel | 81 | voice 1, own lift, against voice 0, shipped | -2.0 ± 0.7 | -3.2 ± 0.7 | -5.5 ± 0.8 | -6.2 ± 0.7 |  |
| end | l r | 46 | voice 1, lift of voice 0, against teacher | -3.4 ± 1.7 | -5.8 ± 1.8 | -6.2 ± 2.0 | +2.0 ± 1.7 |  |
| end | l r | 46 | voice 1, own lift, against teacher | -1.5 ± 1.7 | -1.2 ± 1.8 | -1.8 ± 2.0 | +4.9 ± 1.7 | pass |
| end | l r | 46 | voice 1, own lift, against voice 0, shipped | +0.0 ± 1.8 | +1.2 ± 1.9 | -0.7 ± 1.6 | -1.0 ± 1.2 |  |
| end | other voiced | 27 | voice 1, lift of voice 0, against teacher | -4.5 ± 2.1 | -5.3 ± 2.4 | -5.7 ± 3.2 | -1.6 ± 3.6 |  |
| end | other voiced | 27 | voice 1, own lift, against teacher | -2.1 ± 2.2 | -0.6 ± 2.4 | -0.9 ± 3.2 | +1.6 ± 3.6 | reported |
| end | other voiced | 27 | voice 1, own lift, against voice 0, shipped | -3.1 ± 1.1 | +0.8 ± 1.0 | +1.3 ± 1.5 | -0.0 ± 1.1 |  |
| end | s ʃ sˤ | 12 | voice 1, lift of voice 0, against teacher | +1.0 ± 1.0 | +0.7 ± 1.2 | +3.5 ± 2.5 | +3.2 ± 2.7 |  |
| end | s ʃ sˤ | 12 | voice 1, own lift, against teacher | +1.0 ± 1.0 | +0.5 ± 1.3 | +3.4 ± 2.6 | +3.1 ± 2.8 | reported |
| end | s ʃ sˤ | 12 | voice 1, own lift, against voice 0, shipped | +9.6 ± 3.2 | +9.8 ± 3.7 | +5.3 ± 3.0 | +2.8 ± 2.4 |  |
| inside | all | 577 | voice 1, lift of voice 0, against teacher | -0.6 ± 0.4 | -1.2 ± 0.5 | -0.2 ± 0.7 | +1.4 ± 0.5 |  |
| inside | all | 577 | voice 1, own lift, against teacher | +0.0 ± 0.4 | -0.5 ± 0.5 | +0.2 ± 0.7 | +1.0 ± 0.4 | pass |
| inside | all | 577 | voice 1, own lift, against voice 0, shipped | +2.0 ± 0.4 | -4.0 ± 0.5 | -9.9 ± 0.6 | -6.7 ± 0.4 |  |
| inside | n m | 195 | voice 1, lift of voice 0, against teacher | -0.5 ± 0.5 | -2.4 ± 0.9 | -1.9 ± 1.0 | +0.6 ± 0.6 |  |
| inside | n m | 195 | voice 1, own lift, against teacher | +0.7 ± 0.5 | -0.6 ± 0.9 | -0.2 ± 1.0 | +1.7 ± 0.6 | pass |
| inside | n m | 195 | voice 1, own lift, against voice 0, shipped | +3.9 ± 0.5 | -4.3 ± 0.9 | -11.3 ± 0.6 | -7.3 ± 0.5 |  |
| inside | vowel | 182 | voice 1, lift of voice 0, against teacher | +0.2 ± 0.7 | +0.2 ± 0.9 | +0.9 ± 1.5 | +1.0 ± 1.0 |  |
| inside | vowel | 182 | voice 1, own lift, against teacher | +0.2 ± 0.7 | +0.2 ± 0.9 | +0.8 ± 1.5 | +1.0 ± 1.0 | pass |
| inside | vowel | 182 | voice 1, own lift, against voice 0, shipped | +0.4 ± 0.4 | -3.0 ± 0.8 | -9.8 ± 1.5 | -6.8 ± 1.1 |  |
| inside | ʔ b t θ d f k h q x ħ tˤ | 100 | voice 1, lift of voice 0, against teacher | -1.0 ± 1.1 | +0.4 ± 1.2 | +3.3 ± 1.1 | +6.3 ± 0.8 |  |
| inside | ʔ b t θ d f k h q x ħ tˤ | 100 | voice 1, own lift, against teacher | -0.8 ± 1.1 | -0.3 ± 1.2 | +0.9 ± 1.1 | +0.9 ± 0.8 | pass |
| inside | ʔ b t θ d f k h q x ħ tˤ | 100 | voice 1, own lift, against voice 0, shipped | +1.1 ± 1.6 | -4.7 ± 1.3 | -7.9 ± 0.9 | -6.9 ± 0.8 |  |
| inside | l r | 63 | voice 1, lift of voice 0, against teacher | -1.3 ± 1.5 | -2.7 ± 1.8 | -0.9 ± 1.7 | -0.7 ± 1.1 |  |
| inside | l r | 63 | voice 1, own lift, against teacher | -0.1 ± 1.5 | -1.1 ± 1.8 | +0.8 ± 1.7 | +0.3 ± 1.1 | pass |
| inside | l r | 63 | voice 1, own lift, against voice 0, shipped | +1.7 ± 1.1 | -7.2 ± 1.8 | -10.4 ± 1.6 | -6.0 ± 0.9 |  |
| inside | other voiced | 28 | voice 1, lift of voice 0, against teacher | -3.6 ± 1.1 | -6.7 ± 2.5 | -6.9 ± 3.0 | -2.4 ± 1.9 |  |
| inside | other voiced | 28 | voice 1, own lift, against teacher | -2.3 ± 1.2 | -4.8 ± 2.5 | -5.0 ± 3.0 | -1.3 ± 1.9 | reported |
| inside | other voiced | 28 | voice 1, own lift, against voice 0, shipped | -0.7 ± 1.4 | -3.6 ± 1.9 | -9.4 ± 1.5 | -4.9 ± 1.2 |  |
| inside | s ʃ sˤ | 9 | voice 1, lift of voice 0, against teacher | +0.6 ± 1.2 | +4.2 ± 2.3 | +2.7 ± 4.3 | -0.8 ± 3.9 |  |
| inside | s ʃ sˤ | 9 | voice 1, own lift, against teacher | +0.6 ± 1.3 | +4.1 ± 2.4 | +2.3 ± 4.6 | -0.8 ± 4.1 | reported |
| inside | s ʃ sˤ | 9 | voice 1, own lift, against voice 0, shipped | +10.9 ± 2.8 | +8.3 ± 3.0 | -2.8 ± 2.4 | -0.6 ± 2.7 |  |

Largest sample step in the 4 frames after the sound, share of the largest step of the clip, highest value: voice 1, lift of voice 0 6.8%, voice 1, own lift 6.2%, voice 0, shipped 6.4%.
