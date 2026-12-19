# Gates of version 0.3.0 (line-a) against version 0.2.0

Made by `uv run evaluate.py gate OLD NEW`. The rules and the verdict are in the change log of version 0.3.0. One run of each suite; the final suite was opened one time, for this release.

## development, voice 1

```
pass      linguistic WER Whisper                  margin 0.005  0.0245 -> 0.0246, +0.0001 [-0.0008, +0.0012]
pass      linguistic WER FastConformer            margin 0.005  0.0274 -> 0.0297, +0.0023 [+0.0011, +0.0036]
pass      linguistic PER phones                   margin 0.004  0.0070 -> 0.0070, -0.0000 [-0.0005, +0.0004]
pass      linguistic stop sounds wrong            margin 0.03  0.9500 -> 0.9555, +0.0055 [-0.0068, +0.0175]
pass      linguistic vowel doubtful               margin 0.004  0.0008 -> 0.0007, -0.0001 [-0.0002, +0.0001]
pass      linguistic vowel doubtful wav2vec2      margin 0.004  0.0019 -> 0.0020, +0.0001 [-0.0002, +0.0005]
pass      linguistic double doubtful              margin 0.004  0.0024 -> 0.0025, +0.0001 [-0.0001, +0.0003]
pass      linguistic contrast doubtful            margin 0.004  0.0026 -> 0.0027, +0.0000 [-0.0004, +0.0005]
pass      linguistic words lost FastConformer     margin 0.003  0.0022 -> 0.0024, +0.0002 [-0.0001, +0.0005]
pass      linguistic words repeated               margin 0.001  0.0000 -> 0.0000, +0.0000 [+0.0000, +0.0000]
pass      linguistic WER names                    margin 0.01  0.0382 -> 0.0391, +0.0009 [-0.0023, +0.0040]
pass      linguistic first word wrong             margin 0.02  0.0133 -> 0.0133, +0.0000 [-0.0100, +0.0100]
pass      linguistic last word wrong              margin 0.02  0.0500 -> 0.0567, +0.0067 [+0.0000, +0.0167]
pass      acoustic   HNR dB                       margin 0.5  9.9711 -> 9.9986, +0.0275 [+0.0155, +0.0396]
pass      acoustic   CPP dB                       margin 0.5  22.9558 -> 22.9517, -0.0041 [-0.0155, +0.0064]
pass      acoustic   low F0 at ends               margin 0.03  0.2159 -> 0.1577, -0.0582 [-0.0659, -0.0504]
pass      acoustic   last consonant dB            margin 1  -16.9623 -> -16.9147, +0.0475 [+0.0205, +0.0755]
pass      acoustic   pause floor dB               margin 3  47.3957 -> 47.2926, -0.1031 [-0.1383, -0.0678]
pass      acoustic   joint level step dB          margin 0.3  0.5290 -> 0.5338, +0.0047 [-0.0035, +0.0126]
pass      acoustic   raw peak dBFS                margin 0.3  0.8987 -> 1.0790, +0.1803 [+0.1363, +0.2232]
pass      prosody    pause share                  margin 0.02  0.1456 -> 0.1453, -0.0004 [-0.0005, -0.0002]
pass      prosody    same contour                 margin 0.05  0.3221 -> 0.2044, -0.1177 [-0.1282, -0.1074]
pass      prosody    pause CV                     margin 0.03  0.2056 -> 0.2045, -0.0011 [-0.0027, +0.0004]
pass      prosody    phrase range st              margin 0.5  7.6320 -> 7.2583, -0.3737 [-0.4630, -0.2845]
pass      prosody    pauses per minute            margin 1.5  20.6994 -> 20.6675, -0.0319 [-0.0600, -0.0087]
pass      timing     word starts within 40 ms     margin 0.01  0.9292 -> 0.9310, +0.0018 [+0.0005, +0.0031]
pass      quality    UTMOS                        margin 0.05  2.5828 -> 2.5486, -0.0342 [-0.0386, -0.0299]
pass      quality    DNSMOS SIG                   margin 0.05  3.5627 -> 3.5640, +0.0013 [-0.0017, +0.0043]
pass      kept       sounds per s                 margin 0.8  13.3944 -> 13.3884, -0.0060 [-0.0083, -0.0037]
pass      kept       F0 median Hz                 margin 6  120.1241 -> 120.2693, +0.1452 [+0.0589, +0.2327]
pass      kept       LUFS                         margin 1.5  -24.0429 -> -24.0387, +0.0042 [-0.0000, +0.0083]
pass      deployment parameters                   limit 5e+06  4,539,979.0
pass      deployment megabytes                    limit 25  21.4
pass      deployment times real time              limit 30  39.3
exit 0
```

## development, voice 0

```
pass      linguistic WER Whisper                  margin 0.005  0.0404 -> 0.0407, +0.0004 [-0.0007, +0.0017]
pass      linguistic WER FastConformer            margin 0.005  0.0449 -> 0.0455, +0.0006 [-0.0003, +0.0015]
pass      linguistic PER phones                   margin 0.004  0.0116 -> 0.0120, +0.0005 [+0.0000, +0.0009]
pass      linguistic stop sounds wrong            margin 0.03  0.9297 -> 0.9320, +0.0023 [-0.0061, +0.0105]
pass      linguistic vowel doubtful               margin 0.004  0.0006 -> 0.0005, -0.0001 [-0.0002, +0.0001]
pass      linguistic vowel doubtful wav2vec2      margin 0.004  0.0179 -> 0.0182, +0.0003 [+0.0000, +0.0006]
pass      linguistic double doubtful              margin 0.004  0.0041 -> 0.0039, -0.0002 [-0.0004, -0.0000]
pass      linguistic contrast doubtful            margin 0.004  0.0042 -> 0.0044, +0.0001 [-0.0002, +0.0005]
pass      linguistic words lost FastConformer     margin 0.003  0.0040 -> 0.0041, +0.0001 [+0.0000, +0.0003]
pass      linguistic words repeated               margin 0.001  0.0000 -> 0.0000, +0.0000 [+0.0000, +0.0000]
pass      linguistic WER names                    margin 0.01  0.0659 -> 0.0677, +0.0018 [+0.0000, +0.0037]
pass      linguistic first word wrong             margin 0.02  0.0067 -> 0.0067, +0.0000 [+0.0000, +0.0000]
pass      linguistic last word wrong              margin 0.02  0.0900 -> 0.0867, -0.0033 [-0.0167, +0.0067]
pass      acoustic   HNR dB                       margin 0.5  11.5350 -> 11.5317, -0.0033 [-0.0097, +0.0036]
pass      acoustic   CPP dB                       margin 0.5  22.7795 -> 22.7698, -0.0096 [-0.0192, -0.0006]
pass      acoustic   low F0 at ends               margin 0.03  0.0041 -> 0.0039, -0.0002 [-0.0009, +0.0004]
pass      acoustic   last consonant dB            margin 1  -16.5356 -> -16.5387, -0.0031 [-0.0091, +0.0026]
pass      acoustic   pause floor dB               margin 3  45.8096 -> 45.8056, -0.0041 [-0.0172, +0.0095]
pass      acoustic   joint level step dB          margin 0.3  1.3494 -> 1.3494, -0.0000 [-0.0016, +0.0016]
pass      acoustic   raw peak dBFS                margin 0.3  -5.3130 -> -5.3204, -0.0074 [-0.0161, +0.0014]
pass      prosody    pause share                  margin 0.02  0.1354 -> 0.1354, -0.0000 [-0.0001, +0.0001]
pass      prosody    same contour                 margin 0.05  0.1518 -> 0.1523, +0.0005 [-0.0024, +0.0039]
pass      prosody    pause CV                     margin 0.03  0.1856 -> 0.1853, -0.0003 [-0.0013, +0.0005]
pass      prosody    phrase range st              margin 0.5  6.1717 -> 6.1686, -0.0031 [-0.0242, +0.0181]
pass      prosody    pauses per minute            margin 1.5  24.8220 -> 24.8119, -0.0101 [-0.0302, +0.0000]
pass      timing     word starts within 40 ms     margin 0.01  0.9471 -> 0.9468, -0.0004 [-0.0013, +0.0005]
pass      quality    UTMOS                        margin 0.05  2.3489 -> 2.3490, +0.0001 [-0.0009, +0.0012]
pass      quality    DNSMOS SIG                   margin 0.05  3.4498 -> 3.4482, -0.0017 [-0.0034, -0.0000]
pass      kept       sounds per s                 margin 0.8  15.4354 -> 15.4353, -0.0001 [-0.0015, +0.0013]
pass      kept       F0 median Hz                 margin 6  111.3591 -> 111.3647, +0.0056 [-0.0051, +0.0160]
pass      kept       LUFS                         margin 1.5  -24.0537 -> -24.0542, -0.0004 [-0.0010, +0.0001]
pass      deployment parameters                   limit 5e+06  4,539,979.0
pass      deployment megabytes                    limit 25  21.4
pass      deployment times real time              limit 30  39.5
exit 0
```

## regression, voice 1

```
pass      linguistic WER Whisper                  margin 0.005  0.0247 -> 0.0251, +0.0004 [-0.0004, +0.0013]
pass      linguistic WER FastConformer            margin 0.005  0.0290 -> 0.0288, -0.0002 [-0.0009, +0.0005]
pass      linguistic PER phones                   margin 0.004  0.0075 -> 0.0075, -0.0000 [-0.0003, +0.0002]
pass      linguistic stop sounds wrong            margin 0.03  0.9577 -> 0.9594, +0.0017 [-0.0048, +0.0084]
pass      linguistic vowel doubtful               margin 0.004  0.0007 -> 0.0007, +0.0000 [-0.0001, +0.0001]
pass      linguistic vowel doubtful wav2vec2      margin 0.004  0.0022 -> 0.0022, -0.0000 [-0.0002, +0.0001]
pass      linguistic double doubtful              margin 0.004  0.0025 -> 0.0026, +0.0001 [-0.0001, +0.0002]
pass      linguistic contrast doubtful            margin 0.004  0.0031 -> 0.0032, +0.0001 [-0.0001, +0.0003]
pass      linguistic words lost FastConformer     margin 0.003  0.0027 -> 0.0026, -0.0000 [-0.0002, +0.0001]
pass      linguistic words repeated               margin 0.001  0.0000 -> 0.0000, +0.0000 [+0.0000, +0.0001]
pass      linguistic WER names                    margin 0.01  0.0379 -> 0.0377, -0.0003 [-0.0019, +0.0013]
pass      linguistic first word wrong             margin 0.02  0.0140 -> 0.0120, -0.0020 [-0.0070, +0.0030]
pass      linguistic last word wrong              margin 0.02  0.0580 -> 0.0540, -0.0040 [-0.0100, +0.0020]
pass      acoustic   HNR dB                       margin 0.5  9.9781 -> 10.0044, +0.0263 [+0.0195, +0.0331]
pass      acoustic   CPP dB                       margin 0.5  22.9689 -> 22.9655, -0.0034 [-0.0090, +0.0021]
pass      acoustic   low F0 at ends               margin 0.03  0.2208 -> 0.1650, -0.0558 [-0.0599, -0.0517]
pass      acoustic   last consonant dB            margin 1  -16.7674 -> -16.7272, +0.0401 [+0.0243, +0.0554]
pass      acoustic   pause floor dB               margin 3  47.4325 -> 47.3570, -0.0755 [-0.0949, -0.0556]
pass      acoustic   joint level step dB          margin 0.3  0.5372 -> 0.5455, +0.0083 [+0.0041, +0.0125]
pass      acoustic   raw peak dBFS                margin 0.3  0.9040 -> 1.0908, +0.1868 [+0.1627, +0.2107]
pass      prosody    pause share                  margin 0.02  0.1465 -> 0.1463, -0.0002 [-0.0003, -0.0001]
pass      prosody    same contour                 margin 0.05  0.3252 -> 0.2115, -0.1137 [-0.1197, -0.1079]
pass      prosody    pause CV                     margin 0.03  0.2032 -> 0.2043, +0.0011 [+0.0001, +0.0023]
pass      prosody    phrase range st              margin 0.5  7.6532 -> 7.3238, -0.3293 [-0.3793, -0.2784]
pass      prosody    pauses per minute            margin 1.5  20.7997 -> 20.8260, +0.0263 [+0.0072, +0.0481]
pass      timing     word starts within 40 ms     margin 0.01  0.9286 -> 0.9291, +0.0005 [-0.0002, +0.0013]
pass      quality    UTMOS                        margin 0.05  2.5869 -> 2.5502, -0.0366 [-0.0390, -0.0344]
pass      quality    DNSMOS SIG                   margin 0.05  3.5624 -> 3.5629, +0.0005 [-0.0013, +0.0023]
pass      kept       sounds per s                 margin 0.8  13.4198 -> 13.4160, -0.0038 [-0.0052, -0.0024]
pass      kept       F0 median Hz                 margin 6  120.0345 -> 120.2057, +0.1712 [+0.1227, +0.2186]
pass      kept       LUFS                         margin 1.5  -24.0349 -> -24.0315, +0.0035 [+0.0014, +0.0056]
pass      deployment parameters                   limit 5e+06  4,539,979.0
pass      deployment megabytes                    limit 25  21.4
pass      deployment times real time              limit 30  41.9
exit 0
```

## final, voice 1

```
pass      linguistic WER Whisper                  margin 0.005  0.0258 -> 0.0262, +0.0004 [-0.0001, +0.0010]
pass      linguistic WER FastConformer            margin 0.005  0.0298 -> 0.0304, +0.0007 [+0.0000, +0.0014]
pass      linguistic PER phones                   margin 0.004  0.0072 -> 0.0071, -0.0001 [-0.0003, +0.0001]
pass      linguistic stop sounds wrong            margin 0.03  0.9487 -> 0.9489, +0.0002 [-0.0066, +0.0069]
pass      linguistic vowel doubtful               margin 0.004  0.0007 -> 0.0007, +0.0000 [-0.0001, +0.0001]
pass      linguistic vowel doubtful wav2vec2      margin 0.004  0.0021 -> 0.0020, -0.0001 [-0.0002, +0.0001]
pass      linguistic double doubtful              margin 0.004  0.0027 -> 0.0027, +0.0000 [-0.0001, +0.0001]
pass      linguistic contrast doubtful            margin 0.004  0.0032 -> 0.0032, +0.0000 [-0.0002, +0.0002]
pass      linguistic words lost FastConformer     margin 0.003  0.0026 -> 0.0026, -0.0001 [-0.0002, +0.0001]
pass      linguistic words repeated               margin 0.001  0.0000 -> 0.0000, +0.0000 [+0.0000, +0.0000]
pass      linguistic WER names                    margin 0.01  0.0418 -> 0.0431, +0.0013 [-0.0003, +0.0031]
pass      linguistic first word wrong             margin 0.02  0.0090 -> 0.0100, +0.0010 [-0.0030, +0.0060]
pass      linguistic last word wrong              margin 0.02  0.0550 -> 0.0570, +0.0020 [-0.0030, +0.0070]
pass      acoustic   HNR dB                       margin 0.5  10.0002 -> 10.0293, +0.0291 [+0.0232, +0.0349]
pass      acoustic   CPP dB                       margin 0.5  22.9753 -> 22.9705, -0.0048 [-0.0109, +0.0014]
pass      acoustic   low F0 at ends               margin 0.03  0.2221 -> 0.1586, -0.0635 [-0.0676, -0.0595]
pass      acoustic   last consonant dB            margin 1  -16.7687 -> -16.7209, +0.0478 [+0.0324, +0.0632]
pass      acoustic   pause floor dB               margin 3  47.3733 -> 47.3057, -0.0676 [-0.0890, -0.0465]
pass      acoustic   joint level step dB          margin 0.3  0.5417 -> 0.5462, +0.0044 [+0.0000, +0.0086]
pass      acoustic   raw peak dBFS                margin 0.3  0.9055 -> 1.0853, +0.1798 [+0.1540, +0.2046]
pass      prosody    pause share                  margin 0.02  0.1431 -> 0.1428, -0.0003 [-0.0004, -0.0002]
pass      prosody    same contour                 margin 0.05  0.3243 -> 0.2072, -0.1171 [-0.1230, -0.1117]
pass      prosody    pause CV                     margin 0.03  0.2067 -> 0.2068, +0.0002 [-0.0008, +0.0012]
pass      prosody    phrase range st              margin 0.5  7.6283 -> 7.2875, -0.3409 [-0.3902, -0.2915]
pass      prosody    pauses per minute            margin 1.5  20.3998 -> 20.4036, +0.0038 [-0.0153, +0.0242]
pass      timing     word starts within 40 ms     margin 0.01  0.9266 -> 0.9271, +0.0005 [-0.0003, +0.0012]
pass      quality    UTMOS                        margin 0.05  2.5826 -> 2.5436, -0.0390 [-0.0413, -0.0366]
pass      quality    DNSMOS SIG                   margin 0.05  3.5619 -> 3.5631, +0.0011 [-0.0006, +0.0028]
pass      kept       sounds per s                 margin 0.8  13.4068 -> 13.4019, -0.0049 [-0.0063, -0.0035]
pass      kept       F0 median Hz                 margin 6  120.1598 -> 120.3526, +0.1928 [+0.1472, +0.2404]
pass      kept       LUFS                         margin 1.5  -24.0133 -> -24.0094, +0.0040 [+0.0016, +0.0063]
pass      deployment parameters                   limit 5e+06  4,539,979.0
pass      deployment megabytes                    limit 25  21.4
pass      deployment times real time              limit 30  41.6
exit 0
```
