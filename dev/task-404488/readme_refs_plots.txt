Synthetic-data plot and comparison with the reference (`solution/evidence/synthetic_plots.py`, full output in
`synthetic_plots.txt`): the pair-lag density (legs below 2 s, the reaction tail to 600 s), the supersession signature
(the share of potential reactions that survive their parent's liveness falls with the lag, because a later decision
on the parent's instrument has more time to arrive), and the reference on the hidden files.

```
2. Pair-lag density of the development trades / density of a homogeneous process of the same rate
   lag bin (s)      dataset_1  dataset_2  dataset_3
        0 - 0.01        65.7       42.4       64.5  ##################
     0.01 - 0.1         98.1       54.9       67.5  ####################
      0.1 - 0.5         66.9       50.9       71.9  ##################
      0.5 - 1           33.1       42.8       56.4  ###############
        1 - 2           14.3       29.1       21.0  ############
        2 - 5            6.5        7.4        7.5  ########
       10 - 20           2.7        3.2        3.1  ####
       60 - 120          1.4        1.5        1.4  #
      300 - 600          1.3        1.3        1.2  #

3. Supersession in development dataset_1 (generator labels): realised / potential reactions by lag
     lag (s)           realised  potential  surviving share
       0.05 - 0.5           895        913            0.981  #######################################
        0.5 - 2            2100       2319            0.905  ####################################
          5 - 10           2001       2637            0.759  ##############################
         20 - 40           1301       2209            0.589  ########################
         60 - 120           616       1402            0.439  ##################
        120 - 300           361       1222            0.295  ############
        300 - 600.05         89        586            0.152  ######

5. Reference (solution/estimate.py) against the truth on the shipped hidden files (laptop fits)
   file      rho true  rho est  max|dA|  q true / q est
   hidden_1  0.644     0.655    0.025    [0.349, 0.341, 0.309] / [0.359, 0.352, 0.318]
   hidden_2  0.636     0.604    0.033    [0.401, 0.338, 0.381] / [0.395, 0.314, 0.374]
   hidden_3  0.601     0.603    0.033    [0.276, 0.395, 0.301] / [0.292, 0.382, 0.297]
   hidden_4  0.631     0.645    0.035    [0.185, 0.295, 0.364] / [0.18, 0.33, 0.363]
   hidden_5  0.586     0.587    0.032    [0.398, 0.257, 0.316] / [0.408, 0.253, 0.31]
   hidden_6  0.700     0.724    0.027    [0.367, 0.432, 0.346] / [0.385, 0.42, 0.359]
```
