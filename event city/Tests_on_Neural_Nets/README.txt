Neural nets vs logistic regression (2026-11-10)
==============================================

Question: do MLPs or recurrent nets (GRU / LSTM) beat the logistic regression on our two candidate-ranking tasks?
Answer: no, not by enough to matter. The regression stays. The test was stopped before the final test-set step,
because the tuning results already answered the question. The script and raw results were deleted; only this
summary is kept.

Tasks (score every candidate in an article, the top one is the pick; metric = top-1 accuracy per article)
  address      which address candidate is the event location (pipeline s7). 224 articles in tuning.
               1 article = 0.0045.
  event city   which city candidate is the event city (pipeline s5). 125 articles in tuning. 1 article = 0.008.

Models
  lr    logistic regression on the pipeline's own features (TF-IDF + numeric), C tuned.
  mlp   feed-forward net (torch) on the same features; depth, width, dropout, learning rate, weight decay,
        epochs, batch size tuned.
  rnn   GRU or LSTM over the words around the candidate (candidate marked <c> </c>, learned embeddings),
        plus the numeric features; layers, hidden size, bidirectional, embedding size, pooling, window,
        dropout, learning rate, epochs tuned.
  Class-balanced loss, AdamW, CPU, 1 thread per run. Tuning = 5-fold cross-validation, mean of 2 seeds.
  Steps: random search (lr 5, mlp 80, rnn 20-40 configs), then a depth x width grid around the best config.

Results: random search (tuning top-1)
                    lr      best mlp   median mlp   best rnn   median rnn
  address        0.929      0.929        0.893       0.895       0.811
  event city     0.848      0.856        0.828       0.860       0.828

Depth x width grid, address (MLP, other settings from the best search config)
                  16      64     256    1024 hidden units
  1 layer      0.895   0.929   0.924   0.913
  2 layers     0.908   0.922   0.922   0.895
  3 layers     0.886   0.935   0.911   0.895
  4 layers     0.833   0.933   0.902      -   (not run)

Depth x width grid, event city (MLP)
                  16      64     256    1024
  1 layer      0.836   0.840   0.836   0.812
  2 layers     0.840   0.832   0.828   0.844
  3 layers     0.840   0.820   0.836   0.832
  4 layers     0.836   0.844   0.836   0.824

Layers x hidden grid, event city (bidirectional GRU)
                  16      64     128
  1 layer      0.832   0.860   0.856
  2 layers     0.824   0.864   0.856
  3 layers     0.848   0.860      -   (not run)

Speed (fit on the tuning folds / scoring)
  lr 0.1-0.3 s; mlp 3-5 s at width 64, 30-120 s at width 1024; gru 8-40 s. Scoring is about 0.1-0.3 ms per
  candidate for all of them, so speed in the pipeline is not the issue; training time and seed noise are.

Conclusions
  - Address: the regression (0.929) is matched by the MLP (best 0.935 = +1.3 articles of 224, within noise).
    Recurrent nets are worse (best 0.895). BERTino remains the better upgrade here (s7 default since 2026-11-09).
  - Event city: a GRU with 64 hidden units gains about 1.5 points (0.864 vs 0.848 = 2 articles of 125).
    Too small and too noisy to justify replacing the regression. MLPs do not beat it.
  - Width matters more than depth: 64 units is best; 16 underfits, 1024 overfits. Deeper does not help.
  - With ~1,000 labelled candidates the hand-made numeric features carry most of the signal; more labels, or a
    pretrained encoder (as with BERTino), are the way to gain accuracy, not a bigger net trained from scratch.
  - Not done: final test-set numbers with 3 seeds, GRU vs LSTM, without the numeric features.
