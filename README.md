# KumoRFM-2: A Relational Foundation Model from Scratch in PyTorch

KumoRFM-2: Scaling Foundation Models for Relational Learning (Hudovernik et al., 2026), rebuilt as a tiny relational foundation model in PyTorch on CPU. The paper describes its architecture in words only, so this project states its own small design for each piece. Treat a database as a temporal graph: cut time-consistent subgraphs G^{<=t}[v] with a per-hop neighbour budget, compute labels with a query in the style of PREDICT COUNT(orders.*, 0, 30, days)=0, and build context examples by replaying history, with the entity's own lagged targets plus global context from the most recent snapshots, without leaking the future. Build the flattening baseline the paper argues against, column-wise aggregates in the spirit of deep feature synthesis fed to logistic regression, and the paper's adversarial database where the label is 1 only if two binary features co-occur in one child row: every column-wise model scores AUROC 0.5 on it. Then build the model: cell encoding with the context targets injected into the input tables, alternating attention across columns and across rows inside each table, foreign-key attention from a user to its events, cross-sample attention over the context examples, and column and class order shuffle ensembling. Pretrain it on freshly generated synthetic databases from random structural causal models, freeze it, and the final script compares it in context with the flattening baseline on unseen databases, with a context-size sweep, 0-hop against 1-hop subgraphs, link removal and the effect of lagged targets.

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** sample_subgraphs
- [x] **2.** count_query
- [x] **3.** select_context
- [x] **4.** dfs_features
- [x] **5.** flat_baseline
- [x] **6.** cooccurrence_database
- [x] **7.** CellEncoder
- [x] **8.** TableBlock
- [x] **9.** ForeignKeyAttention
- [x] **10.** CrossSampleAttention
- [x] **11.** TinyRFM
- [x] **12.** make_episode
- [x] **13.** pretrain
- [x] **14.** ensemble_predict

## Results

```
[1] One generated database: 160 users (4 columns), 4065 event rows (4 columns + the day), 120 days.
    Task: PREDICT COUNT(events.*, 0, 14, days)=0 FOR EACH users.user_id, predicted at day 106
    (paper's example: PREDICT COUNT(orders.*, 0, 30, days)=0 FOR EACH users.user_id).
    Context: 32 local examples (each prediction user's own lagged targets at days 92 and 78)
    and 32 global examples of random users at the two most recent snapshots; churn rate 0.25 in the context,
    0.25 among the 16 predictions. Every context label window closes by day 106: labels identical with the future deleted: True.
    Subgraphs G^(<=t)[v]: the user row and up to 6 most recent events per example; 0.95 of the slots filled; oldest age seen 97 days, none negative: True.
    (paper: two-hop subgraphs, num_neighbors=[32, 32], lag_timesteps=10, up to 10k context examples.)

[2] The paper's adversarial database: 300 twin pairs, label 1 iff A = B = 1 in some event row.
    25 column-wise features (DFS style) + logistic regression trained on 300 users, AUROC on the other 300: 0.500
    one row-level feature, max over rows of A * B: AUROC 1.000      (paper: 0.5 for column-wise encoders, 1.0 for KumoRFM-2)

[3] Pretraining TinyRFM (34,257 parameters) on freshly generated databases: 1200 AdamW steps of 8 episodes
    (half churn, half co-occurrence, class order swapped in half), 64 context + 16 prediction examples
    each, loss on the predictions.
    mean loss per 100 steps: 0.518  0.505  0.448  0.276  0.171  0.169  0.162  0.166  0.157  0.147  0.382  0.404
    185s. (paper: synthetic SCM data plus real databases, several stages; no sizes published.)

[4] Frozen model in context on 40 unseen databases per family (mean AUROC over databases):
      family            TinyRFM  4 shuffles  flattening
      churn               0.638       0.648       0.710
      cooc                0.773       0.769       0.500
    flattening: column-wise aggregates + logistic regression, trained on the same context examples.
    4 shuffles: column and class order shuffle ensembling (paper's SDK: num_estimators=4). Every setting below
    is evaluated on the same test databases and prediction users.
    (paper, RelBenchV1 binary tasks: KumoRFM-2 79.60 average AUROC, RDBLearn (DFS + TabPFN-2.5) 75.97;
     the co-occurrence example: 1.0 against 0.5.)

[5] Context size (mean AUROC; pretraining always used 64 context examples):
      churn  32: 0.637 / 0.724   64: 0.638 / 0.710   128: 0.632 / 0.735   (TinyRFM / flattening)
      cooc   8: 0.798 / 0.500   16: 0.791 / 0.500   64: 0.773 / 0.500   128: 0.804 / 0.500   (TinyRFM / flattening)
    churn at 32 is local context only (lagged targets); larger sizes add global examples.
    (paper: competitive from 1k context examples, keeps improving with more.)

[6] Subgraph depth: 0 hops reads the user table only, 1 hop adds the events (mean AUROC):
      churn  0 hops 0.519   1 hop 0.638
      cooc   0 hops 0.500   1 hop 0.773
    (paper, SALT: a sharp increase from 0 to 1 hop, saturating around 4 hops.)

[7] Link scarcity: each event row removed with probability r before the subgraphs are cut (mean AUROC):
      churn  r=0.00: 0.638 / 0.710   r=0.50: 0.637 / 0.702   r=0.75: 0.546 / 0.704   r=1.00: 0.525 / 0.739
      cooc   r=0.00: 0.773 / 0.500   r=0.50: 0.646 / 0.554   r=0.75: 0.572 / 0.535   r=1.00: 0.500 / 0.500
    (TinyRFM / flattening. Paper: strong up to 75% of edges removed; at 100% a single-table model.)

[8] Lagged targets on churn, 64 context examples either way: global context only 0.621, local lagged targets + global 0.638.

[9] What this small run does and does not reproduce:
    - Column-wise encoders score 0.5 on the co-occurrence database (0.500 exactly by construction, 0.500 on the test episodes): reproduced.
    - The relational model separates it in context (paper 1.0): 0.773, NOT reproduced.
    - On the temporal task the model at least matches the flattening baseline: 0.638 against 0.710, NOT reproduced.
    - 0 to 1 hop helps on both families: reproduced.
    - Removing 75% of links keeps most of the 1-hop advantage on churn: 0.546 against 0.638 with all links and 0.525 with none.
    - Shuffle ensembling: 0.638 to 0.648 on churn and 0.773 to 0.769 on co-occurrence; the paper claims lower variance, not a large gain. The class shuffle is only valid because pretraining
      swapped the class order of half the episodes (this project's choice; the paper does not say).
    - More context helps on churn: NOT reproduced; lagged targets help: reproduced.
    The test databases come from the same two generators as pretraining, which the paper's benchmarks do not;
    the model has 34 thousand parameters and saw a few thousand tasks, so its numbers show the mechanisms, not
    the paper's scale. Not attempted: real databases, multi-hop schemas, multi-class and regression tasks,
    hierarchical classification, fine-tuning. One pretraining seed. Another thread count or CPU changes the
    order of floating-point sums and with it the training path. Over four Modal runs of this script the
    model scored 0.75-0.78 on churn (0.77-0.80 with 4 shuffles; flattening 0.782) and 0.93-1.00 on co-occurrence.

[done in 202s, of which 185s pretraining]
```
