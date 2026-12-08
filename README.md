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

---

Built on Deep-ML.
