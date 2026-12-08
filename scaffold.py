"""
KumoRFM-2: A Relational Foundation Model from Scratch in PyTorch scaffold.

Run this with: python scaffold.py
Uses functions defined in model.py.
"""

from model import *  # noqa: F401, F403 (pulls in your solution functions)

"""A tiny relational foundation model from scratch (Hudovernik et al., 2026, "KumoRFM-2: Scaling Foundation
Models for Relational Learning"), on CPU.

Story: generate small two-table databases (users and their events) from random structural causal models; cut
time-consistent subgraphs, compute churn labels with a count query and build context examples by replaying history;
show that column-wise flattening scores AUROC 0.5 on the paper's co-occurrence database; pretrain TinyRFM (target
injection, alternating column and row attention, foreign-key attention, cross-sample attention) on freshly generated
databases; freeze it and compare it in context with the flattening baseline on unseen databases, with shuffle
ensembling, a context-size sweep, 0 against 1 hop, link removal and lagged targets. The paper's model is pretrained
at scale and tested on real benchmarks; ours is 34 thousand parameters and a few minutes of CPU, so the closing note
says what carried over.
"""
import math
import time
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F


N_PARENT_COLS, N_EVENT_COLS = 4, 4      # columns of the user table and of the event table
N_DAYS, HORIZON, BUDGET = 120, 14, 6     # days in a database, label window in days, events kept per subgraph


def scm_database(n_users, n_days=N_DAYS, generator=None):
    """A random two-table database from a small structural causal model (SCM): a user table and an event table.

    Each user has a hidden cause z (3 numbers). The user's 4 columns are a noisy random function of z. The user's
    chance of an event on each day is exp(base + level(z) + trend(z) * (day / n_days - 0.5)), capped at 1, so some
    users grow more active over time and some fade out; at most one event per user per day. Each event row has 4
    columns, 2 continuous and 2 binary, that are noisy random functions of its user's z, in a random column order.
    The weights of every function are drawn afresh for each database, so every database poses a new task.

    Returns a dict: "user_x" float (n_users, 4); "ev_user" long (n_events,), the foreign key of each event row;
    "ev_time" long (n_events,), its day in 0 .. n_days - 1; "ev_x" float (n_events, 4); "n_days". Event rows are
    sorted by user, then by day."""
    g = generator
    m = 3
    z = torch.randn(n_users, m, generator=g)
    user_x = torch.tanh(z @ torch.randn(m, N_PARENT_COLS, generator=g)
                        + 0.5 * torch.randn(n_users, N_PARENT_COLS, generator=g))
    log_base = math.log(0.04) + math.log(8.0) * float(torch.rand(1, generator=g))
    level = z @ (0.6 * torch.randn(m, generator=g))
    trend = z @ (1.5 * torch.randn(m, generator=g))
    day = torch.arange(n_days) / n_days - 0.5
    rate = torch.exp(log_base + level[:, None] + trend[:, None] * day)
    hit = torch.rand(n_users, n_days, generator=g) < rate.clamp(max=1.0)
    ev_user, ev_time = hit.nonzero(as_tuple=True)
    h = (z[ev_user] @ torch.randn(m, N_EVENT_COLS, generator=g)
         + 0.7 * torch.randn(len(ev_user), N_EVENT_COLS, generator=g))
    ev_x = torch.cat([torch.tanh(h[:, :2]), (h[:, 2:] > 0).float()], 1)
    ev_x = ev_x[:, torch.randperm(N_EVENT_COLS, generator=g)]
    return {"user_x": user_x, "ev_user": ev_user, "ev_time": ev_time, "ev_x": ev_x, "n_days": n_days}


def auroc(scores, labels):
    """Area under the ROC curve: the probability that a random positive example scores above a random negative
    one, ties counting one half (the Mann-Whitney statistic with average ranks). nan if a class is missing."""
    s = torch.as_tensor(scores, dtype=torch.float64).flatten()
    pos = torch.as_tensor(labels).flatten() > 0.5
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    _, inverse, counts = torch.unique(s, return_inverse=True, return_counts=True)
    ends = counts.cumsum(0).double()
    ranks = (ends - (counts.double() - 1) / 2)[inverse]
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def stack_episodes(episodes):
    """Stack a list of episodes (tuples of tensors of equal shapes) into one tuple of batched tensors."""
    return tuple(torch.stack(parts) for parts in zip(*episodes))


PRETRAIN_STEPS, BATCH, LR = 1200, 8, 2e-3
N_CTX, N_PRED = 64, 16          # context and prediction examples per episode, in pretraining and testing
N_TEST = 40                     # unseen test databases per setting
TEST_SEED = 20260414            # test databases come from seeds the pretraining stream never uses


def nanmean(values):
    kept = [v for v in values if v == v]
    return sum(kept) / len(kept) if kept else float("nan")


def evaluate(model, family, n_test=N_TEST, n_ctx=N_CTX, n_pred=N_PRED, seed=TEST_SEED, drop_links=0.0, lag_steps=2,
             n_estimators=1, hops=1, baseline=True):
    """Mean AUROC over n_test unseen episodes of the frozen model in context and, on the same episodes, of the
    flattening baseline (column-wise aggregates + logistic regression trained on the context examples)."""
    shuffle_gen = torch.Generator().manual_seed(seed + 1)
    ours, flat = [], []
    for i in range(n_test):
        # one generator per test database, so every setting is compared on the same databases and prediction users
        data_gen = torch.Generator().manual_seed(seed + 1000 * i)
        episode = make_episode(family, n_ctx, n_pred, data_gen, drop_links=drop_links, lag_steps=lag_steps)
        parent, child, mask, y, ctx = episode
        ours.append(auroc(ensemble_predict(model, episode, n_estimators, shuffle_gen, hops=hops), y[~ctx]))
        if baseline:
            X = dfs_features(parent, child, mask)
            flat.append(auroc(flat_baseline(X[ctx], y[ctx], X[~ctx]), y[~ctx]))
    return nanmean(ours), (nanmean(flat) if baseline else None)


def main():
    # 4 threads was the fastest setting measured for this small model (1 thread took 1.4x as long).
    torch.set_num_threads(4)
    t0 = time.time()
    torch.manual_seed(0)

    # ---- 1. a database as a temporal graph ----
    g = torch.Generator().manual_seed(1)
    db = scm_database(160, generator=g)
    now = N_DAYS - HORIZON
    n_ev = len(db["ev_user"])
    print(f"[1] One generated database: 160 users (4 columns), {n_ev} event rows (4 columns + the day), {N_DAYS} days.")
    print(f"    Task: PREDICT COUNT(events.*, 0, {HORIZON}, days)=0 FOR EACH users.user_id, predicted at day {now}")
    print(f"    (paper's example: PREDICT COUNT(orders.*, 0, 30, days)=0 FOR EACH users.user_id).")
    pred = torch.randperm(160, generator=g)[:N_PRED]
    users, anchors = select_context(pred, now, HORIZON, 2, N_CTX - 2 * N_PRED, 160, generator=g)
    y_full = count_query(db, users, anchors, 0, HORIZON)
    before = db["ev_time"] <= now
    cut = dict(db, ev_user=db["ev_user"][before], ev_time=db["ev_time"][before], ev_x=db["ev_x"][before])
    y_cut = count_query(cut, users, anchors, 0, HORIZON)
    y_pred = count_query(db, pred, torch.full((N_PRED,), now), 0, HORIZON)
    print(f"    Context: {2 * N_PRED} local examples (each prediction user's own lagged targets at days {now - HORIZON} and"
          f" {now - 2 * HORIZON})")
    print(f"    and {N_CTX - 2 * N_PRED} global examples of random users at the two most recent snapshots;"
          f" churn rate {float(y_full.mean()):.2f} in the context,")
    print(f"    {float(y_pred.mean()):.2f} among the {N_PRED} predictions. Every context label window closes by day {now}:"
          f" labels identical with the future deleted: {torch.equal(y_full, y_cut)}.")
    parent, child, mask = sample_subgraphs(db, torch.cat([users, pred]), torch.cat([anchors, torch.full((N_PRED,), now)]),
                                           BUDGET)
    print(f"    Subgraphs G^(<=t)[v]: the user row and up to {BUDGET} most recent events per example; {float(mask.float().mean()):.2f}"
          f" of the slots filled; oldest age seen {int(child[..., -1].max())} days, none negative:"
          f" {bool((child[..., -1][mask] >= 0).all())}.")
    print("    (paper: two-hop subgraphs, num_neighbors=[32, 32], lag_timesteps=10, up to 10k context examples.)")

    # ---- 2. the expressivity gap ----
    db2, y2 = cooccurrence_database(300, generator=torch.Generator().manual_seed(2))
    users2 = torch.arange(600)
    p2, c2, m2 = sample_subgraphs(db2, users2, torch.full((600,), N_DAYS), BUDGET)
    X2 = dfs_features(p2, c2, m2)
    half = users2 < 300
    flat = auroc(flat_baseline(X2[half], y2[half], X2[~half]), y2[~half])
    row = auroc((c2[..., db2["a_col"]] * c2[..., db2["b_col"]]).amax(1)[~half], y2[~half])
    print(f"\n[2] The paper's adversarial database: 300 twin pairs, label 1 iff A = B = 1 in some event row.")
    print(f"    {X2.shape[1]} column-wise features (DFS style) + logistic regression trained on 300 users, AUROC on the other"
          f" 300: {flat:.3f}")
    print(f"    one row-level feature, max over rows of A * B: AUROC {row:.3f}      (paper: 0.5 for column-wise encoders, 1.0"
          " for KumoRFM-2)")

    # ---- 3. pretraining ----
    model = TinyRFM()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n[3] Pretraining TinyRFM ({n_params:,} parameters) on freshly generated databases: {PRETRAIN_STEPS} AdamW steps of"
          f" {BATCH} episodes")
    print(f"    (half churn, half co-occurrence, class order swapped in half), {N_CTX} context + {N_PRED} prediction examples")
    print("    each, loss on the predictions.")
    t1 = time.time()
    losses = pretrain(model, PRETRAIN_STEPS, BATCH, LR, N_CTX, N_PRED, generator=torch.Generator().manual_seed(3))
    t_train = time.time() - t1
    marks = list(range(0, PRETRAIN_STEPS, 100))
    print("    mean loss per 100 steps: " + "  ".join(f"{nanmean(losses[i:i + 100]):.3f}" for i in marks))
    print(f"    {t_train:.0f}s. (paper: synthetic SCM data plus real databases, several stages; no sizes published.)")

    # ---- 4. frozen, in context, on unseen databases ----
    print(f"\n[4] Frozen model in context on {N_TEST} unseen databases per family (mean AUROC over databases):")
    print(f"      {'family':16s} {'TinyRFM':>8s} {'4 shuffles':>11s} {'flattening':>11s}")
    main_rows = {}
    for family in ("churn", "cooc"):
        one, flat_score = evaluate(model, family)
        four, _ = evaluate(model, family, n_estimators=4, baseline=False)
        main_rows[family] = (one, four, flat_score)
        print(f"      {family:16s} {one:8.3f} {four:11.3f} {flat_score:11.3f}")
    print("    flattening: column-wise aggregates + logistic regression, trained on the same context examples.")
    print("    4 shuffles: column and class order shuffle ensembling (paper's SDK: num_estimators=4). Every setting below")
    print("    is evaluated on the same test databases and prediction users.")
    print("    (paper, RelBenchV1 binary tasks: KumoRFM-2 79.60 average AUROC, RDBLearn (DFS + TabPFN-2.5) 75.97;")
    print("     the co-occurrence example: 1.0 against 0.5.)")

    # ---- 5. context size ----
    print("\n[5] Context size (mean AUROC; pretraining always used 64 context examples):")
    sweep = {"churn": (32, 64, 128), "cooc": (8, 16, 64, 128)}
    sizes = {}
    for family, ns in sweep.items():
        cells = []
        for n in ns:
            ours, flat_score = evaluate(model, family, n_ctx=n)
            sizes[family, n] = ours
            cells.append(f"{n}: {ours:.3f} / {flat_score:.3f}")
        print(f"      {family:6s} " + "   ".join(cells) + "   (TinyRFM / flattening)")
    print("    churn at 32 is local context only (lagged targets); larger sizes add global examples.")
    print("    (paper: competitive from 1k context examples, keeps improving with more.)")

    # ---- 6. hops ----
    print("\n[6] Subgraph depth: 0 hops reads the user table only, 1 hop adds the events (mean AUROC):")
    hop = {}
    for family in ("churn", "cooc"):
        h0, _ = evaluate(model, family, hops=0, baseline=False)
        h1 = main_rows[family][0]
        hop[family] = (h0, h1)
        print(f"      {family:6s} 0 hops {h0:.3f}   1 hop {h1:.3f}")
    print("    (paper, SALT: a sharp increase from 0 to 1 hop, saturating around 4 hops.)")

    # ---- 7. link removal ----
    print("\n[7] Link scarcity: each event row removed with probability r before the subgraphs are cut (mean AUROC):")
    links = {}
    for family in ("churn", "cooc"):
        cells = []
        for r in (0.0, 0.5, 0.75, 1.0):
            ours, flat_score = evaluate(model, family, drop_links=r)
            links[family, r] = ours
            cells.append(f"r={r:.2f}: {ours:.3f} / {flat_score:.3f}")
        print(f"      {family:6s} " + "   ".join(cells))
    print("    (TinyRFM / flattening. Paper: strong up to 75% of edges removed; at 100% a single-table model.)")

    # ---- 8. lagged targets ----
    lag0, _ = evaluate(model, "churn", lag_steps=0, baseline=False)
    lag2 = main_rows["churn"][0]
    print(f"\n[8] Lagged targets on churn, {N_CTX} context examples either way: global context only {lag0:.3f},"
          f" local lagged targets + global {lag2:.3f}.")

    # ---- 9. what carried over ----
    yn = lambda cond: "reproduced" if cond else "NOT reproduced"
    print("\n[9] What this small run does and does not reproduce:")
    one_c, four_c, flat_c = main_rows["cooc"]
    print(f"    - Column-wise encoders score 0.5 on the co-occurrence database ({flat:.3f} exactly by construction, {flat_c:.3f}"
          f" on the test episodes): {yn(abs(flat - 0.5) < 1e-6)}.")
    print(f"    - The relational model separates it in context (paper 1.0): {one_c:.3f}, {yn(one_c > 0.95)}.")
    one_h, four_h, flat_h = main_rows["churn"]
    print(f"    - On the temporal task the model at least matches the flattening baseline: {one_h:.3f} against {flat_h:.3f},"
          f" {yn(one_h >= flat_h - 0.01)}.")
    print(f"    - 0 to 1 hop helps on both families: {yn(hop['churn'][1] > hop['churn'][0] and hop['cooc'][1] > hop['cooc'][0])}.")
    print(f"    - Removing 75% of links keeps most of the 1-hop advantage on churn: {links['churn', 0.75]:.3f} against"
          f" {links['churn', 0.0]:.3f} with all links and {links['churn', 1.0]:.3f} with none.")
    print(f"    - Shuffle ensembling: {one_h:.3f} to {four_h:.3f} on churn and {one_c:.3f} to {four_c:.3f} on co-occurrence;"
          " the paper claims lower variance, not a large gain. The class shuffle is only valid because pretraining")
    print("      swapped the class order of half the episodes (this project's choice; the paper does not say).")
    print(f"    - More context helps on churn: {yn(sizes['churn', 128] > sizes['churn', 32])}; lagged targets help:"
          f" {yn(lag2 > lag0)}.")
    print("    The test databases come from the same two generators as pretraining, which the paper's benchmarks do not;")
    print("    the model has 34 thousand parameters and saw a few thousand tasks, so its numbers show the mechanisms, not")
    print("    the paper's scale. Not attempted: real databases, multi-hop schemas, multi-class and regression tasks,")
    print("    hierarchical classification, fine-tuning. One pretraining seed. Another thread count or CPU changes the")
    print("    order of floating-point sums and with it the training path. Over four Modal runs of this script the")
    print("    model scored 0.75-0.78 on churn (0.77-0.80 with 4 shuffles; flattening 0.782) and 0.93-1.00 on co-occurrence.")
    print(f"\n[done in {time.time() - t0:.0f}s, of which {t_train:.0f}s pretraining]")


if __name__ == "__main__":
    main()

