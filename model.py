"""
KumoRFM-2: A Relational Foundation Model from Scratch in PyTorch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - sample_subgraphs
import torch

def sample_subgraphs(db, users, anchors, budget):
    """Extract one-hop, time-consistent subgraphs for a batch of user snapshots.

    For each (user, anchor-day) pair, retrieve:
      - The user's own feature row.
      - Up to `budget` events belonging to that user whose event day is
        less than or equal to the anchor day.

    Events are ordered from most recent to oldest. When multiple events
    occur on the same day, the event with the larger original row index
    is considered more recent.

    Args:
        db (dict): Dictionary containing:
            - user_x: Float tensor of shape (n_users, P).
            - ev_user: Long tensor of shape (n_events,).
            - ev_time: Long tensor of shape (n_events,).
            - ev_x: Float tensor of shape (n_events, C).
        users (torch.Tensor): Long tensor of shape (B,) containing user indices.
        anchors (torch.Tensor): Long tensor of shape (B,) containing anchor days.
        budget (int): Maximum number of events to retain per example.

    Returns:
        tuple:
            parent (torch.Tensor): User features of shape (B, P).
            child (torch.Tensor): Event features and event ages of shape
                (B, budget, C + 1).
            mask (torch.Tensor): Boolean tensor of shape (B, budget),
                indicating which event slots contain valid events.
    """
    if budget < 0:
        raise ValueError("budget must be non-negative")

    user_x = db["user_x"]
    ev_user = db["ev_user"]
    ev_time = db["ev_time"]
    ev_x = db["ev_x"]

    batch_size = users.shape[0]
    event_width = ev_x.shape[1]

    # Retrieve the corresponding parent (user) feature rows.
    parent = user_x[users]

    # Initialize child event features and their validity mask.
    # The final child feature stores the age of each event.
    child = ev_x.new_zeros((batch_size, budget, event_width + 1))

    mask = torch.zeros(
        (batch_size, budget),
        dtype=torch.bool,
        device=ev_x.device
    )

    # Process each user at its corresponding anchor day.
    for i in range(batch_size):

        # Select only events belonging to the current user
        # that occurred on or before the anchor day.
        eligible = (
            (ev_user == users[i]) &
            (ev_time <= anchors[i])
        )

        event_indices = torch.nonzero(
            eligible,
            as_tuple=False
        ).flatten()

        # Leave the initialized zero slots unchanged if no events
        # are eligible or the neighbour budget is zero.
        if event_indices.numel() == 0 or budget == 0:
            continue

        # Reverse event indices so that later table rows come first.
        # Stable sorting will preserve this order for events on the same day.
        event_indices = event_indices.flip(0)

        # Sort eligible events by event time in descending order.
        # Stable sorting ensures that same-day events retain their
        # descending original row-index order.
        time_order = torch.argsort(
            ev_time[event_indices],
            descending=True,
            stable=True
        )

        # Retain only the most recent `budget` events.
        selected = event_indices[time_order[:budget]]

        count = selected.numel()

        # Store the selected event features.
        child[i, :count, :-1] = ev_x[selected]

        # Store event age (anchor day - event day) as a float.
        child[i, :count, -1] = (
            anchors[i] - ev_time[selected]
        ).to(dtype=ev_x.dtype)

        # Mark the populated event slots as valid.
        mask[i, :count] = True

    return parent, child, mask

