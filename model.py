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

# Step 2 - count_query
def count_query(db, users, anchors, start, end, op="=", value=0):
    """Evaluate a time-windowed event-count query for each user and anchor.

    Counts the events belonging to each user within the time window:

        anchor + start < event_day <= anchor + end

    The resulting count is compared against `value` using the specified
    comparison operator.

    Args:
        db (dict): Database containing:
            - ev_user: Long tensor of shape (n_events,), containing the
              user index associated with each event.
            - ev_time: Long tensor of shape (n_events,), containing
              the day of each event.
        users (torch.Tensor): Long tensor of shape (B,) containing
            user indices.
        anchors (torch.Tensor): Long tensor of shape (B,) containing
            the corresponding anchor days.
        start (int): Exclusive lower offset of the time window.
        end (int): Inclusive upper offset of the time window.
        op (str): Comparison operator. Supported operators are
            "=", ">", "<", ">=", and "<=".
        value (int or float): Value against which event counts are compared.

    Returns:
        torch.Tensor: Float tensor of shape (B,), containing 1.0 where
            the comparison is true and 0.0 otherwise.

    Raises:
        ValueError: If an unsupported comparison operator is provided.
    """

    # Map supported comparison operators to PyTorch functions.
    comparisons = {
        "=": torch.eq,
        ">": torch.gt,
        "<": torch.lt,
        ">=": torch.ge,
        "<=": torch.le
    }

    # Validate the comparison operator.
    if op not in comparisons:
        raise ValueError(
            f"Unsupported operator: {op}. "
            f"Expected one of {list(comparisons.keys())}."
        )

    # Retrieve event ownership and event timestamps.
    ev_user = db["ev_user"]
    ev_time = db["ev_time"]

    # Expand dimensions to enable broadcasting across the batch
    # and all events.
    #
    # users:    (B, 1)
    # anchors:  (B, 1)
    # ev_user:  (1, n_events)
    # ev_time:  (1, n_events)

    user_matches = (
        users.unsqueeze(1) == ev_user.unsqueeze(0)
    )

    # Apply the time-window conditions:
    # event_day > anchor + start
    # event_day <= anchor + end
    time_matches = (
        (ev_time.unsqueeze(0) > anchors.unsqueeze(1) + start) &
        (ev_time.unsqueeze(0) <= anchors.unsqueeze(1) + end)
    )

    # An event is counted only when both conditions are satisfied:
    # it belongs to the corresponding user and falls inside the window.
    valid_events = user_matches & time_matches

    # Count matching events for each user-anchor example.
    counts = valid_events.sum(dim=1)

    # Compare the event counts against the requested value.
    labels = comparisons[op](counts, value)

    # Convert Boolean labels to floating-point values (1.0 or 0.0).
    return labels.to(dtype=torch.float32)

# Step 3 - select_context
def select_context(
    pred_users,
    now,
    horizon,
    lag_steps,
    n_global,
    n_users,
    n_snapshots=2,
    generator=None
):
    """Select local and global historical context examples.

    Local context:
        For each prediction user, select `lag_steps` historical examples
        of the same user at:
            now - horizon,
            now - 2 * horizon,
            ...,
            now - lag_steps * horizon.

    Global context:
        Randomly sample `n_global` users from the database.
        Their anchor times cycle through the most recent historical
        snapshots:
            now - horizon * (1 + j % n_snapshots).

    All context examples are ordered with local examples first,
    followed by global examples.

    Args:
        pred_users (torch.Tensor):
            Long tensor containing the users for which predictions
            are being made.

        now (int):
            Current prediction time.

        horizon (int):
            Number of days in the label prediction window.

        lag_steps (int):
            Number of historical examples to select per prediction user.

        n_global (int):
            Number of randomly sampled global context examples.

        n_users (int):
            Total number of users in the database.

        n_snapshots (int, optional):
            Number of recent historical snapshots used for global
            context selection. Defaults to 2.

        generator (torch.Generator, optional):
            Random number generator for reproducible global user
            sampling.

    Returns:
        tuple:
            users (torch.Tensor):
                Long tensor containing the selected context user IDs.

            anchors (torch.Tensor):
                Long tensor containing the corresponding historical
                anchor times.

        Both tensors have shape (B * lag_steps + n_global,).
        Local context examples appear before global context examples.
    """

    # Validate the number of historical and global context examples.
    if lag_steps < 0:
        raise ValueError("lag_steps must be non-negative")

    if n_global < 0:
        raise ValueError("n_global must be non-negative")

    if n_global > 0 and n_snapshots <= 0:
        raise ValueError("n_snapshots must be positive when n_global > 0")

    if n_global > 0 and n_users <= 0:
        raise ValueError("n_users must be positive when n_global > 0")

    # ---------------------------------------------------------
    # 1. Local context: historical examples of prediction users
    # ---------------------------------------------------------

    # Repeat each prediction user `lag_steps` times.
    #
    # Example:
    # pred_users = [7, 3]
    # lag_steps = 2
    # local_users = [7, 7, 3, 3]

    local_users = pred_users.repeat_interleave(lag_steps)

    # Generate historical lag indices:
    #
    # lag_steps = 2
    # lags = [1, 2]
    #
    # Repeat these indices for every prediction user.
    lags = torch.arange(
        1,
        lag_steps + 1,
        dtype=torch.long,
        device=pred_users.device
    ).repeat(pred_users.numel())

    # Calculate the corresponding historical anchor times.
    #
    # Example:
    # now = 100
    # horizon = 14
    # lags = [1, 2, 1, 2]
    # local_anchors = [86, 72, 86, 72]

    local_anchors = now - horizon * lags

    # ---------------------------------------------------------
    # 2. Global context: randomly sampled historical examples
    # ---------------------------------------------------------

    # Randomly sample global context users.
    # The supplied generator ensures reproducible sampling.
    global_users = torch.randint(
        0,
        n_users,
        (n_global,),
        generator=generator,
        device=pred_users.device
    )

    # Generate snapshot indices for global context.
    #
    # For n_global = 3 and n_snapshots = 2:
    # snapshot_indices = [1, 2, 1]
    #
    # This cycles through the most recent historical snapshots.
    snapshot_indices = (
        1 + torch.arange(
            n_global,
            dtype=torch.long,
            device=pred_users.device
        ) % n_snapshots
    )

    # Calculate the anchor times for global context examples.
    global_anchors = now - horizon * snapshot_indices

    # ---------------------------------------------------------
    # 3. Combine local and global context
    # ---------------------------------------------------------

    # Local examples must appear before global examples.
    users = torch.cat(
        [local_users, global_users],
        dim=0
    )

    anchors = torch.cat(
        [local_anchors, global_anchors],
        dim=0
    )

    return users, anchors

# Step 4 - dfs_features
def dfs_features(parent, child, mask):
    """Generate column-wise aggregate features for relational subgraphs.

    Each subgraph is flattened into a single feature vector containing:

        [parent, count, sum, mean, max, min]

    All child aggregates are calculated independently for each feature
    column, using only event slots where mask is True.

    Args:
        parent (torch.Tensor):
            Float tensor of shape (..., P), containing parent features.

        child (torch.Tensor):
            Float tensor of shape (..., K, C), containing child event
            features, where K is the maximum number of event slots and
            C is the number of child feature columns.

        mask (torch.Tensor):
            Boolean tensor of shape (..., K), indicating valid event slots.

    Returns:
        torch.Tensor:
            Float tensor of shape (..., P + 1 + 4*C), containing
            the parent features followed by the event count, sums,
            means, maximums, and minimums.

            If an example has no valid events, its count and all
            aggregate features are zero.
    """

    # Expand the mask to broadcast across all child feature columns.
    valid_mask = mask.unsqueeze(-1)

    # Count the number of valid events for each example.
    # Shape: (..., 1)
    count = mask.sum(dim=-1, keepdim=True).to(dtype=child.dtype)

    # Replace invalid child slots with zeros before summation.
    # Shape: (..., K, C)
    masked_child = torch.where(
        valid_mask,
        child,
        torch.zeros_like(child)
    )

    # Calculate column-wise sums over valid events.
    # Shape: (..., C)
    sums = masked_child.sum(dim=-2)

    # Calculate column-wise means.
    # Clamping the count prevents division by zero for empty examples.
    # Shape: (..., C)
    means = sums / count.clamp_min(1)

    # Identify examples containing at least one valid event.
    # Shape: (..., 1)
    has_events = count > 0

    if child.shape[-2] == 0:
        # Handle the special case where there are no event slots.
        maxima = torch.zeros_like(sums)
        minima = torch.zeros_like(sums)

    else:
        # Calculate column-wise maximums.
        # Invalid slots receive -inf so they cannot affect the maximum.
        maxima = child.masked_fill(
            ~valid_mask,
            float("-inf")
        ).amax(dim=-2)

        # Calculate column-wise minimums.
        # Invalid slots receive +inf so they cannot affect the minimum.
        minima = child.masked_fill(
            ~valid_mask,
            float("inf")
        ).amin(dim=-2)

        # Replace maximums and minimums with zeros for examples
        # that contain no valid events.
        maxima = torch.where(
            has_events,
            maxima,
            torch.zeros_like(maxima)
        )

        minima = torch.where(
            has_events,
            minima,
            torch.zeros_like(minima)
        )

    # Concatenate all features along the final dimension:
    # [parent, count, sums, means, maxima, minima]
    features = torch.cat(
        [parent, count, sums, means, maxima, minima],
        dim=-1
    )

    return features

# Step 5 - flat_baseline
def flat_baseline(X_ctx, y_ctx, X_pred, steps=300, lr=0.5, l2=1e-3):
    """Train logistic regression on context-standardized features.

    Standardization statistics are calculated exclusively from the
    context features to avoid using prediction data during training.

    The model is trained using full-batch gradient descent on the
    objective:

        L(w, b) = mean(BCE(sigmoid(A @ w + b), y)) + l2 * ||w||^2

    The weights and bias are initialized to zero. L2 regularization
    is applied to the weights but not to the bias.

    Args:
        X_ctx (torch.Tensor):
            Float tensor of shape (n, F) containing context features.

        y_ctx (torch.Tensor):
            Float tensor of shape (n,) containing binary context labels.

        X_pred (torch.Tensor):
            Float tensor of shape (m, F) containing prediction features.

        steps (int, optional):
            Number of full-batch gradient descent steps. Defaults to 300.

        lr (float, optional):
            Gradient descent learning rate. Defaults to 0.5.

        l2 (float, optional):
            L2 regularization coefficient. Defaults to 1e-3.

    Returns:
        torch.Tensor:
            Float tensor of shape (m,) containing predicted probabilities.
    """

    # Validate input dimensions.
    if X_ctx.ndim != 2 or X_pred.ndim != 2:
        raise ValueError("X_ctx and X_pred must be 2D tensors.")

    if y_ctx.ndim != 1 or y_ctx.shape[0] != X_ctx.shape[0]:
        raise ValueError("y_ctx must have shape (n,) matching X_ctx.")

    if X_ctx.shape[0] == 0:
        raise ValueError("X_ctx must contain at least one context example.")

    if X_pred.shape[1] != X_ctx.shape[1]:
        raise ValueError("X_pred and X_ctx must have the same feature dimension.")

    if steps < 0:
        raise ValueError("steps must be non-negative.")

    # ---------------------------------------------------------
    # 1. Standardize features using context statistics only.
    # ---------------------------------------------------------

    # Calculate the context feature means.
    mu = X_ctx.mean(dim=0)

    # Calculate population standard deviations.
    # unbiased=False uses the population standard deviation.
    # A small epsilon prevents division by zero.
    std = X_ctx.std(dim=0, unbiased=False) + 1e-6

    # Standardize context and prediction features using
    # exactly the same context-derived statistics.
    A = (X_ctx - mu) / std
    B = (X_pred - mu) / std

    # Ensure labels have the same dtype and device as the features.
    y = y_ctx.to(dtype=X_ctx.dtype, device=X_ctx.device)

    # Number of context examples and feature columns.
    n, n_features = A.shape

    # ---------------------------------------------------------
    # 2. Initialize logistic regression parameters.
    # ---------------------------------------------------------

    # Initialize weights and bias to zero.
    w = X_ctx.new_zeros(n_features)
    b = X_ctx.new_zeros(())

    # ---------------------------------------------------------
    # 3. Full-batch gradient descent.
    # ---------------------------------------------------------

    for _ in range(steps):

        # Calculate predicted probabilities for context examples.
        p = torch.sigmoid(A @ w + b)

        # Calculate the prediction error.
        error = p - y

        # Gradient of the regularized loss with respect to weights:
        #
        # grad_w = (1/n) * A.T @ (p - y) + 2 * l2 * w
        grad_w = (A.T @ error) / n + 2.0 * l2 * w

        # Gradient of the loss with respect to the bias:
        #
        # grad_b = (1/n) * sum(p - y)
        grad_b = error.mean()

        # Update weights and bias simultaneously.
        w = w - lr * grad_w
        b = b - lr * grad_b

    # ---------------------------------------------------------
    # 4. Predict probabilities for unseen examples.
    # ---------------------------------------------------------

    # Return sigmoid(B @ w + b), with shape (m,).
    return torch.sigmoid(B @ w + b)

