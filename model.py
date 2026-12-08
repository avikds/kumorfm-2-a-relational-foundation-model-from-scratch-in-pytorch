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

# Step 6 - cooccurrence_database
def cooccurrence_database(n_pairs, max_rows=6, n_days=120, generator=None):
    """Generate an adversarial relational database based on row-level co-occurrence.

    Users are generated in pairs (2*i, 2*i + 1). Each pair consists of:
        - One positive user with at least one event where A = 1 and B = 1.
        - One negative user with no event where A = 1 and B = 1.

    Both users share identical user features, event counts, marginal
    distributions of A and B, noise features, and event timestamps.

    The event columns are globally shuffled, and the resulting positions
    of features A and B are stored in the database.

    Args:
        n_pairs (int):
            Number of positive-negative user pairs.

        max_rows (int, optional):
            Maximum number of events per user. Defaults to 6.
            Each user receives at least 2 events.

        n_days (int, optional):
            Number of possible event days. Defaults to 120.

        generator (torch.Generator, optional):
            Random number generator for reproducible database generation.

    Returns:
        tuple:
            db (dict):
                Database containing:
                    - user_x: Float tensor of shape (2*n_pairs, 4).
                    - ev_user: Long tensor containing event ownership.
                    - ev_time: Long tensor containing event timestamps.
                    - ev_x: Float tensor of shape (n_events, 4).
                    - n_days: Number of possible event days.
                    - a_col: Integer position of feature A.
                    - b_col: Integer position of feature B.

            y (torch.Tensor):
                Float tensor of shape (2*n_pairs,), containing binary
                labels for each user.
    """

    # Validate database generation parameters.
    if n_pairs < 0:
        raise ValueError("n_pairs must be non-negative")

    if max_rows < 2:
        raise ValueError("max_rows must be at least 2")

    if n_days <= 0:
        raise ValueError("n_days must be positive")

    # Store generated user features, event information, and labels.
    user_features = []
    event_users = []
    event_times = []
    event_features = []
    labels = []

    # Generate each positive-negative user pair.
    for i in range(n_pairs):

        # ---------------------------------------------------------
        # 1. Generate the number of event rows and binary features.
        # ---------------------------------------------------------

        # Number of events: uniformly sampled from [2, max_rows].
        k = torch.randint(
            2,
            max_rows + 1,
            (1,),
            generator=generator
        ).item()

        # Number of events with feature A equal to 1.
        n_a = torch.randint(
            1,
            k,
            (1,),
            generator=generator
        ).item()

        # Number of events with feature B equal to 1.
        # Ensures the negative twin has no A-B co-occurrence.
        n_b = torch.randint(
            1,
            k - n_a + 1,
            (1,),
            generator=generator
        ).item()

        # Feature A is active in the first n_a rows.
        A = torch.zeros(k, dtype=torch.float32)
        A[:n_a] = 1.0

        # Construct B for the negative twin.
        # Its active rows do not overlap with A.
        B_negative = torch.zeros(k, dtype=torch.float32)
        B_negative[n_a:n_a + n_b] = 1.0

        # ---------------------------------------------------------
        # 2. Construct the positive twin by swapping two B values.
        # ---------------------------------------------------------

        B_positive = B_negative.clone()

        # Select one row where A = 1.
        r_a = torch.randint(
            0,
            n_a,
            (1,),
            generator=generator
        ).item()

        # Select one row where A = 0 and B = 1.
        r_b = torch.randint(
            n_a,
            n_a + n_b,
            (1,),
            generator=generator
        ).item()

        # Move one B=1 value into an A=1 row.
        # This creates exactly one row with A=1 and B=1.
        B_positive[r_a] = 1.0
        B_positive[r_b] = 0.0

        # ---------------------------------------------------------
        # 3. Shuffle rows and generate shared noise and timestamps.
        # ---------------------------------------------------------

        # Generate one permutation shared by both twins.
        permutation = torch.randperm(
            k,
            generator=generator
        )

        A = A[permutation]
        B_negative = B_negative[permutation]
        B_positive = B_positive[permutation]

        # Generate two shared noise features.
        noise = torch.randn(
            k,
            2,
            generator=generator
        )

        # Generate event days and sort them in ascending order.
        days = torch.randint(
            0,
            n_days,
            (k,),
            generator=generator
        ).sort().values

        # ---------------------------------------------------------
        # 4. Randomly assign the positive and negative twins.
        # ---------------------------------------------------------

        positive_twin = torch.randint(
            0,
            2,
            (1,),
            generator=generator
        ).item()

        # Random assignment of positive and negative labels.
        pair_labels = [
            float(twin == positive_twin)
            for twin in range(2)
        ]

        # Store labels in the same order as user IDs.
        labels.extend(pair_labels)

        # Generate one shared user feature vector for both twins.
        shared_user_x = torch.randn(
            4,
            generator=generator
        )

        user_features.append(shared_user_x)
        user_features.append(shared_user_x.clone())

        # ---------------------------------------------------------
        # 5. Construct the event tables for both users.
        # ---------------------------------------------------------

        for twin in range(2):

            user_id = 2 * i + twin

            # Select the appropriate B values for this user.
            B = (
                B_positive
                if twin == positive_twin
                else B_negative
            )

            # Stack the four original event columns:
            # [A, B, noise_1, noise_2].
            events = torch.cat(
                [
                    A.unsqueeze(1),
                    B.unsqueeze(1),
                    noise
                ],
                dim=1
            )

            # Store event ownership.
            event_users.append(
                torch.full(
                    (k,),
                    user_id,
                    dtype=torch.long
                )
            )

            # Both twins share the same event timestamps.
            event_times.append(days.clone())

            # Store event feature rows.
            event_features.append(events)

    # ---------------------------------------------------------
    # 6. Combine all generated users and events.
    # ---------------------------------------------------------

    if n_pairs > 0:

        user_x = torch.stack(
            user_features,
            dim=0
        )

        ev_user = torch.cat(
            event_users,
            dim=0
        )

        ev_time = torch.cat(
            event_times,
            dim=0
        )

        ev_x = torch.cat(
            event_features,
            dim=0
        )

    else:
        # Handle an empty database.
        user_x = torch.empty((0, 4), dtype=torch.float32)
        ev_user = torch.empty((0,), dtype=torch.long)
        ev_time = torch.empty((0,), dtype=torch.long)
        ev_x = torch.empty((0, 4), dtype=torch.float32)

    # ---------------------------------------------------------
    # 7. Globally shuffle the four event columns.
    # ---------------------------------------------------------

    # Generate one random permutation for the entire database.
    column_permutation = torch.randperm(
        4,
        generator=generator
    )

    # Apply the same column ordering to every event.
    ev_x = ev_x[:, column_permutation]

    # Recover the positions of the original A and B columns.
    a_col = int(
        torch.nonzero(
            column_permutation == 0,
            as_tuple=True
        )[0].item()
    )

    b_col = int(
        torch.nonzero(
            column_permutation == 1,
            as_tuple=True
        )[0].item()
    )

    # ---------------------------------------------------------
    # 8. Assemble the final relational database.
    # ---------------------------------------------------------

    db = {
        "user_x": user_x,
        "ev_user": ev_user,
        "ev_time": ev_time,
        "ev_x": ev_x,
        "n_days": n_days,
        "a_col": a_col,
        "b_col": b_col
    }

    # Convert labels into a floating-point tensor.
    y = torch.tensor(
        labels,
        dtype=torch.float32
    )

    return db, y

# Step 7 - CellEncoder
import torch.nn as nn


class CellEncoder(nn.Module):
    """Encode table values and inject context targets as an additional column.

    Each numerical table cell is transformed into a d-dimensional
    embedding using a shared value projection and a learnable column
    embedding.

    An additional target cell is appended to every row:
        - Context rows receive their corresponding target embedding.
        - Non-context rows receive a learnable mask embedding.

    Numerical columns are standardized independently using statistics
    calculated exclusively from context rows.

    Input:
        x:   (..., R, n_cols)  Table values.
        y:   (..., R)          Binary targets.
        ctx: (..., R)          Boolean mask indicating context rows.

    Output:
        (..., R, n_cols + 1, d)  Encoded cell representations.
    """

    def __init__(self, n_cols, d):
        """Initialize the learnable cell encoder parameters.

        Args:
            n_cols (int): Number of numerical input columns.
            d (int): Embedding dimension.
        """
        super().__init__()

        # Project each standardized numerical value into d dimensions.
        self.value = nn.Linear(1, d)

        # Learnable embedding representing each column's position.
        self.col = nn.Parameter(
            0.1 * torch.randn(n_cols, d)
        )

        # Learnable embeddings for the two possible binary targets.
        self.label = nn.Embedding(2, d)

        # Learnable embedding used to mask targets of non-context rows.
        self.mask = nn.Parameter(
            0.1 * torch.randn(d)
        )

    def forward(self, x, y, ctx):
        """Encode numerical cells and append their target representations.

        Standardization is performed separately for every column and
        every leading batch index, using only rows marked by ctx.

        Args:
            x (torch.Tensor):
                Float tensor of shape (..., R, n_cols).

            y (torch.Tensor):
                Float tensor of shape (..., R), containing binary targets.

            ctx (torch.Tensor):
                Boolean tensor of shape (..., R), indicating which
                rows are allowed to expose their targets.

        Returns:
            torch.Tensor:
                Encoded tensor of shape (..., R, n_cols + 1, d).
        """

        # -----------------------------------------------------
        # 1. Calculate context-only normalization statistics.
        # -----------------------------------------------------

        # Expand the context mask to broadcast across feature columns.
        # Shape: (..., R, 1)
        ctx_mask = ctx.unsqueeze(-1).to(dtype=x.dtype)

        # Number of context rows for each leading batch index.
        # Clamp to 1 to prevent division by zero.
        # Shape: (..., 1, 1)
        n = ctx_mask.sum(
            dim=-2,
            keepdim=True
        ).clamp_min(1.0)

        # Context-only mean for each numerical column.
        # Shape: (..., 1, n_cols)
        mu = (
            (x * ctx_mask).sum(dim=-2, keepdim=True) / n
        )

        # Context-only population variance for each numerical column.
        # Shape: (..., 1, n_cols)
        var = (
            ((x - mu) ** 2 * ctx_mask).sum(
                dim=-2,
                keepdim=True
            ) / n
        )

        # Standardize all rows using context-derived statistics.
        # The epsilon ensures numerical stability.
        # Shape: (..., R, n_cols)
        z = (x - mu) / torch.sqrt(var + 1e-5)

        # -----------------------------------------------------
        # 2. Encode numerical table cells.
        # -----------------------------------------------------

        # Treat every standardized cell value as a one-dimensional input.
        # Shape: (..., R, n_cols, 1)
        z = z.unsqueeze(-1)

        # Apply the shared value projection.
        # Shape: (..., R, n_cols, d)
        cell_embeddings = self.value(z)

        # Add the learnable embedding corresponding to each column.
        # self.col has shape (n_cols, d) and broadcasts automatically.
        cell_embeddings = cell_embeddings + self.col

        # -----------------------------------------------------
        # 3. Encode target cells.
        # -----------------------------------------------------

        # Replace targets of non-context rows with zero before embedding.
        # This ensures that hidden target values cannot affect the output.
        safe_y = torch.where(
            ctx,
            y,
            torch.zeros_like(y)
        ).long()

        # Generate target embeddings for the rows.
        # Shape: (..., R, d)
        target_embeddings = self.label(safe_y)

        # Context rows receive their target embeddings.
        # All other rows receive the learnable mask embedding.
        # Shape: (..., R, d)
        target_cells = torch.where(
            ctx.unsqueeze(-1),
            target_embeddings,
            self.mask
        )

        # Add the target embedding as the final column.
        # Shape: (..., R, 1, d)
        target_cells = target_cells.unsqueeze(-2)

        # -----------------------------------------------------
        # 4. Combine numerical cells and target cells.
        # -----------------------------------------------------

        # Final shape: (..., R, n_cols + 1, d)
        out = torch.cat(
            [cell_embeddings, target_cells],
            dim=-2
        )

        return out

# Step 8 - TableBlock
class TableBlock(nn.Module):
    """Apply alternating column-wise and row-wise attention within tables.

    The block contains three pre-normalized residual sub-layers:

        1. Column attention:
           Cells within each row attend to one another.

        2. Row attention:
           Cells attend to the corresponding column in context rows only.

        3. Feed-forward network:
           An MLP transforms each cell independently.

    Row attention uses a key-padding mask to prevent non-context rows
    from contributing as keys or values.

    Input:
        h:   Float tensor of shape (B, R, C, d).
        ctx: Boolean tensor of shape (B, R).

    Output:
        Float tensor of shape (B, R, C, d).
    """

    def __init__(self, d, n_heads):
        """Initialize the attention layers and feed-forward network.

        Args:
            d (int): Embedding dimension.
            n_heads (int): Number of attention heads.
        """
        super().__init__()

        # Layer normalization for the three residual sub-layers.
        self.n1 = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.n3 = nn.LayerNorm(d)

        # Multi-head attention across columns within each row.
        self.col_attn = nn.MultiheadAttention(
            d,
            n_heads,
            batch_first=True
        )

        # Multi-head attention across rows within each column.
        # add_bias_kv=True adds a learnable key/value pair, ensuring
        # that attention always has at least one available key.
        self.row_attn = nn.MultiheadAttention(
            d,
            n_heads,
            batch_first=True,
            add_bias_kv=True
        )

        # Position-wise feed-forward network.
        self.mlp = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, d)
        )

    def forward(self, h, ctx):
        """Apply column attention, row attention, and the MLP.

        Args:
            h (torch.Tensor):
                Float tensor of shape (B, R, C, d), containing
                cell embeddings for B tables, R rows, and C cells.

            ctx (torch.Tensor):
                Boolean tensor of shape (B, R).
                True identifies context rows whose representations
                are allowed to serve as keys and values in row attention.

        Returns:
            torch.Tensor:
                Updated cell representations of shape (B, R, C, d).
        """

        # Extract the input dimensions.
        B, R, C, d = h.shape

        # -----------------------------------------------------
        # 1. Column attention: attention across cells in each row.
        # -----------------------------------------------------

        # Apply pre-layer normalization.
        # Original shape: (B, R, C, d)
        a = self.n1(h)

        # Treat each table row as an independent attention sequence.
        # Shape: (B * R, C, d)
        a = a.reshape(B * R, C, d)

        # Every cell attends to all cells in the same row.
        col_out, _ = self.col_attn(
            a,
            a,
            a,
            need_weights=False
        )

        # Restore the original table dimensions and apply
        # the residual connection.
        # Shape: (B, R, C, d)
        h = h + col_out.reshape(B, R, C, d)

        # -----------------------------------------------------
        # 2. Row attention: attention across context rows.
        # -----------------------------------------------------

        # Apply pre-layer normalization.
        # Shape: (B, R, C, d)
        a = self.n2(h)

        # Rearrange the tensor so that every table-column pair
        # becomes an independent sequence of rows.
        #
        # (B, R, C, d)
        #      -> (B, C, R, d)
        #      -> (B * C, R, d)
        a = a.permute(0, 2, 1, 3).reshape(B * C, R, d)

        # Construct the key-padding mask.
        #
        # ctx:                 (B, R)
        # Expanded mask:       (B, C, R)
        # Final mask:          (B * C, R)
        #
        # True in key_padding_mask means that the corresponding
        # row must be ignored as a key/value.
        key_padding_mask = (
            ~ctx.unsqueeze(1)
        ).expand(B, C, R).reshape(B * C, R)

        # Each cell attends to the same column in the context rows.
        #
        # Non-context rows are excluded as keys and values.
        # add_bias_kv=True supplies an additional learnable
        # key/value pair, even when every real row is masked.
        row_out, _ = self.row_attn(
            a,
            a,
            a,
            key_padding_mask=key_padding_mask,
            need_weights=False
        )

        # Restore the original table dimensions.
        #
        # (B * C, R, d)
        #      -> (B, C, R, d)
        #      -> (B, R, C, d)
        row_out = row_out.reshape(
            B, C, R, d
        ).permute(0, 2, 1, 3)

        # Apply the residual connection.
        h = h + row_out

        # -----------------------------------------------------
        # 3. Position-wise feed-forward network.
        # -----------------------------------------------------

        # Apply pre-layer normalization, followed by the MLP.
        # Every cell is processed independently.
        h = h + self.mlp(self.n3(h))

        # Return updated cell embeddings.
        return h

# Step 9 - ForeignKeyAttention
class ForeignKeyAttention(nn.Module):
    """Apply foreign-key attention from user representations to event representations.

    Each user's vector attends exclusively to its own event vectors.
    Empty event slots are excluded using a key-padding mask.

    The block contains two pre-normalized residual sub-layers:

        1. Foreign-key multi-head attention.
        2. Position-wise feed-forward network (MLP).

    A learnable bias key/value is included in the attention layer
    so that every user has something to attend to, even when all
    its event slots are empty.

    Input:
        hp:    Float tensor of shape (B, N, d), containing user vectors.
        hc:    Float tensor of shape (B, N, K, d), containing event vectors.
        cmask: Boolean tensor of shape (B, N, K), indicating valid events.

    Output:
        Float tensor of shape (B, N, d), containing updated user vectors.
    """

    def __init__(self, d, n_heads):
        """Initialize the attention and feed-forward layers.

        Args:
            d (int): Embedding dimension.
            n_heads (int): Number of attention heads.
        """
        super().__init__()

        # Layer normalization for user queries.
        self.nq = nn.LayerNorm(d)

        # Layer normalization for event keys and values.
        self.nk = nn.LayerNorm(d)

        # Layer normalization for the MLP residual sub-layer.
        self.n2 = nn.LayerNorm(d)

        # Multi-head attention connecting each user to its own events.
        #
        # batch_first=True:
        #   Input shape: (batch, sequence_length, d)
        #
        # add_bias_kv=True:
        #   Adds a learnable key and value that remain available even
        #   when all actual event slots are masked.
        self.attn = nn.MultiheadAttention(
            d,
            n_heads,
            batch_first=True,
            add_bias_kv=True
        )

        # Position-wise feed-forward network.
        self.mlp = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, d)
        )

    def forward(self, hp, hc, cmask):
        """Update user vectors using their associated event representations.

        Args:
            hp (torch.Tensor):
                Float tensor of shape (B, N, d), containing one user
                representation for each example.

            hc (torch.Tensor):
                Float tensor of shape (B, N, K, d), containing K
                event representations for each user.

            cmask (torch.Tensor):
                Boolean tensor of shape (B, N, K).
                True indicates that an event slot contains a valid event.

        Returns:
            torch.Tensor:
                Updated user representations of shape (B, N, d).
        """

        # Extract the input dimensions.
        B, N, d = hp.shape
        K = hc.shape[2]

        # -----------------------------------------------------
        # 1. Foreign-key attention.
        # -----------------------------------------------------

        # Normalize user vectors and reshape each user into
        # a sequence containing one query.
        #
        # Original shape: (B, N, d)
        # Reshaped shape: (B * N, 1, d)
        q = self.nq(hp).reshape(B * N, 1, d)

        # Normalize event vectors.
        #
        # Original shape: (B, N, K, d)
        # Reshaped shape: (B * N, K, d)
        #
        # Each user-example pair becomes an independent attention
        # batch, preventing attention across different users.
        kv = self.nk(hc).reshape(B * N, K, d)

        # Construct the key-padding mask.
        #
        # cmask == True  : valid event, available for attention.
        # cmask == False : empty event slot, excluded from attention.
        #
        # key_padding_mask == True means ignore this key/value.
        #
        # Shape: (B * N, K)
        key_padding_mask = ~cmask.reshape(B * N, K)

        # Each user query attends only to its own event keys and values.
        #
        # need_weights=False avoids computing unnecessary attention
        # weight matrices.
        attn_out, _ = self.attn(
            q,
            kv,
            kv,
            key_padding_mask=key_padding_mask,
            need_weights=False
        )

        # Restore the original user dimensions.
        # Shape: (B, N, d)
        attn_out = attn_out.reshape(B, N, d)

        # Apply the attention residual connection.
        hp = hp + attn_out

        # -----------------------------------------------------
        # 2. Position-wise feed-forward network.
        # -----------------------------------------------------

        # Apply pre-layer normalization, followed by the MLP.
        # Add the result through a residual connection.
        hp = hp + self.mlp(self.n2(hp))

        # Return the updated user representations.
        return hp

# Step 10 - CrossSampleAttention
class CrossSampleAttention(nn.Module):
    """Apply attention across examples using context target information.

    Every example acts as a query and attends to the available context
    examples. Target-label embeddings are added to context representations
    before they are used as keys and values.

    Non-context examples are excluded as keys and values through
    a key-padding mask.

    The block contains two pre-normalized residual sub-layers:

        1. Label-aware cross-sample multi-head attention.
        2. Position-wise feed-forward network (MLP).

    A learnable bias key/value is included so that attention always
    has an available key, even when all real context examples are masked.

    Input:
        h:   Float tensor of shape (B, N, d), containing example vectors.
        y:   Float tensor of shape (B, N), containing binary labels.
        ctx: Boolean tensor of shape (B, N), indicating context examples.

    Output:
        Float tensor of shape (B, N, d).
    """

    def __init__(self, d, n_heads):
        """Initialize the label embedding, attention, and MLP layers.

        Args:
            d (int): Embedding dimension.
            n_heads (int): Number of attention heads.
        """
        super().__init__()

        # Embedding for the two possible target classes (0 and 1).
        self.label = nn.Embedding(2, d)

        # Layer normalization for query and key/value representations.
        self.n1 = nn.LayerNorm(d)

        # Layer normalization for the MLP residual sub-layer.
        self.n2 = nn.LayerNorm(d)

        # Multi-head attention across examples.
        #
        # add_bias_kv=True adds a learnable key and value that remain
        # available even when all actual context examples are masked.
        self.attn = nn.MultiheadAttention(
            d,
            n_heads,
            batch_first=True,
            add_bias_kv=True
        )

        # Position-wise feed-forward network.
        self.mlp = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.GELU(),
            nn.Linear(2 * d, d)
        )

    def forward(self, h, y, ctx):
        """Apply label-aware cross-sample attention.

        Args:
            h (torch.Tensor):
                Float tensor of shape (B, N, d), containing one
                representation per example.

            y (torch.Tensor):
                Float tensor of shape (B, N), containing binary labels.

            ctx (torch.Tensor):
                Boolean tensor of shape (B, N).
                True identifies historical context examples whose
                labels are available to the model.

        Returns:
            torch.Tensor:
                Updated example representations of shape (B, N, d).
        """

        # -----------------------------------------------------
        # 1. Generate normalized queries.
        # -----------------------------------------------------

        # Every example acts as a query.
        # Shape: (B, N, d)
        q = self.n1(h)

        # -----------------------------------------------------
        # 2. Inject context labels into keys and values.
        # -----------------------------------------------------

        # Convert binary labels into integer indices for the embedding.
        # Shape: (B, N)
        y = y.long()

        # Generate the target-label embeddings.
        # Shape: (B, N, d)
        label_embeddings = self.label(y)

        # Convert the context mask into a floating-point tensor.
        # Shape: (B, N, 1)
        ctx_mask = ctx.unsqueeze(-1).to(dtype=h.dtype)

        # Add target-label embeddings to context examples only.
        # Non-context examples receive no label information.
        #
        # Shape: (B, N, d)
        label_injected = h + label_embeddings * ctx_mask

        # Normalize the label-aware representations.
        # These representations serve as both keys and values.
        # Shape: (B, N, d)
        kv = self.n1(label_injected)

        # -----------------------------------------------------
        # 3. Cross-sample multi-head attention.
        # -----------------------------------------------------

        # Construct the key-padding mask.
        #
        # True  = ignore this example as a key/value.
        # False = allow this example to participate in attention.
        #
        # Context examples remain visible, while prediction examples
        # are excluded from the attention keys and values.
        #
        # Shape: (B, N)
        key_padding_mask = ~ctx

        # Every example attends to the available context examples.
        #
        # Queries:  q
        # Keys:     kv
        # Values:   kv
        attn_out, _ = self.attn(
            q,
            kv,
            kv,
            key_padding_mask=key_padding_mask,
            need_weights=False
        )

        # Apply the attention residual connection.
        # Shape: (B, N, d)
        h = h + attn_out

        # -----------------------------------------------------
        # 4. Position-wise feed-forward network.
        # -----------------------------------------------------

        # Normalize the representations, apply the MLP,
        # and add the result through a residual connection.
        h = h + self.mlp(self.n2(h))

        # Return updated example representations.
        return h

# Step 11 - TinyRFM
class TinyRFM(nn.Module):
    """A lightweight relational foundation model.

    TinyRFM combines:
        1. Table-level encoding and alternating attention.
        2. Foreign-key attention between users and their events.
        3. Cross-sample attention over historical context examples.
        4. A prediction head producing one logit per example.

    The event table is processed only when hops > 0.

    Input:
        parent: (B, N, n_parent)  Parent/user features.
        child:  (B, N, K, n_child) Child/event features.
        mask:   (B, N, K) Boolean event-validity mask.
        y:      (B, N) Binary target labels.
        ctx:    (B, N) Boolean context-example mask.

    Output:
        logits: (B, N) Prediction logits.
    """

    def __init__(
        self,
        n_parent=4,
        n_child=5,
        d_table=16,
        d_model=32,
        n_heads=2,
        n_cross=2
    ):
        """Initialize all relational model components.

        Args:
            n_parent (int): Number of parent table features.
            n_child (int): Number of child table features.
            d_table (int): Embedding dimension for table processing.
            d_model (int): Embedding dimension for graph processing.
            n_heads (int): Number of attention heads.
            n_cross (int): Number of cross-sample attention blocks.
        """
        super().__init__()

        # -----------------------------------------------------
        # 1. Cell encoders for the two relational tables.
        # -----------------------------------------------------

        # Encode parent/user table cells and inject context targets.
        self.enc_p = CellEncoder(n_parent, d_table)

        # Encode child/event table cells and inject context targets.
        self.enc_c = CellEncoder(n_child, d_table)

        # -----------------------------------------------------
        # 2. Lightweight table-processing stages.
        # -----------------------------------------------------

        # Alternating column and row attention for parent tables.
        self.tab_p = TableBlock(d_table, n_heads)

        # Alternating column and row attention for event tables.
        self.tab_c = TableBlock(d_table, n_heads)

        # Project parent row representations into the graph dimension.
        self.row_p = nn.Linear(d_table, d_model)

        # Project child row representations into the graph dimension.
        self.row_c = nn.Linear(d_table, d_model)

        # -----------------------------------------------------
        # 3. Foreign-key attention between users and their events.
        # -----------------------------------------------------

        self.fk = ForeignKeyAttention(d_model, n_heads)

        # -----------------------------------------------------
        # 4. Cross-sample attention over context examples.
        # -----------------------------------------------------

        self.cross = nn.ModuleList([
            CrossSampleAttention(d_model, n_heads)
            for _ in range(n_cross)
        ])

        # -----------------------------------------------------
        # 5. Final prediction head.
        # -----------------------------------------------------

        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, 1)
        )

    def forward(self, parent, child, mask, y, ctx, hops=1):
        """Process relational episodes and generate prediction logits.

        Args:
            parent (torch.Tensor):
                Float tensor of shape (B, N, n_parent), containing
                parent/user features.

            child (torch.Tensor):
                Float tensor of shape (B, N, K, n_child), containing
                child/event features.

            mask (torch.Tensor):
                Boolean tensor of shape (B, N, K), indicating
                which event slots contain valid events.

            y (torch.Tensor):
                Float tensor of shape (B, N), containing binary
                target labels.

            ctx (torch.Tensor):
                Boolean tensor of shape (B, N), indicating which
                examples belong to the historical context.

            hops (int, optional):
                Number of graph hops to use. When hops is zero,
                the event table and foreign-key attention are skipped.
                Defaults to 1.

        Returns:
            torch.Tensor:
                Prediction logits of shape (B, N).
        """

        # Extract the episode dimensions.
        B, N = parent.shape[:2]

        # -----------------------------------------------------
        # 1. Encode and process the user table.
        # -----------------------------------------------------

        # Encode every parent table cell.
        # Shape: (B, N, n_parent + 1, d_table)
        hp = self.enc_p(parent, y, ctx)

        # Apply column-wise and row-wise table attention.
        # Shape remains: (B, N, n_parent + 1, d_table)
        hp = self.tab_p(hp, ctx)

        # Average the cell embeddings to obtain one vector
        # per example.
        # Shape: (B, N, d_table)
        hp = hp.mean(dim=-2)

        # Project the user representations into the graph dimension.
        # Shape: (B, N, d_model)
        hp = self.row_p(hp)

        # -----------------------------------------------------
        # 2. Encode the event table and apply foreign-key attention.
        # -----------------------------------------------------

        # Skip the entire event-processing stage when hops == 0.
        # In this case, child and mask are not accessed.
        if hops > 0:

            # Extract the number of event slots per example.
            K = child.shape[2]

            # Flatten the event table so that each episode contains
            # one table with N * K event rows.
            #
            # Original:
            # (B, N, K, n_child)
            #
            # Flattened:
            # (B, N * K, n_child)
            child_flat = child.reshape(
                B,
                N * K,
                child.shape[-1]
            )

            # Repeat each example's target across its K event rows.
            #
            # Shape:
            # (B, N * K)
            y_child = y.unsqueeze(-1).expand(
                B, N, K
            ).reshape(B, N * K)

            # An event row can expose its example's target only when:
            #   1. The example belongs to the context.
            #   2. The event slot contains a real event.
            #
            # Shape before flattening: (B, N, K)
            # Shape after flattening:  (B, N * K)
            ctx_child = (
                ctx.unsqueeze(-1) & mask
            ).reshape(B, N * K)

            # Encode event-table cells and inject targets only
            # into valid context event rows.
            #
            # Shape:
            # (B, N * K, n_child + 1, d_table)
            hc = self.enc_c(
                child_flat,
                y_child,
                ctx_child
            )

            # Apply column-wise and row-wise attention
            # within the flattened event table.
            #
            # Shape remains:
            # (B, N * K, n_child + 1, d_table)
            hc = self.tab_c(
                hc,
                ctx_child
            )

            # Average event-row cell representations.
            #
            # Shape:
            # (B, N * K, d_table)
            hc = hc.mean(dim=-2)

            # Project the event representations to d_model.
            #
            # Shape:
            # (B, N * K, d_model)
            hc = self.row_c(hc)

            # Restore the original user-event structure.
            #
            # Shape:
            # (B, N, K, d_model)
            hc = hc.reshape(B, N, K, -1)

            # Each user attends only to its own event representations.
            #
            # User vectors:
            # (B, N, d_model)
            #
            # Event vectors:
            # (B, N, K, d_model)
            #
            # Output:
            # (B, N, d_model)
            hp = self.fk(
                hp,
                hc,
                mask
            )

        # -----------------------------------------------------
        # 3. Cross-sample attention.
        # -----------------------------------------------------

        # Every example attends to the historical context examples.
        # Context target labels are incorporated by each
        # CrossSampleAttention block.
        for block in self.cross:
            hp = block(
                hp,
                y,
                ctx
            )

        # -----------------------------------------------------
        # 4. Final prediction readout.
        # -----------------------------------------------------

        # Produce one logit per example.
        #
        # Before squeeze:
        # (B, N, 1)
        #
        # After squeeze:
        # (B, N)
        logits = self.head(hp).squeeze(-1)

        return logits

# Step 12 - make_episode
N_DAYS = globals().get("N_DAYS", 120)
HORIZON = globals().get("HORIZON", 14)
BUDGET = globals().get("BUDGET", 6)


if "scm_database" not in globals():

    def scm_database(n_users, n_days, generator=None):
        """Generate a synthetic temporal database for churn prediction."""

        # Generate latent user-level factors.
        z = torch.randn(
            n_users,
            3,
            generator=generator
        )

        # Generate four user feature columns.
        user_weights = torch.randn(
            3,
            4,
            generator=generator
        )

        user_noise = 0.5 * torch.randn(
            n_users,
            4,
            generator=generator
        )

        user_x = torch.tanh(
            z @ user_weights + user_noise
        )

        # Generate time-dependent event probabilities.
        day_position = torch.arange(
            n_days,
            dtype=torch.float32
        ) / max(n_days - 1, 1)

        temporal_effect = 0.25 * torch.sin(
            2.0 * torch.pi * day_position
        )

        user_effect = (
            0.45 * z[:, 0]
            + 0.30 * z[:, 1]
            - 0.20 * z[:, 2]
        )

        logits = (
            -1.35
            + user_effect[:, None]
            + temporal_effect[None, :]
        )

        event_probability = torch.sigmoid(logits)

        # Sample event occurrences for each user and day.
        event_indicator = (
            torch.rand(
                n_users,
                n_days,
                generator=generator
            ) < event_probability
        )

        ev_user, ev_time = event_indicator.nonzero(
            as_tuple=True
        )

        n_events = ev_user.shape[0]

        # Generate four event feature columns.
        event_weights = torch.randn(
            3,
            4,
            generator=generator
        )

        event_noise = 0.7 * torch.randn(
            n_events,
            4,
            generator=generator
        )

        ev_x = torch.tanh(
            z[ev_user] @ event_weights + event_noise
        )

        return {
            "user_x": user_x,
            "ev_user": ev_user,
            "ev_time": ev_time,
            "ev_x": ev_x,
            "n_days": n_days
        }


def make_episode(
    family,
    n_ctx,
    n_pred,
    generator=None,
    drop_links=0.0,
    lag_steps=2,
    n_users=160
):
    """Generate one in-context learning episode on a fresh database.

    Supports two task families:

    1. churn:
       A temporal prediction task using historical context examples
       and time-windowed event-count labels.

    2. cooc:
       An adversarial row-level co-occurrence task using positive-negative
       user pairs.

    Each episode contains n_ctx historical context examples followed
    by n_pred prediction examples.

    All random operations use the supplied torch.Generator.

    Args:
        family (str):
            Task family. Supported values are "churn" and "cooc".

        n_ctx (int):
            Number of historical context examples.

        n_pred (int):
            Number of prediction examples.

        generator (torch.Generator, optional):
            Random number generator used for reproducible database
            generation, sampling, and link removal.

        drop_links (float, optional):
            Probability of independently removing each event row
            from the model's database view. Defaults to 0.0.

        lag_steps (int, optional):
            Number of local historical snapshots selected per
            prediction user for churn tasks. Defaults to 2.

        n_users (int, optional):
            Number of users in a freshly generated churn database.
            Defaults to 160.

    Returns:
        tuple:
            parent (torch.Tensor):
                Parent features of shape (n_ctx + n_pred, P).

            child (torch.Tensor):
                Child features of shape (n_ctx + n_pred, BUDGET, C).

            mask (torch.Tensor):
                Boolean event-validity mask of shape
                (n_ctx + n_pred, BUDGET).

            y (torch.Tensor):
                Float tensor of shape (n_ctx + n_pred,) containing
                binary labels for all examples.

            ctx (torch.Tensor):
                Boolean tensor of shape (n_ctx + n_pred,).
                The first n_ctx examples are True and the remaining
                n_pred examples are False.

    Raises:
        ValueError:
            If an unsupported family or invalid configuration is supplied.

    Notes:
        The following project-level dependencies must already be defined:
            - scm_database
            - N_DAYS
            - HORIZON
            - BUDGET

        Previously implemented functions are reused:
            - select_context
            - count_query
            - sample_subgraphs
            - cooccurrence_database
    """

    # ---------------------------------------------------------
    # 1. Validate episode configuration.
    # ---------------------------------------------------------

    if family not in ("churn", "cooc"):
        raise ValueError(
            f"Unknown task family: {family!r}. "
            "Supported families are 'churn' and 'cooc'."
        )

    if n_ctx < 0 or n_pred < 0:
        raise ValueError("n_ctx and n_pred must be non-negative.")

    if not 0.0 <= drop_links <= 1.0:
        raise ValueError("drop_links must be between 0.0 and 1.0.")

    if lag_steps < 0:
        raise ValueError("lag_steps must be non-negative.")

    if family == "churn":
        if n_pred > n_users:
            raise ValueError(
                "n_pred cannot exceed n_users because prediction "
                "users are sampled without replacement."
            )

        if n_users <= 0:
            raise ValueError("n_users must be positive for churn tasks.")

        if n_ctx < lag_steps * n_pred:
            raise ValueError(
                "n_ctx must be at least lag_steps * n_pred "
                "to accommodate all local historical examples."
            )

    if family == "cooc":
        if n_ctx % 2 != 0 or n_pred % 2 != 0:
            raise ValueError(
                "For cooc tasks, n_ctx and n_pred must both be even "
                "so that positive-negative user twins remain together."
            )

    total_examples = n_ctx + n_pred

    # ---------------------------------------------------------
    # 2. Generate the requested task family.
    # ---------------------------------------------------------

    if family == "churn":

        # -----------------------------------------------------
        # Churn task: generate a fresh temporal database.
        # -----------------------------------------------------

        # Step 1: Generate a new structural causal model database.
        db = scm_database(
            n_users,
            N_DAYS,
            generator=generator
        )

        # The prediction horizon must be entirely in the future
        # relative to the prediction anchor.
        now = N_DAYS - HORIZON

        # Step 2: Randomly select prediction users without replacement.
        #
        # Using randperm ensures that a user cannot appear more than
        # once in the prediction examples.
        pred_users = torch.randperm(
            n_users,
            generator=generator
        )[:n_pred]

        # Step 3: Select historical context examples.
        #
        # Local context:
        #   lag_steps historical snapshots for each prediction user.
        #
        # Global context:
        #   Remaining context examples sampled from recent snapshots.
        #
        # The local examples appear first.
        n_global = n_ctx - lag_steps * n_pred

        ctx_users, ctx_anchors = select_context(
            pred_users,
            now,
            HORIZON,
            lag_steps,
            n_global,
            n_users,
            generator=generator
        )

        # Append prediction users after all context users.
        users = torch.cat(
            [ctx_users, pred_users],
            dim=0
        )

        # Historical examples use their selected anchor days.
        # Prediction examples all use the current prediction time.
        pred_anchors = torch.full(
            (n_pred,),
            now,
            dtype=torch.long
        )

        anchors = torch.cat(
            [ctx_anchors, pred_anchors],
            dim=0
        )

        # Step 4: Compute labels using the original, complete database.
        #
        # This must happen before link removal.
        #
        # A positive churn label here means that the user has no
        # events during the prediction horizon.
        y = count_query(
            db,
            users,
            anchors,
            start=0,
            end=HORIZON,
            op="=",
            value=0
        )

    else:

        # -----------------------------------------------------
        # Co-occurrence task: generate adversarial user pairs.
        # -----------------------------------------------------

        # Generate one positive-negative twin pair for every
        # two examples in the complete episode.
        #
        # Users are created in the order:
        #   0, 1, 2, 3, ...
        #
        # Since n_ctx and n_pred are both even, context and
        # prediction boundaries never separate a twin pair.
        db, y = cooccurrence_database(
            total_examples // 2,
            BUDGET,
            N_DAYS,
            generator=generator
        )

        # Use all generated users in their original order.
        users = torch.arange(
            total_examples,
            dtype=torch.long
        )

        # All co-occurrence examples use the same anchor day.
        anchors = torch.full(
            (total_examples,),
            N_DAYS,
            dtype=torch.long
        )

    # ---------------------------------------------------------
    # 3. Optionally remove event rows from the model's view.
    # ---------------------------------------------------------

    if drop_links > 0.0:

        # Independently sample one random value per event row.
        #
        # Rows are retained when the random value is greater than
        # or equal to drop_links.
        #
        # All randomness comes from the supplied generator.
        n_events = db["ev_user"].shape[0]

        keep = (
            torch.rand(
                n_events,
                generator=generator
            ) >= drop_links
        )

        # Create a shallow database copy before modifying its
        # event-table tensors.
        db = db.copy()

        # Remove the same event rows from all event-table columns.
        # This preserves the alignment of event features,
        # foreign keys, and timestamps.
        db["ev_user"] = db["ev_user"][keep]
        db["ev_time"] = db["ev_time"][keep]
        db["ev_x"] = db["ev_x"][keep]

        # IMPORTANT:
        # The previously computed labels are deliberately NOT
        # recomputed after event removal.
        #
        # The model loses access to some links, but the target
        # labels continue to represent the original database.

    # ---------------------------------------------------------
    # 4. Extract the temporal one-hop subgraphs.
    # ---------------------------------------------------------

    # Build the user-level relational subgraphs using the
    # time-consistent sampler implemented in Part 1.
    #
    # Each example receives:
    #   - Its own parent feature row.
    #   - Up to BUDGET eligible child event rows.
    #   - A mask indicating which event slots are valid.
    parent, child, mask = sample_subgraphs(
        db,
        users,
        anchors,
        BUDGET
    )

    # ---------------------------------------------------------
    # 5. Construct the context/prediction indicator.
    # ---------------------------------------------------------

    # The first n_ctx examples have available historical labels.
    # The remaining n_pred examples are prediction examples.
    ctx = (
        torch.arange(total_examples) < n_ctx
    )

    # ---------------------------------------------------------
    # 6. Return the complete episode.
    # ---------------------------------------------------------

    return parent, child, mask, y, ctx

# Step 13 - pretrain
import torch.nn.functional as F


FAMILIES = ("churn", "cooc")


def stack_episodes(episodes):
    """Stack individual episodes into a batched collection of tensors.

    Args:
        episodes (list):
            List of episodes, each containing:
            parent, child, mask, y, and ctx tensors.

    Returns:
        tuple:
            Batched parent, child, mask, y, and ctx tensors.
    """

    if not episodes:
        raise ValueError("episodes must contain at least one episode.")

    parent, child, mask, y, ctx = zip(*episodes)

    return (
        torch.stack(parent, dim=0),
        torch.stack(child, dim=0),
        torch.stack(mask, dim=0),
        torch.stack(y, dim=0),
        torch.stack(ctx, dim=0)
    )


def pretrain(
    model,
    n_steps,
    batch_size=8,
    lr=2e-3,
    n_ctx=64,
    n_pred=16,
    generator=None
):
    """Pretrain TinyRFM on freshly generated relational learning episodes.

    Each training batch contains independently generated episodes from
    alternating task families: churn and co-occurrence.

    For each episode, the binary class ordering is randomly reversed
    with probability 0.5. This encourages the model to learn the
    relationship between context labels and prediction examples.

    The model is optimized using AdamW and binary cross-entropy with
    logits, calculated exclusively over prediction examples.

    Args:
        model (nn.Module):
            TinyRFM model to pretrain.

        n_steps (int):
            Number of optimization steps.

        batch_size (int, optional):
            Number of independently generated episodes per batch.
            Defaults to 8.

        lr (float, optional):
            AdamW learning rate. Defaults to 2e-3.

        n_ctx (int, optional):
            Number of context examples per episode. Defaults to 64.

        n_pred (int, optional):
            Number of prediction examples per episode. Defaults to 16.

        generator (torch.Generator, optional):
            Random number generator used for reproducible episode
            generation and class-order shuffling.

    Returns:
        list:
            Python list containing one floating-point training loss
            for every optimization step.
    """

    # Validate the training configuration.
    if n_steps < 0:
        raise ValueError("n_steps must be non-negative.")

    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if n_ctx < 0 or n_pred <= 0:
        raise ValueError(
            "n_ctx must be non-negative and n_pred must be positive."
        )

    # ---------------------------------------------------------
    # 1. Configure the model and optimizer.
    # ---------------------------------------------------------

    # Enable training mode.
    model.train()

    # Initialize AdamW with the requested learning rate.
    # All other optimizer settings use their default values.
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr
    )

    # Store one Python float loss per training step.
    losses = []

    # ---------------------------------------------------------
    # 2. Perform the pretraining optimization steps.
    # ---------------------------------------------------------

    for _ in range(n_steps):

        episodes = []

        # -----------------------------------------------------
        # 3. Generate a batch of independent training episodes.
        # -----------------------------------------------------

        for i in range(batch_size):

            # Alternate between the two task families.
            family = FAMILIES[i % 2]

            # Generate a fresh episode using the supplied generator.
            episode = make_episode(
                family,
                n_ctx,
                n_pred,
                generator=generator
            )

            # Unpack the episode.
            parent, child, mask, y, ctx = episode

            # -------------------------------------------------
            # 4. Randomly shuffle the episode's binary class order.
            # -------------------------------------------------

            # Draw one random number for this episode.
            swap = torch.rand(
                1,
                generator=generator
            ).item()

            # Reverse the binary class ordering with probability 0.5.
            #
            # Original labels: [0, 1, 0, 1]
            # Swapped labels:  [1, 0, 1, 0]
            #
            # Only the labels are transformed; the database features
            # and context/prediction masks remain unchanged.
            if swap < 0.5:
                y = 1.0 - y

            # Store the possibly transformed episode.
            episodes.append(
                (parent, child, mask, y, ctx)
            )

        # -----------------------------------------------------
        # 5. Stack the individual episodes into one batch.
        # -----------------------------------------------------

        # stack_episodes combines the individual episode tensors.
        #
        # Expected batched shapes:
        # parent: (batch_size, N, n_parent)
        # child:  (batch_size, N, K, n_child)
        # mask:   (batch_size, N, K)
        # y:      (batch_size, N)
        # ctx:    (batch_size, N)
        parent, child, mask, y, ctx = stack_episodes(episodes)

        # -----------------------------------------------------
        # 6. Generate model predictions.
        # -----------------------------------------------------

        # TinyRFM returns raw logits rather than probabilities.
        logits = model(
            parent,
            child,
            mask,
            y,
            ctx
        )

        # -----------------------------------------------------
        # 7. Calculate loss on prediction examples only.
        # -----------------------------------------------------

        # Context examples have ctx=True.
        # Prediction examples have ctx=False.
        #
        # Boolean indexing selects prediction examples across
        # every episode in the batch.
        pred_mask = ~ctx

        pred_logits = logits[pred_mask]
        pred_targets = y[pred_mask]

        # Binary cross-entropy directly from logits.
        # Default reduction='mean' averages over prediction examples.
        loss = F.binary_cross_entropy_with_logits(
            pred_logits,
            pred_targets
        )

        # Store the detached loss as a Python float.
        losses.append(float(loss.detach().item()))

        # -----------------------------------------------------
        # 8. Backpropagation and optimizer update.
        # -----------------------------------------------------

        # Clear gradients from the previous optimization step.
        optimizer.zero_grad()

        # Compute gradients.
        loss.backward()

        # Update model parameters.
        optimizer.step()

    # ---------------------------------------------------------
    # 9. Return training history.
    # ---------------------------------------------------------

    return losses

# Step 14 - ensemble_predict
def ensemble_predict(
    model,
    episode,
    n_estimators=4,
    generator=None,
    hops=1
):
    """Predict unseen examples using column-order and class-order ensembling.

    The frozen model is evaluated multiple times on the same episode.

    Estimator 0:
        Uses the original parent columns, event columns, and labels.

    Subsequent estimators:
        1. Randomly permute the parent feature columns.
        2. Randomly permute the event feature columns, keeping the
           final event-age column fixed.
        3. Randomly swap the binary class ordering with probability 0.5.
        4. Run the model and obtain prediction probabilities.
        5. Reverse the predicted probabilities if the class ordering
           was swapped.

    The final prediction is the average of all estimator probabilities.

    Args:
        model (nn.Module):
            Pretrained TinyRFM model. It is evaluated without
            gradient computation.

        episode (tuple):
            Tuple containing:
                - parent: Float tensor of shape (N, P).
                - child: Float tensor of shape (N, K, C).
                - mask: Boolean tensor of shape (N, K).
                - y: Float tensor of shape (N,).
                - ctx: Boolean tensor of shape (N,).

        n_estimators (int, optional):
            Number of forward passes used for ensembling.
            Defaults to 4.

        generator (torch.Generator, optional):
            Random number generator used for feature permutations
            and class-order shuffling.

        hops (int, optional):
            Number of graph hops used by TinyRFM.
            Defaults to 1.

    Returns:
        torch.Tensor:
            Float tensor of shape (n_pred,) containing the averaged
            prediction probabilities.

    Notes:
        The model is placed in evaluation mode and all forward passes
        run under torch.no_grad().
    """

    # Validate the number of estimators.
    if n_estimators <= 0:
        raise ValueError("n_estimators must be positive.")

    # ---------------------------------------------------------
    # 1. Unpack the episode.
    # ---------------------------------------------------------

    parent, child, mask, y, ctx = episode

    # Number of parent and child feature columns.
    n_parent_cols = parent.shape[-1]
    n_child_cols = child.shape[-1]

    # Check that the child table contains its final event-age column.
    if n_child_cols < 1:
        raise ValueError("The child table must contain an event-age column.")

    # Identify prediction examples.
    # Context examples have ctx=True; prediction examples have ctx=False.
    pred_mask = ~ctx

    # Store predictions from every estimator.
    estimator_probs = []

    # ---------------------------------------------------------
    # 2. Set the model to evaluation mode.
    # ---------------------------------------------------------

    model.eval()

    # Disable gradient computation throughout inference.
    with torch.no_grad():

        # -----------------------------------------------------
        # 3. Generate predictions using multiple estimators.
        # -----------------------------------------------------

        for e in range(n_estimators):

            # Begin with the original episode.
            parent_view = parent
            child_view = child
            y_view = y

            flip = False

            # -------------------------------------------------
            # Estimator 0: original feature and class ordering.
            # -------------------------------------------------

            # Estimators after the first one use shuffled
            # feature columns and potentially reversed classes.
            if e >= 1:

                # -------------------------------------------------
                # 3a. Randomly permute parent feature columns.
                # -------------------------------------------------

                # Generate a random permutation of all parent columns.
                parent_perm = torch.randperm(
                    n_parent_cols,
                    generator=generator
                )

                # Apply the permutation to the final feature dimension.
                parent_view = parent.index_select(
                    -1,
                    parent_perm
                )

                # -------------------------------------------------
                # 3b. Randomly permute event feature columns.
                # -------------------------------------------------

                # The last child column stores event age.
                # Only the first C - 1 columns are shuffled.
                event_perm = torch.randperm(
                    n_child_cols - 1,
                    generator=generator
                )

                # Append the original final column index.
                # This guarantees that event age always stays last.
                child_perm = torch.cat(
                    [
                        event_perm,
                        event_perm.new_tensor([n_child_cols - 1])
                    ]
                )

                # Apply the event-column permutation.
                child_view = child.index_select(
                    -1,
                    child_perm
                )

                # -------------------------------------------------
                # 3c. Randomly reverse the binary class ordering.
                # -------------------------------------------------

                # Draw one random value for the current estimator.
                flip = bool(
                    torch.rand(
                        1,
                        generator=generator
                    ).item() < 0.5
                )

                # Reverse all labels if the class order is swapped.
                #
                # Original:
                #   0 -> 1
                #   1 -> 0
                #
                # Context labels will be used in the forward pass,
                # while prediction labels remain hidden by ctx.
                if flip:
                    y_view = 1.0 - y

            # -----------------------------------------------------
            # 4. Add a batch dimension and run TinyRFM.
            # -----------------------------------------------------

            # Convert the individual episode into a batch of size 1.
            logits = model(
                parent_view.unsqueeze(0),
                child_view.unsqueeze(0),
                mask.unsqueeze(0),
                y_view.unsqueeze(0),
                ctx.unsqueeze(0),
                hops=hops
            )

            # -----------------------------------------------------
            # 5. Convert prediction logits into probabilities.
            # -----------------------------------------------------

            # Remove the batch dimension and retain prediction examples.
            #
            # Shape: (n_pred,)
            probs = torch.sigmoid(
                logits.squeeze(0)[pred_mask]
            )

            # -----------------------------------------------------
            # 6. Restore the original class ordering.
            # -----------------------------------------------------

            # If labels were inverted before inference, the resulting
            # probabilities must also be inverted.
            if flip:
                probs = 1.0 - probs

            # Save this estimator's probability vector.
            estimator_probs.append(probs)

    # ---------------------------------------------------------
    # 7. Average predictions across all estimators.
    # ---------------------------------------------------------

    # Shape before averaging:
    # (n_estimators, n_pred)
    #
    # Final shape:
    # (n_pred,)
    return torch.stack(
        estimator_probs,
        dim=0
    ).mean(dim=0)

