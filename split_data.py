# Splitting each capture by time.
# The earliest records are used for training and the later ones for testing.
# Between two parts we leave a gap, so no record's history window
# can reach back into the part before it.

import numpy as np

# train + val + server = 70%. Each test set is 10%.
PART_NAMES = ["train", "val", "server", "test1", "test2", "test3"]
PART_SHARES = [0.60, 0.05, 0.05, 0.10, 0.10, 0.10]

# 60 s history + 11 s look-ahead + 5 s for labels = 76 s. We use 90 s.
GAP_SECONDS = 90
UNUSED = -1

# Captures with less attack time than this are too short for six parts.
SHORT_CAPTURE_SECONDS = 1800
MAX_POINTS = 400


def build_timeline(chain, age):
    # Put the chains of one capture one after another on a single timeline.
    # The dataset already separates chains and resets its state between them,
    # so we place them far apart.
    time = np.zeros(len(chain))
    offset = 0.0
    for c in np.unique(chain):
        inside = chain == c
        time[inside] = age[inside] - age[inside].min() + offset
        offset = time[inside].max() + 10 * GAP_SECONDS
    return time


def active_seconds(guide_time):
    # How long the attack lasted, not counting idle time.
    steps = np.diff(guide_time)
    return steps[steps < GAP_SECONDS].sum()


def choose_points(guide_time):
    # Candidate places to end a part. Natural breaks are always included.
    n = len(guide_time)
    even = np.linspace(1, n, min(n, MAX_POINTS)).astype(int)
    breaks = np.where(np.diff(guide_time) >= GAP_SECONDS)[0] + 1
    if len(breaks) > MAX_POINTS:
        breaks = breaks[np.linspace(0, len(breaks) - 1, MAX_POINTS).astype(int)]
    return np.unique(np.concatenate([even, breaks]))


def find_blocks(guide_time, shares, usable):
    # Search for the blocks whose sizes best match the wanted shares.
    # Returns a list of (first index, end index) in guide_time.
    n = len(guide_time)
    ends = choose_points(guide_time)
    # After a block ends, the next block starts once the gap has passed.
    next_start = np.searchsorted(guide_time, guide_time[ends - 1] + GAP_SECONDS)
    num_points = len(ends)
    num_parts = len(shares)

    # best[k][j] = lowest cost when part k ends at point j
    best = np.full((num_parts, num_points), np.inf)
    back = np.zeros((num_parts, num_points), dtype=int)

    def cost(size, dropped, share):
        miss = size / usable - share
        return (miss ** 2) / share + 0.1 * dropped / n

    best[0] = cost(ends, 0, shares[0])
    for k in range(1, num_parts):
        for i in range(num_points):
            if best[k - 1][i] == np.inf:
                continue
            size = ends - next_start[i]
            dropped = next_start[i] - ends[i]
            total = best[k - 1][i] + cost(size, dropped, shares[k])
            total[size <= 0] = np.inf
            better = total < best[k]
            best[k][better] = total[better]
            back[k][better] = i

    j = num_points - 1
    if best[-1][j] == np.inf:
        return None
    blocks = []
    for k in range(num_parts - 1, -1, -1):
        i = back[k][j]
        start = next_start[i] if k > 0 else 0
        blocks.append((start, ends[j]))
        j = i
    return blocks[::-1]


def search_blocks(guide_time, shares):
    # Run the search twice. The second run knows how many records
    # are left after the gaps are removed.
    usable = len(guide_time)
    blocks = find_blocks(guide_time, shares, usable)
    if blocks is None:
        return None
    usable = sum(end - start for start, end in blocks)
    return find_blocks(guide_time, shares, usable)


def label_blocks(time, guide_time, blocks, parts):
    # Give every record of the capture the part of its time block.
    part = np.full(len(time), UNUSED, dtype=np.int8)
    for b, (start, end) in enumerate(blocks):
        low = guide_time[start] if b > 0 else -np.inf
        high = guide_time[end - 1] if b < len(blocks) - 1 else np.inf
        part[(time >= low) & (time <= high)] = parts[b]

        # Benign records between two blocks can join a block
        # as long as the gap is kept.
        if b < len(blocks) - 1:
            following = guide_time[blocks[b + 1][0]]
            extra = (time > high) & (time <= following - GAP_SECONDS)
            part[extra] = parts[b]
    return part


def layouts_for(guide_time):
    # Long captures use all six parts. Short captures cannot afford
    # five gaps, so each one fills only some of the parts.
    if active_seconds(guide_time) >= SHORT_CAPTURE_SECONDS:
        return [list(range(6))]

    layouts = [list(range(6))]
    test_options = [[3, 4, 5], [3, 4], [4, 5], [3, 5], [3], [4], [5]]
    for hold in ([1, 2], [1], [2]):
        for tests in test_options:
            layout = [0] + hold + tests
            if layout not in layouts:
                layouts.append(layout)
    return layouts


def wanted_shares(layout):
    # Keep 70% on the training side and 30% for testing.
    shares = np.array([PART_SHARES[p] for p in layout])
    side = np.array([p < 3 for p in layout])
    shares[side] *= 0.7 / shares[side].sum()
    shares[~side] *= 0.3 / shares[~side].sum()
    return shares


def split_all(capture, chain, age, y, num_captures):
    part = np.full(len(y), UNUSED, dtype=np.int8)
    timeline = np.zeros(len(y))
    class_totals = np.zeros((int(y.max()) + 1, 6))

    groups = [np.where(capture == c)[0] for c in range(num_captures)]
    groups = [g for g in groups if len(g) > 0]
    # Do the big captures first.
    groups.sort(key=lambda g: -np.sum(y[g] != 0))

    for rows in groups:
        time = build_timeline(chain[rows], age[rows])
        timeline[rows] = time
        labels = y[rows]

        # Place the cuts using this capture's attack records.
        main_class = int(labels.max())
        guide_time = np.sort(time[labels == main_class])
        totals = class_totals[main_class]

        best_choice = None
        best_score = np.inf
        for layout in layouts_for(guide_time):
            blocks = search_blocks(guide_time, wanted_shares(layout))
            if blocks is None:
                continue
            counts = np.zeros(6)
            for p, (start, end) in zip(layout, blocks):
                counts[p] = end - start

            # Prefer layouts that keep the class balanced, lose few
            # records and cover more parts.
            after = totals + counts
            score = np.sum((after / after.sum() - PART_SHARES) ** 2 / PART_SHARES)
            score += 0.2 * (1 - counts.sum() / len(guide_time))
            score += 0.01 * (6 - len(layout))
            if score < best_score:
                best_score = score
                best_choice = (blocks, layout, counts)

        if best_choice is None:
            # Too short to split safely, so it is used for training only.
            part[rows] = 0
            totals[0] += len(guide_time)
            continue

        blocks, layout, counts = best_choice
        part[rows] = label_blocks(time, guide_time, blocks, layout)
        totals += counts

    return part, timeline
