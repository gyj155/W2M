"""Balance each global batch across ranks and prefetch microbatches."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor


def balance_indices(indices, costs, world, micro=1):
    if len(indices) % (world * micro):
        raise ValueError("Unequal per-rank sample count")
    groups = [indices[i : i + micro] for i in range(0, len(indices), micro)]
    quota = len(groups) // world
    loads = [0.0] * world
    assigned = [[] for _ in range(world)]
    weights = [sum(float(costs[i]) for i in group) for group in groups]
    for j in sorted(range(len(groups)), key=lambda j: (-weights[j], j)):
        rank = min(
            (r for r in range(world) if len(assigned[r]) < quota),
            key=lambda r: (loads[r], r),
        )
        assigned[rank].append(groups[j])
        loads[rank] += weights[j]
    return [i for j in range(quota) for r in range(world) for i in assigned[r][j]]


class PreparedBatches:
    def __init__(self, prepare, groups, depth=2):
        self.prepare = prepare
        self.groups = iter(groups)
        self.pending = deque()
        self.pool = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="grounded-input"
        )
        for _ in range(depth):
            self.submit()

    def submit(self):
        group = next(self.groups, None)
        if group is not None:
            self.pending.append(self.pool.submit(self.prepare, group))

    def __iter__(self):
        return self

    def __next__(self):
        if not self.pending:
            raise StopIteration
        result = self.pending.popleft().result()
        self.submit()
        return result

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)
