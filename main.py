"""Exact minimum spanning tree total, fast.

Reads the only graph in /input/<id>.in and writes one integer to
/output/<id>.out: the weight of a minimum spanning tree, or -1 when the
graph is disconnected. Weights are Python integers throughout, so totals
past 2**63 stay exact. Standard library only.

Method: Kruskal. The edge count here (at most 100,000, against at most
50,000 vertices) makes sorting the edges in C and walking them once with a
union-find cheaper than building adjacency lists for Prim, whose heap also
pushes most edges (measured about twice as slow on graph shapes from dense
to a long chain). The walk stops as soon as the tree is complete.

Two measured choices matter most. Parsing dominates a plain solver, and
the standard library's JSON scanner reads plain decimal integers in C
about twice as fast as split() plus int() per token, so the separators
become commas and the whole file is one JSON array of integers; the input
format (unsigned decimal, one space or LF between numbers, LF at the end)
makes that exact, and JSON integers are Python integers, so weights up to
2**62 - 1 lose nothing. And the edges are ordered by weight alone, stably,
through their indices: sorting (weight, u, v) tuples also orders equal
weights by endpoint, which on a graph of few distinct weights walks nearly
every light edge incident to low-numbered vertices before the tree can
finish, and measured three times slower there than a stable weight sort.
"""

from json import loads
from os import listdir

COMMAS = bytes.maketrans(b" \n", b",,")


def solve(data):
    # The trailing LF became a comma; a final 0 closes the array and lands
    # past the last edge, where the column slices below never pair it up.
    numbers = loads(b"[" + data.translate(COMMAS) + b"0]")
    n, m = numbers[0], numbers[1]
    if n == 1:
        return 0
    if m < n - 1:
        return -1
    starts = numbers[2:-1:3]  # -1 drops the closing 0 noted above
    ends = numbers[3::3]
    weights = numbers[4::3]
    if m <= 3 * n:
        # Sparse graphs are where a vertex on no edge is plausible, and
        # one C-level set pass then saves the whole sort and walk; on a
        # dense graph the pass would cost more than it can ever save.
        seen = set(starts)
        seen.update(ends)
        if len(seen) < n:
            return -1
    edges = sorted(range(m), key=weights.__getitem__)
    parent = list(range(n))
    size = [1] * n
    total = 0
    needed = n - 1
    for edge in edges:
        u = starts[edge]
        v = ends[edge]
        root_u = parent[u]
        root_v = parent[v]
        if root_u == root_v:
            # One shared parent (a loop included) means one component;
            # this rejects most surplus edges without either find.
            continue
        while parent[root_u] != root_u:
            root_u = parent[root_u]
        parent[u] = root_u
        while parent[root_v] != root_v:
            root_v = parent[root_v]
        parent[v] = root_v
        if root_u == root_v:
            continue
        # Union by size keeps the trees shallow even when the light edges
        # arrive along a long chain, in either direction.
        if size[root_u] < size[root_v]:
            root_u, root_v = root_v, root_u
        parent[root_v] = root_u
        size[root_u] += size[root_v]
        total += weights[edge]
        needed -= 1
        if not needed:
            return total
    return -1


def main():
    name = listdir("/input")[0]
    with open("/input/" + name, "rb") as handle:
        answer = solve(handle.read())
    with open("/output/" + name[:-3] + ".out", "w") as handle:
        handle.write(str(answer) + "\n")


if __name__ == "__main__":
    main()
