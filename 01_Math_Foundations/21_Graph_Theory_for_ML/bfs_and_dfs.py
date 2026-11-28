from collections import deque


def bfs(graph, start):
    visited = set()
    order = []
    distances = {}

    queue = deque([(start, 0)])

    visited.add(start)

    while queue:
        node, dist = queue.popleft()
        order.append(node)
        distances[node] = dist

        for neighbor in graph.neighbors(node):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append((neighbor, dist + 1))

    return order, distances

def dfs(graph, start):
    visited = set()
    order = []
    stack = [start]

    while stack:
        node = stack.pop()

        if node in visited:
            continue

        visited.add(node)
        order.append(node)

        for neighbor in reversed(graph.neighbors(node)):
            if neighbor not in visited:
                stack.append(neighbor)

    return order
