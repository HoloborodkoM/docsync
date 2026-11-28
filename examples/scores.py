"""Приклад модуля для перевірки парсера (рисунок 2.7)."""

def best_score(scores):
    """Return the highest score from the list."""
    # найбільше значення
    return max(scores)

class Board:
    """Таблиця результатів."""

    def __init__(self, items):
        self.items = list(items)

    @staticmethod
    def make(a: int, b=2, *args, c: str = "x", **kw) -> "Board":
        return Board([a, b, *args])

    def total(self):
        tmp = 0
        for p in self.items:
            tmp += p
        return tmp