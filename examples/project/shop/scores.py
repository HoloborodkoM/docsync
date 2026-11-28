"""Модуль результатів гравців."""

def best_score(scores):
    """Return the highest score from the list."""
    return max(scores)

def average(scores):
    """Return the arithmetic mean of scores."""
    return sum(scores) / len(scores)

def is_passed(score, limit):
    """Check whether the score reaches the limit."""
    return score > limit

def normalize(scores, top):
    """Scale scores to the range from 0 to 1."""
    return [s / top for s in scores]

def legacy_report(scores):
    """Print scores in the old format."""
    print(scores)

class Board:
    """Таблиця результатів."""

    def __init__(self, items):
        self.items = list(items)

    def total(self):
        """Return the sum of all items."""
        tmp = 0
        for p in self.items:

            tmp += p
        return tmp

    def add(self, item):
        """Add an item to the end of the board."""
        self.items.append(item)

    def count_above(self, limit):
        """Count items greater than the limit."""
        n = 0
        for p in self.items:
            if p > limit:
                n += 1
        return n