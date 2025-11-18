from dataclasses import dataclass


@dataclass
class SplitNode:
    feature: int
    threshold: float
    left_child: "SplitNode | GuessNode | None" = None
    right_child: "SplitNode | GuessNode | None" = None

    def predict(self, group):
        if group[self.feature] < self.threshold:
            return self.left_child.predict(group)
        else:
            return self.right_child.predict(group)


@dataclass
class GuessNode:
    classification: int

    # noinspection PyUnusedLocal
    def predict(self, group):
        return self.classification
