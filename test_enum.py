from enum import Enum
from functools import total_ordering

@total_ordering
class AlertLevel(Enum):
    GREEN = 'SAFE'
    YELLOW = 'CAUTION'
    ORANGE = 'WARNING'
    RED = 'DANGER'
    
    def __lt__(self, other):
        if self.__class__ is other.__class__:
            order = {self.GREEN: 0, self.YELLOW: 1, self.ORANGE: 2, self.RED: 3}
            return order[self] < order[other]
        return NotImplemented

print(max(AlertLevel.GREEN, AlertLevel.RED))
