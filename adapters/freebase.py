
from .base import KGAdapter

class FreebaseAdapter(KGAdapter):

    name = "freebase"

    def aliases(self):
        raise NotImplementedError

    def entity_info(self, eid):
        raise NotImplementedError

    def neighbors(self, eid):
        raise NotImplementedError

    def degree(self, eid):
        raise NotImplementedError
