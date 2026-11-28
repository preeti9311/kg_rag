
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterable, List, Tuple

# Knowledge Graph Triple: (subject, relation, object)
Triple = Tuple[str, str, str]


@dataclass
class EntityInfo:
    id: str
    name: str
    description: str = ""
    types: List[str] = field(default_factory=list)
    relations: List[str] = field(default_factory=list)


class KGAdapter(ABC):
    name: str

    @abstractmethod
    def aliases(self) -> Iterable[Tuple[str, str]]:
        """yield (entity_id, alias_string) -> used to build the FAISS index"""

    @abstractmethod
    def entity_info(self, eid: str) -> EntityInfo:
        ...

    @abstractmethod
    def neighbors(self, eid: str) -> List[Triple]:
        """1-hop edges (both directions), with duplicate relations left raw"""

    @abstractmethod
    def degree(self, eid: str) -> int:
        """used for the Centrality term"""

    def label(self, eid: str) -> str:
        return self.entity_info(eid).name
