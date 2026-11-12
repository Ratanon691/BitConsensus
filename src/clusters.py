from dataclasses import dataclass, field
from typing import List

@dataclass(slots = True)
class BaseCluster:
    #---identity---
    base_cluster_id: int = -1

    #---document state---
    doc_ids_list: List[int] = field(default_factory=list)
    secondary_doc_ids_list: List[int] = field(default_factory=list)

