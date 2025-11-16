from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

@dataclass
class MatchResult:
    frame_idx: int
    timestamp: float
    method: str
    score: float
    metadata: Dict[str, Any]
    out_image_path: Optional[str] = None