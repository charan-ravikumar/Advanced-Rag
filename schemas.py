# ============================================
# IMPORTS
# ============================================

from typing import Any

from pydantic import BaseModel, Field

# ============================================
# INGESTION MODELS
# ============================================

class Section(BaseModel):

    content: str

    section_title: str = ""

    metadata: dict[str, Any] = Field(
        default_factory=dict
    )


class Document(BaseModel):

    content: str

    metadata: dict[str, Any] = Field(
        default_factory=dict
    )

    sections: list[Section] = Field(
        default_factory=list
    )


class Chunk(BaseModel):

    content: str

    metadata: dict[str, Any] = Field(
        default_factory=dict
    )
