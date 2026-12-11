#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Descriptive metadata of a sample ledger: who created the data, under which license, and its identifiers."""

import re
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

import autoemx.config.defaults as dflt

# ORCID iD: four groups of four digits, the last character being a digit or X (checksum)
_ORCID_PATTERN = re.compile(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]")
_ORCID_URL_PREFIX = "https://orcid.org/"


class Creator(BaseModel):
    """A person who created the data of a sample ledger."""

    name: str
    # ORCID iD, stored without the https://orcid.org/ prefix
    orcid: Optional[str] = None
    affiliation: Optional[str] = None

    model_config = ConfigDict(extra="forbid")

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        name = str(value).strip()
        if not name:
            raise ValueError("Creator name cannot be empty")
        return name

    @field_validator("orcid")
    @classmethod
    def validate_orcid(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        orcid = str(value).strip().upper().removeprefix(_ORCID_URL_PREFIX.upper())
        if not orcid:
            return None
        if not _ORCID_PATTERN.fullmatch(orcid):
            raise ValueError(f"'{value}' is not an ORCID iD (expected e.g. '0000-0002-1825-0097')")
        return orcid


class DatasetMetadata(BaseModel):
    """Descriptive metadata of a sample ledger, which does not affect any result.

    New ledgers take creators and license from ``defaults.dataset_creators`` and ``defaults.dataset_license``
    unless given explicitly. Ledgers created before this metadata existed have none (their creators are unknown).
    """

    creators: List[Creator] = Field(default_factory=list)
    # SPDX license identifier, e.g. 'CC-BY-4.0'; None when no license is stated
    license: Optional[str] = None
    description: Optional[str] = None
    # Persistent identifiers given to the data, e.g. the DOI of a repository deposit
    identifiers: List[str] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid")

    @field_validator("license", "description")
    @classmethod
    def validate_optional_text(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return str(value).strip() or None

    @field_validator("identifiers")
    @classmethod
    def validate_identifiers(cls, values: List[str]) -> List[str]:
        return list(dict.fromkeys(str(v).strip() for v in values if str(v).strip()))

    @classmethod
    def from_defaults(cls) -> "DatasetMetadata":
        """Metadata of a new ledger, from the current values of defaults.dataset_creators and dataset_license."""
        return cls(creators=list(dflt.dataset_creators), license=dflt.dataset_license)
