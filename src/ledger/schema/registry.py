"""Schema registry (spec §2.2 step 2, §4.1).

Validates observations against the common schema, tracks schema versions,
and canonicalizes units/timezones. The schema is the source of truth; the
protobuf/Arrow definitions land with MVP item 5 — this module is the Python
choke point until codegen exists.
"""

from __future__ import annotations

from dataclasses import dataclass

from ledger.schema.observation import SCHEMA_VERSION, Observation

__all__ = ["SchemaRegistry", "SchemaViolation", "ValidationReport"]


class SchemaViolation(ValueError):
    """An observation failed schema validation. Rejected, not stored."""


@dataclass(frozen=True, kw_only=True, slots=True)
class ValidationReport:
    checked: int
    schema_version: str = SCHEMA_VERSION


class SchemaRegistry:
    """Registry of known data types + schema versions (spec §4.1).

    Promotion path for new fields: ``extensions`` -> experimental field ->
    standard field. Unknown payload types are preserved (GenericPayload),
    never dropped — forward compatibility across Ledger versions and across
    sibling projects (Stratum) speaking the same envelope.
    """

    def supported_major(self) -> str:
        return SCHEMA_VERSION.split(".")[0]

    def validate(self, observation: Observation) -> Observation:
        """Envelope-level validation beyond the dataclass invariants."""
        major = observation.schema_version.split(".")[0]
        if major != self.supported_major():
            raise SchemaViolation(
                f"observation speaks schema major {major!r}; this build speaks "
                f"{self.supported_major()!r} (spec §4.1 semantic versioning)"
            )
        return observation
