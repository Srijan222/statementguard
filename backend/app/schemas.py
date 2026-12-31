"""Strict Pydantic v2 data contracts for StatementGuard.

Financial figures use ``decimal.Decimal`` exclusively — never Python ``float``.
Coordinates are normalized top-left ``[x0, y0, x1, y1]`` clamped to ``0.0..1.0``.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


class BBox(BaseModel):
    model_config = ConfigDict(frozen=True)

    page: int = Field(ge=1)
    x0: float
    y0: float
    x1: float
    y1: float

    @field_validator("x0", "y0", "x1", "y1", mode="before")
    @classmethod
    def clamp_coord(cls, v: float) -> float:
        return round(_clamp01(v), 5)

    @model_validator(mode="after")
    def ensure_ordered(self) -> "BBox":
        x0, x1 = (self.x0, self.x1) if self.x0 <= self.x1 else (self.x1, self.x0)
        y0, y1 = (self.y0, self.y1) if self.y0 <= self.y1 else (self.y1, self.y0)
        object.__setattr__(self, "x0", x0)
        object.__setattr__(self, "y0", y0)
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y1", y1)
        return self


class ClonePairSchema(BaseModel):
    page: int = Field(ge=1)
    src: BBox
    dst: BBox
    score: int = 0


class PageAsset(BaseModel):
    page: int = Field(ge=1)
    width: int = Field(ge=1)
    height: int = Field(ge=1)
    image_url: str
    ela_url: Optional[str] = None
    srm_url: Optional[str] = None
    ghost_url: Optional[str] = None
    neural_url: Optional[str] = None
    adcd_url: Optional[str] = None
    unet_url: Optional[str] = None
    ela_max_z: float = 0.0
    ela_mean_residual: float = 0.0
    neural_max_prob: float = 0.0
    clone_count: int = 0


class TransactionRow(BaseModel):
    row_id: str
    page: int = Field(ge=1)
    date: str
    description: str
    debit: Decimal = Decimal("0.00")
    credit: Decimal = Decimal("0.00")
    balance: Decimal = Decimal("0.00")
    bbox: BBox
    reconciled: bool = True
    # Optional per-column bboxes for precision clicking/L1/L2 targeting
    debit_bbox: Optional[BBox] = None
    credit_bbox: Optional[BBox] = None
    balance_bbox: Optional[BBox] = None
    # Optional sub-account identifier for multi-account/multi-currency statements (e.g. HKD/USD)
    account_id: Optional[str] = None


class Anomaly(BaseModel):
    id: str
    layer: Literal["L1_PDF", "L2_VISUAL", "L3_MATH", "L4_DOMAIN"]
    severity: Literal["info", "warn", "critical"]
    title: str
    detail: str
    bbox: Optional[BBox] = None


class LayerResult(BaseModel):
    layer: str
    status: Literal["pass", "warn", "flag", "na"]
    score: int = Field(ge=0, le=100)
    latency_ms: int = Field(ge=0)
    summary: str
    anomalies: list[Anomaly] = Field(default_factory=list)


class SpreadMetric(BaseModel):
    key: str
    label: str
    value: str
    status: Literal["ok", "warn", "flag"]
    citations: list[BBox] = Field(default_factory=list)
    raw_value: Optional[str] = None


class ChaseState(BaseModel):
    application_id: str
    status: Literal["COMPLETE", "AWAITING_STIP", "ESCALATED"]
    missing_slots: list[str] = Field(default_factory=list)
    messages: dict[Literal["en", "taglish", "es"], str] = Field(default_factory=dict)
    audit_log: list[str] = Field(default_factory=list)
    drafted_by: str = "deterministic-template"


class EvalMetrics(BaseModel):
    reconciliation_rate: float = Field(ge=0.0, le=1.0)
    continuity_ok: bool
    citation_coverage: float = Field(ge=0.0, le=1.0)
    total_latency_ms: int = Field(ge=0)
    latency_per_page_ms: int = Field(ge=0)
    est_cost_per_1k_pages_usd: float = Field(ge=0.0)


class AnalysisResponse(BaseModel):
    application_id: str
    verdict: str
    risk_score: int = Field(ge=0, le=100)
    pages: list[PageAsset]
    transactions: list[TransactionRow]
    layers: list[LayerResult]
    spread_metrics: list[SpreadMetric]
    chase_state: ChaseState
    eval_metrics: EvalMetrics
    document_name: str = ""
    file_type: Literal["pdf", "image"] = "pdf"
    monthly_debt_service: Decimal = Decimal("4500.00")
    hardware_mode: str = "cpu"
    active_plugins: list[str] = Field(default_factory=list)
    copy_move_pairs: list[ClonePairSchema] = Field(default_factory=list)


class PresetInfo(BaseModel):
    id: Literal["A", "B", "C", "D"]
    name: str
    filename: str
    file_type: Literal["pdf", "image"]
    expected_verdict: str
    description: str
