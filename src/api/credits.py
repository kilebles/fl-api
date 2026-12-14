"""HTTP endpoints for credits balance, packages, service charging, refunds, and admin ledger."""

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from src.api.auth import AdminCaller, LoggedUser
from src.credits.service import CreditsService

credits_router = APIRouter(prefix="/api/credits", tags=["credits"])
admin_credits_router = APIRouter(prefix="/api/admin/credits", tags=["admin-credits"])


def get_credits(request: Request) -> CreditsService:
    return request.app.state.credits


Credits = Annotated[CreditsService, Depends(get_credits)]


class CreditPackageOut(BaseModel):
    id: str
    credits: int
    price_usd: int


class CreditTransactionOut(BaseModel):
    id: str
    user_id: str
    amount: float
    balance_after: float
    kind: str
    ref_id: str | None = None
    reason: str
    created_at: datetime
    username: str | None = None


class CreditsMeOut(BaseModel):
    credits_balance: float
    rate_per_minute: float
    packages: list[CreditPackageOut]
    transactions: list[CreditTransactionOut]


class CreditChargeIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    amount: float = Field(gt=0, le=100_000)
    ref_id: str = Field(min_length=1, max_length=120)
    reason: str = Field(default="", max_length=240)


class CreditChargeOut(BaseModel):
    id: str
    user_id: str
    amount: float
    charged: float
    balance_after: float
    credits_balance: float
    ref_id: str | None = None
    deduplicated: bool = False


class CreditRefundIn(BaseModel):
    ref_id: str = Field(min_length=1, max_length=100)
    reason: str = Field(default="", max_length=240)


class CreditRefundOut(BaseModel):
    refunded: bool
    already_refunded: bool
    amount: float
    user_id: str | None = None
    credits_balance: float | None = None


class AdminCreditsStatsOut(BaseModel):
    total_balances: float
    total_topups: float
    total_charged: float
    total_refunded: float
    rate_per_minute: float


class AdminCreditsOut(BaseModel):
    stats: AdminCreditsStatsOut
    transactions: list[CreditTransactionOut]


@credits_router.get("/me")
async def get_my_credits(principal: LoggedUser, credits: Credits) -> CreditsMeOut:
    assert principal.user is not None
    data = await credits.get_user_summary(principal.user.id)
    return CreditsMeOut(**data)


@credits_router.post("/charge")
async def charge_credits(body: CreditChargeIn, _admin: AdminCaller, credits: Credits) -> CreditChargeOut:
    res = await credits.charge(
        user_id=body.user_id,
        amount=body.amount,
        ref_id=body.ref_id,
        reason=body.reason,
    )
    return CreditChargeOut(**res)


@credits_router.post("/refund")
async def refund_credits(body: CreditRefundIn, _admin: AdminCaller, credits: Credits) -> CreditRefundOut:
    res = await credits.refund(ref_id=body.ref_id, reason=body.reason)
    return CreditRefundOut(**res)


@admin_credits_router.get("")
async def admin_credits_overview(
    _admin: AdminCaller,
    credits: Credits,
    limit: int = Query(default=100, ge=1, le=500),
) -> AdminCreditsOut:
    data = await credits.admin_overview(limit=limit)
    return AdminCreditsOut(**data)
