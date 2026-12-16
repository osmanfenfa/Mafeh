"""Customer wallet app. Customers see Completed / Under review only - never scores or FRAUD."""
from __future__ import annotations

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse

from app import database, wallet
from app.config import settings
from app.web_routes import templates

router = APIRouter(prefix="/app")


def _customer(request: Request) -> "dict | None":
    customer_id = request.session.get("customer_id")
    return database.get_customer(customer_id) if customer_id else None


def _page(request: Request, template: str, status_code: int = 200, **extra):
    return templates.TemplateResponse(request, template, {"request": request, "app_name": settings.APP_NAME,
                                                          "kinds": wallet.KINDS, **extra}, status_code=status_code)


def _signed_in(request: Request):
    try:
        customer = _customer(request)
    except database.DatabaseUnavailableError:
        return None, _page(request, "login.html", 503, error="The wallet is not available right now.")
    return customer, None if customer else RedirectResponse(url="/login", status_code=303)


@router.get("", response_class=HTMLResponse)
def wallet_home(request: Request):
    customer, stop = _signed_in(request)
    return stop or _page(request, "c_wallet.html", customer=customer,
                         transactions=database.customer_transactions(customer["id"], 10),
                         notices=len(database.notifications(customer["id"])))


@router.api_route("/pay/{kind}", methods=["GET", "POST"], response_class=HTMLResponse)
async def transact_page(request: Request, kind: str):
    customer, stop = _signed_in(request)
    if stop:
        return stop
    if kind not in wallet.KINDS:
        return RedirectResponse(url="/app", status_code=303)
    if request.method == "GET":
        return _page(request, "c_send.html", customer=customer, kind=kind, values={})
    form = dict(await request.form())
    try:
        txn = wallet.transact(customer["id"], kind, form.get("amount"), form.get("counterparty", ""), form.get("pin", ""))
    except (ValueError, database.DatabaseUnavailableError) as exc:
        message = str(exc) if isinstance(exc, ValueError) else "Something went wrong. Your money was not moved."
        return _page(request, "c_send.html", 400, customer=customer, kind=kind, values=form, error=message)
    return RedirectResponse(url=f"/app/receipt/{txn['id']}", status_code=303)


@router.get("/receipt/{txn_id}", response_class=HTMLResponse)
def receipt(request: Request, txn_id: int):
    customer, stop = _signed_in(request)
    if stop:
        return stop
    txn = next((t for t in database.customer_transactions(customer["id"], 200) if t["id"] == txn_id and t["customer_id"] == customer["id"]), None)
    return _page(request, "c_receipt.html", customer=customer, txn=txn) if txn else RedirectResponse("/app", 303)


@router.get("/transactions", response_class=HTMLResponse)
def transactions_page(request: Request):
    customer, stop = _signed_in(request)
    return stop or _page(request, "c_transactions.html", customer=customer,
                         transactions=database.customer_transactions(customer["id"], 200))


@router.api_route("/notifications", methods=["GET", "POST"], response_class=HTMLResponse)
async def notifications_page(request: Request):
    customer, stop = _signed_in(request)
    if stop:
        return stop
    if request.method == "POST":
        try:
            database.report_transaction(customer["id"], int((await request.form()).get("txn_id", 0)))
        except ValueError:
            pass
        return RedirectResponse(url="/app/notifications", status_code=303)
    sent = [t for t in database.customer_transactions(customer["id"], 20) if t["customer_id"] == customer["id"]]
    return _page(request, "c_notify.html", customer=customer, notices=database.notifications(customer["id"]),
                 transactions=sent)


@router.get("/login")
def old_login(request: Request):
    return RedirectResponse(url="/login", status_code=303)


@router.post("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=303)


@router.api_route("/register", methods=["GET", "POST"], response_class=HTMLResponse)
async def register_page(request: Request):
    if request.method == "GET":
        return _page(request, "signup.html", values={})
    form = dict(await request.form())
    try:
        customer_id = wallet.register(form.get("phone", ""), form.get("name", ""), form.get("pin", ""))
    except (ValueError, database.DatabaseUnavailableError) as exc:
        message = str(exc) if isinstance(exc, ValueError) else "Sign up is not available right now. Please try again shortly."
        return _page(request, "signup.html", 400, error=message, values=form)
    request.session.clear()
    request.session["customer_id"] = customer_id
    return RedirectResponse(url="/app", status_code=303)
