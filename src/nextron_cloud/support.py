from __future__ import annotations

from typing import TYPE_CHECKING

from .types import SupportTicket

if TYPE_CHECKING:
    from ._client import NexTron


class Support:
    """Ask NexCloud for help. A request has a thread: NexCloud replies there and by email to the person who made the
    API key (or opened it in the console). Status: `open` (NexCloud's turn), `answered` (yours), `closed`."""

    def __init__(self, client: NexTron):
        self._client = client

    def create(self, *, subject: str, body: str, run_id: str | None = None) -> SupportTicket:
        """Open a request; `run_id` (a job, Serverless RL or inference run) lets us look at it straight away."""
        request = {"subject": subject, "body": body} | ({"run_id": run_id} if run_id else {})
        return SupportTicket.model_validate(self._client._post("/v1/support", request))

    def list(self) -> list[SupportTicket]:
        """The organisation's requests, latest activity first (without their messages)."""
        return [SupportTicket.model_validate(x) for x in self._client._get("/v1/support")]

    def get(self, ticket_id: str) -> SupportTicket:
        return SupportTicket.model_validate(self._client._get(f"/v1/support/{ticket_id}"))

    def reply(self, ticket_id: str, body: str) -> SupportTicket:
        """Write in the request's thread; a closed request opens again."""
        return SupportTicket.model_validate(self._client._post(f"/v1/support/{ticket_id}/messages", {"body": body}))

    def close(self, ticket_id: str) -> None:
        self._client._request("POST", f"/v1/support/{ticket_id}/close")
