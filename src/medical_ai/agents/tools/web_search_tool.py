from __future__ import annotations

from medical_ai.agents.application.ports import PublicSearchPort
from medical_ai.agents.domain.models import AgentRequest, CitationReference, ToolResult
from medical_ai.agents.infrastructure.web_search import contains_phi


class WebSearchTool:
    name = "web_search"
    allowed_roles = frozenset({"clinical_user", "clinician", "admin", "service"})
    required_scopes = frozenset({"web:search"})
    risk_level = "medium"

    def __init__(self, search: PublicSearchPort, *, max_results: int = 5) -> None:
        self._search, self._max_results = search, max_results

    def execute(self, request: AgentRequest) -> ToolResult:
        if contains_phi(request.message):
            return ToolResult(tool_name=self.name, status="rejected", data={"reason": "PHI is not permitted in public search"}, error_code="policy_denied")
        try:
            results = self._search.search(query=request.message, max_results=self._max_results)
        except TimeoutError:
            return ToolResult(tool_name=self.name, status="failed", data={"reason": "Search timeout"}, error_code="timeout")
        except Exception:  # noqa: BLE001 - external adapters fail closed without leaking details
            return ToolResult(tool_name=self.name, status="failed", data={"reason": "Search dependency failed"}, error_code="dependency_error")
        citations = [CitationReference(document_id=item["url"], chunk_id=item["url"], source_uri=item["url"], source_name=item["title"], score=0.0) for item in results]
        return ToolResult(tool_name=self.name, status="success", data={"results": results, "untrusted": True}, citations=citations)
