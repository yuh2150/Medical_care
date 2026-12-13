"""Errors shared by orchestration and its API/Core adapters."""


class AgentError(Exception):
    def __init__(self, code: str, status: int = 502):
        self.code, self.status = code, status
        super().__init__(code)
