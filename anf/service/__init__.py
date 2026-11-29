"""Optional local job service: controlled analyses in isolated worker processes."""

from .http import Service, ServiceError, main

__all__ = ["Service", "ServiceError", "main"]
