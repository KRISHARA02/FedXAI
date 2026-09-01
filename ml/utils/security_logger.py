"""Security and Privacy Audit Logger for FedXAI Phase 8."""

import logging
import re
from typing import Optional
from ml.utils.logger import setup_logger


class SecurityAuditFilter(logging.Filter):
    """Logging filter protecting against accidental leaks of credentials, patient IDs, or tokens."""

    PATIENT_ID_PATTERN = re.compile(r"SUBJ_\d{3,6}", re.IGNORECASE)
    BEARER_PATTERN = re.compile(r"bearer\s+[a-zA-Z0-9\._\-]+", re.IGNORECASE)
    SECRET_PATTERN = re.compile(r"(token_hosp_[a-zA-Z0-9_]+|fedxai_[a-zA-Z0-9_]+)", re.IGNORECASE)

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        # Redact patient IDs, tokens, and secrets if present in log message
        msg = self.PATIENT_ID_PATTERN.sub("[REDACTED_SUBJECT]", msg)
        msg = self.BEARER_PATTERN.sub("Bearer [REDACTED_TOKEN]", msg)
        msg = self.SECRET_PATTERN.sub("[REDACTED_SECRET]", msg)
        record.msg = msg
        record.args = ()
        return True



def get_security_logger(name: str = "SecurityAudit", log_file: Optional[str] = "logs/security_audit.log") -> logging.Logger:
    """Instantiate a security & privacy logger equipped with an audit filter."""
    logger = setup_logger(name, log_file=log_file)
    sec_filter = SecurityAuditFilter()

    # Avoid duplicate filters
    if not any(isinstance(f, SecurityAuditFilter) for f in logger.filters):
        logger.addFilter(sec_filter)

    return logger
