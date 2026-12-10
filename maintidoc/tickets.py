from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import settings


def create_ticket_draft(
    machine: str,
    description: str,
    priority: str = "normale",
    evidence: str = "",
) -> dict[str, Any]:
    """Save a local ticket draft only. No external ticket is created or submitted."""
    machine = machine.strip()
    description = description.strip()
    if not machine or not description:
        raise ValueError("La machine et la description sont obligatoires.")
    if len(description) > 2500:
        raise ValueError("La description est trop longue (maximum 2500 caractères).")

    allowed_priorities = {"basse", "normale", "haute", "urgente"}
    if priority.lower() not in allowed_priorities:
        priority = "normale"

    ticket_id = f"MD-{uuid.uuid4().hex[:8].upper()}"
    draft = {
        "ticket_id": ticket_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "BROUILLON_A_VALIDER",
        "human_validation_required": True,
        "external_submission": False,
        "machine": machine,
        "description": description,
        "priority": priority.lower(),
        "evidence": evidence.strip()[:3000],
        "notice": (
            "Brouillon local uniquement. Aucune intervention ni création dans une GMAO "
            "n'a été déclenchée. Un technicien habilité doit vérifier et valider ce contenu."
        ),
    }
    output_dir = settings.tickets_dir
    path = output_dir / f"{ticket_id}.json"
    path.write_text(json.dumps(draft, ensure_ascii=False, indent=2), encoding="utf-8")
    draft["file_path"] = str(path)
    return draft


def list_ticket_drafts() -> list[dict[str, Any]]:
    drafts = []
    for path in sorted(settings.tickets_dir.glob("MD-*.json"), reverse=True):
        try:
            draft = json.loads(path.read_text(encoding="utf-8"))
            draft["file_path"] = str(path)
            drafts.append(draft)
        except (OSError, json.JSONDecodeError):
            continue
    return drafts
