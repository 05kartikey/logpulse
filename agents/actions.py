"""Safety rules for recommended actions (merged from the team's Person 3 Advisor package).

- Read-only investigation steps (check, inspect, compare, review, watch) need no approval.
- Any action that changes a running system - restart, reboot, scale, reset, rebuild, delete, drain, roll back,
  fail over, disable, free / clean up, migrate, throttle - always REQUIRES HUMAN APPROVAL and carries a caution.
- Each next best action states its EXPECTED BENEFIT (a playbook statement, not a measured result).
Used by the Incident Agent (findings) and the Advisor Agent (recommendations).
"""
from __future__ import annotations

import re

RISKY_RX = re.compile(r"\b(restart|reboot|scale|scaling|reset|rebuild|recreate|delete|remove|drain|roll ?back|"
                      r"kill|fail ?over|disable|free disk|clean ?up|cleanup|migrate|throttle|block)\w*", re.I)

CAUTIONS = [  # first match wins
    (r"restart|reboot|fail ?over", "Interrupts the service briefly: in-flight requests may fail; do it in a quiet "
                                   "moment or behind a load balancer."),
    (r"reset|rebuild|recreate", "The VM may lose unsaved state or be re-created; confirm with its owner first."),
    (r"delete|remove|clean ?up|cleanup|free disk", "Deletes data: make sure the files are not in use by a running "
                                                   "VM and keep a backup."),
    (r"scale|scaling", "Adds cost and capacity; confirm the load justifies it."),
    (r"disable|drain|migrate|throttle|block", "Reduces available capacity or blocks traffic until it is undone."),
    (r"roll ?back", "Reverts a change: confirm which version is safe."),
]

BENEFITS = {  # category -> what the next best action is expected to achieve (playbook statement, not measured)
    "Identity / token validation failure": "API requests can authenticate again, so user actions stop failing.",
    "Disk / image cache problem": "Frees disk space so new VMs can spawn and instance disks can be read again.",
    "Scheduling failure": "New VMs can be placed on a host again.",
    "Connection / timeout problem": "Requests reach the dependency again instead of timing out.",
    "Stuck or very long VM lifecycle": "The VM returns to a usable state and stops generating repeated events.",
    "Slow VM operation (spawn / delete)": "New VMs start at normal speed on healthier hosts.",
    "Errors during the VM lifecycle": "The VM is replaced by a working one.",
    "Unusual VM behaviour": "A misbehaving VM is replaced by a working one.",
    "API latency increase": "API response times return to normal.",
    "API errors (5xx)": "API calls succeed again.",
    "Error spike": "Errors stop if a stuck process caused them.",
    "Log volume change": "Log volume and request load return to normal.",
    "Slow operations": "Operations return to normal speed.",
}


def needs_approval(action: str | None) -> bool:
    return bool(action) and bool(RISKY_RX.search(action))


def caution(action: str | None) -> str | None:
    if not needs_approval(action):
        return None
    found = [c for rx, c in CAUTIONS if re.search(rx, action, re.I)]
    return " ".join(found) or "Changes a running system."


def safety(action: str | None, category: str | None = None) -> dict:
    """Approval, caution and expected benefit of one action."""
    approval = needs_approval(action)
    return {"requires_human_approval": approval,
            "approval_status": "pending human approval" if approval else "not required (read-only investigation)",
            "caution": caution(action),
            "expected_benefit": BENEFITS.get(category or "") if action else None}
