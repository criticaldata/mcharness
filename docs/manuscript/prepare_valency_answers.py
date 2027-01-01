"""Build schema-validated Valency Hub CLI answers from `valency init --questions --json`.

Reads Hub's live `reference` catalog and `draft` author book without logging any email
addresses or tokens, and writes two candidate answers files:
1. `answers_url.json` linking `https://github.com/criticaldata/mcharness`
2. `answers_sha.json` linking the SHA-256 commitment of `git archive HEAD` (fallback if
   the public repository URL check is unavailable).
"""

from __future__ import annotations

import json
import os
import sys
import unicodedata
from pathlib import Path
from typing import Any


def _norm(text: str) -> str:
    cleaned = (text or "").replace("\u0131", "i").replace("\u0130", "i")
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", cleaned) if not unicodedata.combining(ch)
    ).lower().strip()


def build_answers(
    questions_payload: dict[str, Any],
    *,
    repo_sha256: str,
    review_choice: str = "review_and_doi",
    extra_emails: dict[str, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
    ref = questions_payload.get("reference", {})
    draft = questions_payload.get("draft", {})

    known_emails: dict[str, str] = {
        _norm("Renato Umeton"): "renato.umeton@stjude.org",
        _norm("Sebastián Andrés Cajas Ordóñez"): "sebasmos@mit.edu",
        _norm("Sebastian Cajas"): "sebasmos@mit.edu",
        _norm("Leo Anthony Celi"): "lceli@mit.edu",
    }
    if extra_emails:
        for name, addr in extra_emails.items():
            if addr and "@" in str(addr):
                known_emails[_norm(name)] = str(addr).strip()

    # Map historical/abbreviated author keys if present in COAUTHOR_EMAILS_JSON
    for alias, canonical in (
        ("Kaan Alp Kara", "Kaan Alp Karamanlı"),
        ("Max Lange", "Maximin Lange"),
    ):
        if _norm(canonical) not in known_emails and _norm(alias) in known_emails:
            known_emails[_norm(canonical)] = known_emails[_norm(alias)]

    submitter_email: str | None = None
    for pool_key in ("authors", "book"):
        for entry in draft.get(pool_key, []) or []:
            if not isinstance(entry, dict):
                continue
            em = entry.get("email")
            gn = entry.get("given_names") or ""
            fn = entry.get("family_name") or ""
            nm = entry.get("name") or f"{gn} {fn}".strip()
            if entry.get("me") and em:
                submitter_email = str(em).strip()
            if em and nm:
                known_emails[_norm(nm)] = str(em).strip()
                if fn:
                    known_emails[_norm(f"{gn} {fn}")] = str(em).strip()

    byline_spec: list[dict[str, Any]] = [
        {
            "given_names": "Renato",
            "family_name": "Umeton",
            "me": True,
            "affiliations": [
                {"name": "Massachusetts Institute of Technology", "country": "US"},
                {"name": "St. Jude Children's Research Hospital", "country": "US"},
                {"name": "Harvard T.H. Chan School of Public Health", "country": "US"},
            ],
        },
        {
            "given_names": "Sebastián Andrés",
            "family_name": "Cajas Ordóñez",
            "affiliations": [{"name": "Massachusetts Institute of Technology", "country": "US"}],
        },
        {
            "given_names": "Kaan Alp",
            "family_name": "Karamanlı",
            "affiliations": [{"name": "King's College London", "country": "GB"}],
        },
        {
            "given_names": "Agastya",
            "family_name": "Munnangi",
            "affiliations": [
                {"name": "Georgia State University", "country": "US"},
            ],
        },
        {
            "given_names": "Aldo",
            "family_name": "Marzullo",
            "affiliations": [{"name": "Politecnico di Milano", "country": "IT"}],
        },
        {
            "given_names": "Alessandro",
            "family_name": "Marzullo",
            "affiliations": [
                {"name": "University of Massachusetts Amherst", "country": "US"},
            ],
        },
        {
            "given_names": "Felipe",
            "family_name": "Ocampo Osorio",
            "affiliations": [
                {"name": "Fundación Valle del Lili", "country": "CO"},
            ],
        },
        {
            "given_names": "Maximin",
            "family_name": "Lange",
            "affiliations": [{"name": "King's College London", "country": "GB"}],
        },
        {
            "given_names": "Leo Anthony",
            "family_name": "Celi",
            "affiliations": [
                {"name": "Massachusetts Institute of Technology", "country": "US"},
                {"name": "Harvard T.H. Chan School of Public Health", "country": "US"},
                {"name": "Beth Israel Deaconess Medical Center", "country": "US"},
            ],
        },
    ]

    authors_out: list[dict[str, Any]] = []
    missing_names: list[str] = []
    for person in byline_spec:
        full = f"{person['given_names']} {person['family_name']}".strip()
        rec = dict(person)
        if rec.get("me"):
            em = submitter_email or known_emails.get(_norm(full))
            if em:
                rec["email"] = em
            else:
                missing_names.append(full)
        else:
            em = known_emails.get(_norm(full))
            if em:
                rec["email"] = em
            else:
                missing_names.append(full)
        authors_out.append(rec)

    lic_ids = [x["id"] for x in ref.get("licenses", []) if isinstance(x, dict) and "id" in x]
    license_id = "CC-BY-4.0" if "CC-BY-4.0" in lic_ids else (lic_ids[0] if lic_ids else "CC-BY-4.0")

    all_fields: list[tuple[str, str]] = []
    for dom in ref.get("domains", []) or []:
        for fld in dom.get("fields", []) or []:
            all_fields.append((fld["slug"], fld.get("label", "")))

    def pick_field(prefs: list[str], exclude: tuple[str, ...] = ()) -> str:
        for pref in prefs:
            for slug, lab in all_fields:
                if slug in exclude:
                    continue
                if pref in slug.lower() or pref in lab.lower():
                    return slug
        for slug, _ in all_fields:
            if slug not in exclude:
                return slug
        return "computer-science"

    primary_field = pick_field(
        ["artificial-intelligence", "machine-learning", "computer-science", "software"]
    )
    sec1 = pick_field(
        ["software", "computer-science", "security", "distributed", "systems"],
        exclude=(primary_field,),
    )
    sec2 = pick_field(
        ["health", "medical", "biomedical", "clinical", "informatics", "medicine"],
        exclude=(primary_field, sec1),
    )
    secondary_fields = [s for s in (sec1, sec2) if s and s != primary_field]

    selected_set = {primary_field, *secondary_fields}
    topics_out: list[str] = []
    topic_terms = (
        "language",
        "agent",
        "benchmark",
        "evaluation",
        "reproduc",
        "clinical",
        "security",
        "sandbox",
    )
    for top in ref.get("topics", []) or []:
        f_slug = top.get("field") or top.get("field_slug") or ""
        t_slug = top["slug"]
        t_lab = (top.get("label") or "").lower()
        if f_slug in selected_set or any(k in t_slug.lower() or k in t_lab for k in topic_terms):
            if t_slug not in topics_out:
                topics_out.append(t_slug)
        if len(topics_out) >= 5:
            break

    role_keys = {_norm(r["key"]): r["key"] for r in ref.get("credit_roles", []) or []}
    for r in ref.get("credit_roles", []) or []:
        role_keys[_norm(r.get("label", ""))] = r["key"]

    def match_roles(wanted: list[str]) -> list[str]:
        out: list[str] = []
        for w in wanted:
            nw = _norm(w)
            matched = role_keys.get(nw)
            if not matched:
                for rk_norm, rk_real in role_keys.items():
                    if rk_norm and (nw in rk_norm or rk_norm in nw):
                        matched = rk_real
                        break
            if matched and matched not in out:
                out.append(matched)
        if not out and ref.get("credit_roles"):
            out.append(ref["credit_roles"][0]["key"])
        return out

    gemini_roles = match_roles(
        [
            "Conceptualization",
            "Methodology",
            "Software",
            "Validation",
            "Resources",
            "Visualization",
            "Writing - original draft",
            "Writing - review and editing",
            "Supervision",
            "Project administration",
        ]
    )
    claude_roles = match_roles(
        [
            "Methodology",
            "Software",
            "Validation",
            "Resources",
            "Writing - review and editing",
            "Supervision",
            "Project administration",
        ]
    )
    openai_roles = match_roles(["Software", "Validation", "Supervision"])
    grok_roles = match_roles(["Validation", "Supervision"])
    lleome_roles = match_roles(["Writing - review and editing", "Supervision"])

    templates = ref.get("machine_templates", []) or []

    def build_ai_entry(
        brand_terms: list[str],
        comp_terms: list[str],
        fallback_display: str,
        roles: list[str],
    ) -> dict[str, Any]:
        chosen_t = None
        for term in brand_terms:
            for t in templates:
                if term in (t.get("display_name") or "").lower():
                    chosen_t = t
                    break
            if chosen_t:
                break
        if not chosen_t:
            for t in templates:
                if t.get("requires_display_name"):
                    chosen_t = t
                    break
        if not chosen_t:
            chosen_t = templates[0]

        comp_ids = [
            c["id"]
            for c in chosen_t.get("components", []) or []
            if any(
                ct in ((c.get("display_name") or "") + " " + (c.get("model_name") or "")).lower()
                for ct in comp_terms
            )
        ]
        if not comp_ids and chosen_t.get("components"):
            comp_ids = [chosen_t["components"][0]["id"]]

        entry: dict[str, Any] = {
            "template_id": chosen_t["id"],
            "credit_roles": roles,
            "attribution_level": "COLLABORATOR",
        }
        if comp_ids:
            entry["component_ids"] = comp_ids[:2]
        if chosen_t.get("requires_display_name"):
            entry["display_name"] = fallback_display
        return entry

    ai_contributors: list[dict[str, Any]] = []
    if templates and ref.get("credit_roles"):
        seen_tids: set[str] = set()
        for entry in (
            build_ai_entry(
                ["antigravity", "gemini", "google"],
                ["gemini", "pro", "ultra", "4"],
                (
                    "Google Antigravity (Gemini 4 Neon, effort: Extra/High; "
                    "Gemini 4 Carbon, effort: High)"
                ),
                gemini_roles,
            ),
            build_ai_entry(
                ["claude code", "claude", "anthropic"],
                ["opus", "fable"],
                "Claude (Claude Opus 5.6, effort: Medium/Max; Claude Fable 5.2, effort: Max)",
                claude_roles,
            ),
            build_ai_entry(
                ["codex", "chatgpt", "openai"],
                ["gpt", "6"],
                "OpenAI Codex & ChatGPT (GPT-6.2 Sol, effort: High; GPT-6.3 Astra, effort: Medium)",
                openai_roles,
            ),
            build_ai_entry(
                ["cursor", "grok", "xai"],
                ["grok"],
                "Cursor (xAI Grok 4.7, effort: High Fast)",
                grok_roles,
            ),
            build_ai_entry(
                ["custom", "other"],
                ["custom"],
                "LLeoMe (custom AI assistant for project critique)",
                lleome_roles,
            ),
        ):
            tid = str(entry["template_id"])
            if tid not in seen_tids or entry.get("display_name"):
                ai_contributors.append(entry)
                seen_tids.add(tid)

    fields_obj: dict[str, Any] = {"primary": primary_field}
    if secondary_fields:
        fields_obj["secondary"] = secondary_fields
    if topics_out:
        fields_obj["topics"] = topics_out

    base: dict[str, Any] = {
        "schema_version": 1,
        "pdf": "main.pdf",
        "license": license_id,
        "fields": fields_obj,
        "keywords": [
            "LLM evaluation",
            "benchmark isolation",
            "evaluation awareness",
            "silent gaming",
            "agent oversight",
            "host interception proxy",
            "clinical AI governance",
            "reproducible research software",
        ],
        "authors": authors_out,
        "ai": {"contributors": ai_contributors} if ai_contributors else {"none": True},
        "review_choice": review_choice,
        "stale_pdf": "allow",
        "attested": True,
    }
    with_url = dict(
        base,
        ancillary={
            "answer": "yes",
            "items": [{"role": "code", "url": "https://github.com/criticaldata/mcharness"}],
        },
    )
    with_sha = dict(
        base,
        ancillary={"answer": "yes", "items": [{"role": "code", "sha256": repo_sha256}]},
    )
    return with_url, with_sha, missing_names


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 3:
        print("Usage: prepare_valency_answers.py <questions.json> <out_url.json> <out_sha.json>")
        return 2
    q_path, out_url, out_sha = (Path(a) for a in args)
    questions_payload = json.loads(q_path.read_text(encoding="utf-8"))
    extra_raw = os.environ.get("COAUTHOR_EMAILS_JSON", "").strip()
    extra_emails = json.loads(extra_raw) if extra_raw else None
    repo_sha256 = os.environ.get("REPO_ARCHIVE_SHA256", "0" * 64)
    review_choice = os.environ.get("REVIEW_CHOICE", "review_and_doi")

    with_url, with_sha, missing_names = build_answers(
        questions_payload,
        repo_sha256=repo_sha256,
        review_choice=review_choice,
        extra_emails=extra_emails,
    )
    if missing_names:
        print("MISSING_COAUTHOR_EMAILS=" + json.dumps(missing_names), file=sys.stderr)
        return 42

    out_url.write_text(json.dumps(with_url, indent=2), encoding="utf-8")
    out_sha.write_text(json.dumps(with_sha, indent=2), encoding="utf-8")
    print(
        f"Prepared Valency answers: license={with_url['license']}, "
        f"primary_field={with_url['fields']['primary']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
