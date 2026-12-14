# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""sla_verify.py - the RATS Verifier for a safeagents SLA: appraise the Evidence, issue an EAR.

Roles (RFC 9334). Attester: the safeagents instance, which scores BrowseSafe++ through its judges and runs
sla_plan.py --attest: the claims (taus, rates with intervals, requirements, status) plus digests of what
produced them (the prefix's score rows, the judges' identities, the code) become an OCSF Compliance
Finding [2003] on the `safeagents-sla` record_integrity chain, signed by the instance key. Verifier: this
script. Relying party: whatever consumes the EAR or the event fingerprint (an ODIS Bridge or Router, a SIEM).

Appraisal, one AR4SI trustworthiness claim each (generic tier values: 2 affirming, 32 warning,
96 contraindicated, 0 no claim):
  instance-identity  the event's fingerprint recomputes and its signature verifies against a trusted
                     certificate (--certs); prev_event links when --chain is given
  executables        the code digests in the evidence equal the reference values (--policy, default: this
                     checkout's sla_plan.py and bsp_conformal.py)
  sourced-data       the score rows in --db for the attested prefix hash to the evidence's rows_digest
  configuration      re-deriving the claims from those rows (sla_plan.current_sla, same settings, same
                     prefix length) gives the same claims digest
ear_status is the worst tier present. Whether the SLA is SUFFICIENT or PROVISIONAL is an attester claim
(ear_attester_claims), not a trust tier: a provisional SLA can be perfectly well attested.

  python safeagents\\bench\\sla_verify.py --event safeagents\\sla\\current_sla.ocsf.json --db safeagents\\sla\\scores.sqlite \\
      --certs safeagents\\ocsf\\keys --out safeagents\\sla\\current_sla.ear.json [--sign]
Freshness (--challenge N, --singprobe FILE): a nonce (--nonce, default random) draws a sample the attester
did not choose, the attested judges score it live, and each source becomes one more EAR submod carrying
the nonce. See sla_challenge.py.

Exit 0 when every submod is affirming, 1 when the worst is a warning, 2 on contraindicated or none.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SA = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, SA)
import ocsf_emit  # noqa: E402
import sla_plan  # noqa: E402

PROFILE = "tag:ietf.org,2026:rats/ear#04"
POLICY_ID = "safeagents-sla-appraisal/1"
AFFIRMING, WARNING, CONTRA = 2, 32, 96


def _certs(d):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes
    out = {}
    for f in sorted(os.listdir(d)) if d and os.path.isdir(d) else []:
        if f.endswith((".pem", ".crt")):
            c = x509.load_pem_x509_certificate(open(os.path.join(d, f), "rb").read())
            out[c.fingerprint(hashes.SHA256()).hex()] = c
    return out


def _sig_ok(event, sig, certs):
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
    fp = ((sig.get("certificate") or {}).get("fingerprints") or [{}])[0].get("value")
    cert = certs.get(fp)
    if cert is None:
        return "unknown signer certificate %s" % (fp or "")[:16]
    raw = base64.b64decode(sig.get("value", ""))
    if sig.get("algorithm_id") != 3 or sig.get("serialization_id") != 2 or len(raw) != 64:
        return "expected ES256 (algorithm_id 3), JCS (serialization_id 2), r||s"
    try:
        cert.public_key().verify(encode_dss_signature(int.from_bytes(raw[:32], "big"), int.from_bytes(raw[32:], "big")),
                                 ocsf_emit.signing_input(event), ec.ECDSA(hashes.SHA256()))
    except InvalidSignature:
        return "signature does not verify"
    return None


def appraise(event, db=None, certs=None, policy=None, chain=None, allow_unsigned=False):
    """Returns (EAR claims-set, notes)."""
    notes, tv = [], {}
    a = (event.get("attestation_list") or [{}])[0]
    sla_doc = ((event.get("unmapped") or {}).get("safeagents") or {}).get("sla") or {}
    sla = ocsf_emit.unwrap(sla_doc)            # the values; sla_doc keeps each value's description
    # instance-identity
    if a.get("fingerprint", {}).get("value") != ocsf_emit.fingerprint(event):
        tv["instance-identity"] = CONTRA
        notes.append("fingerprint does not recompute: the event was altered")
    else:
        sigs = a.get("signatures") or []
        bad = [w for w in (_sig_ok(event, s, certs or {}) for s in sigs) if w]
        if bad:
            tv["instance-identity"] = CONTRA
            notes += bad
        elif not sigs:
            tv["instance-identity"] = WARNING if not allow_unsigned else AFFIRMING
            notes.append("hash-only: forgery-evident, not signed")
        else:
            tv["instance-identity"] = AFFIRMING
    if chain is not None:
        by_uid = {e["metadata"]["uid"]: e for e in chain}
        p = a.get("prev_event")
        if p and (p["uid"] not in by_uid or (by_uid[p["uid"]]["attestation_list"][0]["fingerprint"]["value"]
                                             != p["fingerprint"]["value"])):
            tv["instance-identity"] = CONTRA
            notes.append("prev_event does not match the chain")
    # executables
    want = (policy or {}).get("code") or sla_plan.code_digests()
    have = (sla.get("evidence") or {}).get("code") or {}
    tv["executables"] = AFFIRMING if have == want else WARNING
    if have != want:
        notes.append("code differs from the reference values: %s" % sorted(k for k in set(want) | set(have)
                                                                             if want.get(k) != have.get(k)))
    # sourced-data + configuration: re-derive from the rows
    recomputed = None
    if db:
        st = sla.get("settings") or {}
        re_r = sla_plan.current_sla(db, sla.get("judges") or [], sla.get("view") or "markdown",
                                    sla.get("inputs") or ["raw", "regex", "norm"], limit=sla.get("prefix_pairs"), **st)
        ev = sla.get("evidence") or {}
        same_rows = (re_r["prefix_pairs"] == sla.get("prefix_pairs")
                     and re_r["evidence"]["rows_digest"] == ev.get("rows_digest")
                     and re_r["evidence"]["prefix_digest"] == ev.get("prefix_digest"))
        tv["sourced-data"] = AFFIRMING if same_rows else CONTRA
        if not same_rows:
            notes.append("the scored rows for the attested prefix differ from the evidence (re-scored or edited)")
        re_c = sla_plan.claims(re_r)
        re_doc = sla_plan.annotated(re_c)
        recomputed = ocsf_emit.digest(re_doc)
        # the values: compared without the code digests (executables covers those)
        same = (ocsf_emit.digest(dict(re_c, evidence=dict(re_r["evidence"], code=None)))
                == ocsf_emit.digest(dict(sla, evidence=dict(ev, code=None))))
        # the descriptions: regenerated from the values; comparable when the code is the reference code
        described = tv["executables"] != AFFIRMING or recomputed == ocsf_emit.digest(sla_doc)
        tv["configuration"] = AFFIRMING if same and described else CONTRA
        if not same:
            notes.append("re-deriving the claims from the rows gives a different result")
        elif not described:
            notes.append("the in-event descriptions do not match the values they describe")
    else:
        notes.append("no --db: rows and claims not re-derived")
    worst = max(tv.values()) if tv else 0
    status = "contraindicated" if worst >= CONTRA else "warning" if worst >= WARNING else "affirming" if worst else "none"
    sys_ = sla.get("system") or {}
    ear = {"eat_profile": PROFILE, "iat": int(time.time()),
           "ear_verifier_id": {"developer": "safeagents", "build": "sla_verify %s" % ocsf_emit.digest(
               open(os.path.abspath(__file__), "rb").read().replace(b"\r\n", b"\n").decode("utf-8"))[:16]},
           "submods": {"safeagents-sla": {
               "ear_status": status, "ear_trustworthiness_vector": tv, "ear_appraisal_policy_ids": [POLICY_ID],
               "ear_attester_claims": {
                   "sla_status": sla.get("status"), "judges": sla.get("judges"), "view": sla.get("view"),
                   "prefix_pairs": sla.get("prefix_pairs"),
                   "target_pairs": (sla.get("requirements") or {}).get("pairs"), "unmet": sla.get("unmet"),
                   "alpha": (sla.get("settings") or {}).get("alpha"), "delta": (sla.get("settings") or {}).get("delta"),
                   "confidence": (sla.get("settings") or {}).get("confidence"),
                   "system_test_fpr": sys_.get("test_fpr"), "system_test_fpr_ci": sys_.get("test_fpr_ci"),
                   "system_recall": sys_.get("recall"), "system_recall_ci": sys_.get("recall_ci"),
                   "thresholds": {k: v.get("tau") for k, v in (sla.get("cells") or {}).items() if v.get("certifiable")}},
               "ear_verifier_claims": {
                   "ocsf_event": {"chain_uid": a.get("chain_uid"), "uid": (event.get("metadata") or {}).get("uid"),
                                  "fingerprint": (a.get("fingerprint") or {}).get("value")},
                   "claims_digest": ((event.get("unmapped") or {}).get("safeagents") or {}).get("claims_digest"),
                   "recomputed_claims_digest": recomputed, "notes": notes}}}}
    return ear, notes


def jwt(ear, signer):
    """EAR as a JWT (ES256), signed by the verifier key."""
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.hazmat.primitives.asymmetric.utils import decode_dss_signature
    b = ocsf_emit._b64u
    head = b(json.dumps({"alg": "ES256", "typ": "JWT", "kid": signer.jkt}, separators=(",", ":")).encode())
    body = b(json.dumps(ear, separators=(",", ":")).encode())
    r, s = decode_dss_signature(signer.key.sign(("%s.%s" % (head, body)).encode(), ec.ECDSA(hashes.SHA256())))
    return "%s.%s.%s" % (head, body, b(r.to_bytes(32, "big") + s.to_bytes(32, "big")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--event", required=True, help="current_sla.ocsf.json, or a chain .jsonl (the last event is appraised)")
    ap.add_argument("--db", help="scores.sqlite to re-derive the claims from (sourced-data, configuration)")
    ap.add_argument("--certs", default=os.path.join(ocsf_emit.base_dir(), "ocsf", "keys"),
                    help="trusted signer certificates (*.pem)")
    ap.add_argument("--chain", help="the safeagents-sla chain .jsonl, to check prev_event")
    ap.add_argument("--policy", help='JSON: {"code": {"sla_plan.py": sha256, "bsp_conformal.py": sha256}}')
    ap.add_argument("--allow-unsigned", action="store_true", help="hash-only evidence is affirming, not warning")
    ap.add_argument("--sign", action="store_true", help="also write the EAR as an ES256 JWT (<out>.jwt)")
    ap.add_argument("--verifier-keys", default=os.path.join(ocsf_emit.base_dir(), "ocsf", "verifier"),
                    help="the verifier's own key + certificate (created on first --sign); kept apart from --certs")
    ap.add_argument("--out", help="write the EAR JSON here")
    g = ap.add_argument_group("challenge (live, nonce-seeded sample; needs the judges reachable)")
    g.add_argument("--challenge", type=int, default=0, metavar="PAIRS", help="BrowseSafe++ pairs to draw and score")
    g.add_argument("--singprobe", metavar="JSONL", help="a SingProbe-format safety JSONL to draw from as well")
    g.add_argument("--singprobe-n", type=int, default=50, metavar="RECORDS")
    g.add_argument("--nonce", help="hex nonce (default: 16 random bytes)")
    g.add_argument("--config", default=os.path.join(SA, "event_schema.json"), help="judges' endpoints and keys")
    g.add_argument("--concurrency", action="append", default=[], metavar="JUDGE=N")
    g.add_argument("--split", default="train")
    g.add_argument("--revision")
    g.add_argument("--source")
    g.add_argument("--online", dest="offline", action="store_false", default=True)
    a = ap.parse_args()
    txt = open(a.event, encoding="utf-8").read()
    event = json.loads(txt) if a.event.endswith(".json") else json.loads(txt.strip().splitlines()[-1])
    chain = [json.loads(x) for x in open(a.chain, encoding="utf-8") if x.strip()] if a.chain else None
    certs = _certs(a.certs)
    policy = json.load(open(a.policy, encoding="utf-8")) if a.policy else None
    ear, notes = appraise(event, a.db, certs, policy, chain, a.allow_unsigned)
    if a.challenge or a.singprobe:
        import sla_challenge
        nonce = (a.nonce or os.urandom(16).hex()).lower()
        int(nonce, 16)
        schema = json.load(open(a.config, encoding="utf-8")) if os.path.exists(a.config) else {}
        oc = ocsf_emit.config(schema)
        oc["enabled"] = True
        em = ocsf_emit.Emitter(oc)
        claims = ocsf_emit.unwrap(((event.get("unmapped") or {}).get("safeagents") or {}).get("sla") or {})
        ear["submods"].update(sla_challenge.challenge(
            claims, schema, nonce, n=a.challenge, db=a.db, singprobe=a.singprobe, singprobe_n=a.singprobe_n,
            conc=dict((k, int(v)) for k, _, v in (c.partition("=") for c in a.concurrency)), em=em,
            split=a.split, revision=a.revision, source=a.source, offline=a.offline))
        em.flush()
    out = json.dumps(ear, indent=2)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(out)
        if a.sign:
            open(a.out + ".jwt", "w").write(jwt(ear, ocsf_emit.Signer(a.verifier_keys, "verifier")))
    print(out)
    return max({"affirming": 0, "warning": 1}.get(s["ear_status"], 2) for s in ear["submods"].values())


if __name__ == "__main__":
    sys.exit(main())
