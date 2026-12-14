"""Releasing a blocked call needs a PayPal sandbox login, and the evidence binds the two: a signed Detection Finding
[2004] for the block, then a signed API Activity [6003] whose credential_ref.bound_head is that finding. The access
token never reaches the chain; a failed, cancelled, reused or expired login releases nothing."""
import hashlib
import json
import os
import socket
import tempfile
import unittest
import urllib.error
import urllib.parse
import urllib.request

import sla_verify
from test_ocsf_rats import HAVE_CRYPTO, _em

import admin_ui
import ocsf_emit
import stepup

TOKEN = "A21AAsandbox-access-token-never-logged"
CFG = {"stepup": {"client_id_env": "LLMWAF_TEST_PP_ID", "secret_env": "LLMWAF_TEST_PP_SECRET",
                  "account_env": "LLMWAF_TEST_PP_ACCOUNT"}}
ENV = {"LLMWAF_TEST_PP_ID": "client-123", "LLMWAF_TEST_PP_SECRET": "s3cret", "LLMWAF_TEST_PP_ACCOUNT": "Operator@Example.test"}
SUB = "paypal-user-0123456789"
REFRESH = "R23AAsandbox-refresh-token-never-logged"
IDENTITY_TOKEN = "A21AAsandbox-identity-token-never-logged"
HASH = "ab" * 32


class FakeStore:
    def __init__(self):
        self.recs = {HASH: {"content_hash_pre": HASH, "disposition": "block", "event_uuid": "e1"}}
        self.actions = []

    def lookup(self, h):
        return self.recs.get(h)

    def is_banned(self, h):
        return None

    def operator_action(self, h, action, note="", actor="operator"):
        self.actions.append((h, action, actor, note))
        self.recs[h] = dict(self.recs[h], disposition=action)
        return self.recs[h]


class _Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="stepup-")
        self.em = _em(self.tmp)
        self.posts = []
        os.environ.update(ENV)
        self.addCleanup(lambda: [os.environ.pop(k, None) for k in ENV])
        self.now = [1000.0]
        self.gets = []
        self.userinfo = {"sub": SUB, "email": "operator@example.test", "email_verified": True}
        self.su = stepup.StepUp(CFG, lambda: self.em, post=self._post, get=self._get, clock=lambda: self.now[0])

    def _get(self, url, bearer, timeout):
        self.gets.append((url, bearer))
        if bearer != IDENTITY_TOKEN:                                    # as live: the code's own token is refused
            raise urllib.error.HTTPError(url, 401, "Unauthorized", None, None)
        return self.userinfo

    def _post(self, url, form, basic, timeout):
        self.posts.append((url, form, basic))
        if form["grant_type"] == "refresh_token":
            assert form["refresh_token"] == REFRESH
            return {"access_token": IDENTITY_TOKEN, "expires_in": 28800}
        return {"access_token": TOKEN, "refresh_token": REFRESH, "nonce": "2026-12-14T12:00:00Zabc", "app_id": "APP-1",
                "scope": "openid", "expires_in": 28800}

    def chain(self):
        with open(os.path.join(self.tmp, "ocsf", "safeagents-stepup.jsonl"), encoding="utf-8") as f:
            return [json.loads(x) for x in f]


class StepUpFlow(_Base):
    def test_login_releases_and_binds_the_credential_to_the_detection(self):
        b = self.su.begin(FakeStore().recs[HASH], note="false positive")
        q = urllib.parse.parse_qs(urllib.parse.urlparse(b["authorize_url"]).query)
        self.assertTrue(b["authorize_url"].startswith("https://www.sandbox.paypal.com/connect?"))
        self.assertEqual({k: q[k][0] for k in ("client_id", "response_type", "scope", "flowEntry")},
                         {"client_id": "client-123", "response_type": "code", "scope": "openid", "flowEntry": "static"})
        out = self.su.callback(q["state"][0], "auth-code")
        self.assertTrue(out["allowed"])
        token_url = "https://api-m.sandbox.paypal.com/v1/oauth2/token"
        self.assertEqual(self.posts, [(token_url, {"grant_type": "authorization_code", "code": "auth-code"}, ("client-123", "s3cret")),
                                      (token_url, {"grant_type": "refresh_token", "refresh_token": REFRESH}, ("client-123", "s3cret"))])
        det, dec = self.chain()
        self.assertEqual((det["class_uid"], det["type_uid"], dec["class_uid"], dec["type_uid"]), (2004, 200401, 6003, 600303))
        cref = dec["unmapped"]["odis"]["credential_ref"]
        self.assertEqual(cref["bound_head"], {"uid": det["metadata"]["uid"],
                                              "fingerprint": det["attestation_list"][0]["fingerprint"]["value"]})
        self.assertEqual((cref["sha256"], cref["jti"]), (hashlib.sha256(TOKEN.encode()).hexdigest(), "2026-12-14T12:00:00Zabc"))
        self.assertEqual(dec["ai_status"], {"permission_result_id": 1, "permission_result": "Allowed"})
        spiffe = "spiffe://llmwaf.local/operator/paypal-sandbox/" + hashlib.sha256(SUB.encode()).hexdigest()[:32]
        self.assertEqual((cref["subject"]["spiffe_id"], dec["actor"]["user"]["uid"], out["spiffe_id"]), (spiffe,) * 3)
        self.assertEqual(self.gets[0], (stepup.DEFAULTS["userinfo_urls"][0], IDENTITY_TOKEN))  # the refreshed token reads it
        self.assertEqual(cref["identity_token_sha256"], hashlib.sha256(IDENTITY_TOKEN.encode()).hexdigest())
        self.assertEqual(dec["attestation_list"][0]["prev_event"]["uid"], det["metadata"]["uid"])
        with open(os.path.join(self.tmp, "ocsf", "safeagents-stepup.jsonl"), encoding="utf-8") as f:
            raw = f.read()
        for secret in (TOKEN, REFRESH, IDENTITY_TOKEN, SUB, "operator@example.test"):  # digests only, never values
            self.assertNotIn(secret.lower(), raw.lower())
        self.assertNotIn(TOKEN, json.dumps(out, default=str))
        for e in (det, dec):
            self.assertEqual(e["attestation_list"][0]["fingerprint"]["value"], ocsf_emit.fingerprint(e))
        if HAVE_CRYPTO:
            certs = sla_verify._certs(os.path.join(self.tmp, "ocsf", "keys"))
            for e in (det, dec):
                self.assertIsNone(sla_verify._sig_ok(e, e["attestation_list"][0]["signatures"][0], certs))

    def test_cancelled_reused_expired_and_unconfigured_logins_release_nothing(self):
        rec = FakeStore().recs[HASH]
        state = lambda: urllib.parse.parse_qs(urllib.parse.urlparse(self.su.begin(rec)["authorize_url"]).query)["state"][0]
        s1 = state()
        out = self.su.callback(s1, None, "access_denied")
        self.assertFalse(out["allowed"])
        self.assertEqual(self.chain()[-1]["ai_status"]["permission_result_id"], 2)
        with self.assertRaises(stepup.StepUpError):
            self.su.callback(s1, "code")                                    # single use
        s2 = state()
        self.now[0] += 601
        self.assertEqual(self.su.callback(s2, "code")["reason"], "expired")
        self.assertEqual(self.posts, [])                                     # no code was ever exchanged
        os.environ.pop("LLMWAF_TEST_PP_SECRET")
        with self.assertRaises(stepup.StepUpUnavailable):
            self.su.begin(rec)

    def test_another_account_is_denied_and_paypals_second_userinfo_shape_is_read(self):
        def get(url, bearer, timeout):
            if "openidconnect" in url:
                raise urllib.error.HTTPError(url, 404, "not found", None, None)
            return {"user_id": SUB, "emails": [{"value": "someone-else@example.test", "primary": True}]}
        su = stepup.StepUp(CFG, lambda: self.em, post=self._post, get=get)
        url = su.begin(FakeStore().recs[HASH])["authorize_url"]
        out = su.callback(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["state"][0], "code")
        self.assertFalse(out["allowed"])
        self.assertIn("different PayPal account", out["reason"])
        dec = self.chain()[-1]
        self.assertEqual((dec["ai_status"]["permission_result_id"], dec["actor"]["user"]["uid"]), (2, out["spiffe_id"]))

    def test_the_account_can_be_pinned_by_spiffe_id_without_any_email(self):
        spiffe = "spiffe://llmwaf.local/operator/paypal-sandbox/" + hashlib.sha256(SUB.encode()).hexdigest()[:32]
        os.environ["LLMWAF_TEST_PP_ACCOUNT"] = spiffe
        self.userinfo = {"sub": SUB}                                      # what PayPal serves for scope=openid
        st = lambda: urllib.parse.parse_qs(urllib.parse.urlparse(self.su.begin(FakeStore().recs[HASH])["authorize_url"]).query)["state"][0]  # noqa: E731
        self.assertTrue(self.su.callback(st(), "code")["allowed"])
        self.userinfo = {"sub": "someone-else"}
        self.assertFalse(self.su.callback(st(), "code")["allowed"])

    def test_a_userinfo_failure_says_what_paypal_answered(self):
        import io

        def get(url, bearer, timeout):
            body = b'{"error":"invalid_token","error_description":"Token signature verification failed ' + TOKEN.encode() + b'"}'
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {"WWW-Authenticate": 'Bearer realm="x"'}, io.BytesIO(body))
        su = stepup.StepUp(CFG, lambda: self.em, post=self._post, get=get)
        url = su.begin(FakeStore().recs[HASH])["authorize_url"]
        out = su.callback(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["state"][0], "code")
        self.assertEqual(out["reason"], "userinfo unavailable (" + "; ".join(
            "%s: HTTP 401 invalid_token: Token signature verification failed [Bearer realm=\"x\"]" % u
            for u in ("openidconnect?schema=openid", "oauth2?schema=paypalv1.1", "oauth2?schema=openid")) + ")")

    def test_a_failed_token_exchange_is_a_denial(self):
        def down(*a):
            raise urllib.error.URLError("unreachable")
        su = stepup.StepUp(CFG, lambda: self.em, post=down)
        url = su.begin(FakeStore().recs[HASH])["authorize_url"]
        out = su.callback(urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["state"][0], "code")
        self.assertEqual((out["allowed"], out["reason"]), (False, "token exchange failed (URLError)"))


class AdminRelease(_Base):
    def test_allow_on_a_block_needs_the_login_then_the_callback_releases(self):
        store = FakeStore()
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        srv = admin_ui.start(port, lambda: store, dict, "tok")
        self.addCleanup(srv.shutdown)
        admin_ui.STEPUP_GETTER = lambda: self.su
        self.addCleanup(setattr, admin_ui, "STEPUP_GETTER", None)
        req = urllib.request.Request("http://127.0.0.1:%d/api/action" % port, method="POST",
                                     data=json.dumps({"hash": HASH, "action": "allow"}).encode(),
                                     headers={"X-Safeagents-Admin-Token": "tok", "Content-Type": "application/json"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(cm.exception.code, 428)
        url = json.loads(cm.exception.read())["step_up"]["authorize_url"]
        self.assertEqual(store.actions, [])                                  # nothing released yet
        st = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)["state"][0]
        cb = "http://127.0.0.1:%d/oauth/paypal/callback?%s" % (port, urllib.parse.urlencode({"code": "c", "state": st}))
        with urllib.request.urlopen(cb, timeout=10) as r:
            self.assertEqual(r.status, 200)
        spiffe = "spiffe://llmwaf.local/operator/paypal-sandbox/" + hashlib.sha256(SUB.encode()).hexdigest()[:32]
        self.assertEqual([(a, actor) for _, a, actor, _ in store.actions], [("allow", spiffe)])
        with self.assertRaises(urllib.error.HTTPError) as cm:                # replaying the redirect does nothing
            urllib.request.urlopen(cb, timeout=10)
        self.assertEqual((cm.exception.code, len(store.actions)), (400, 1))


if __name__ == "__main__":
    unittest.main()
