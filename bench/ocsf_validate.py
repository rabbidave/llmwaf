# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 safeagents contributors
"""ocsf_validate.py - check emitted events against an ocsf-schema checkout (structure, not semantics).

For every event: class and type_uid consistent; every required attribute of the class (with its extends
chain) present; every key a defined attribute of the class, of a profile named in metadata.profiles, or
of base_event's includes; every object value's keys defined on that object (with extends and $include);
enum ids defined; arrays where the dictionary says is_array. `unmapped` is free-form by definition.

  git clone --depth 1 https://github.com/ocsf/ocsf-schema
  python safeagents\\bench\\ocsf_validate.py --schema-dir ocsf-schema safeagents\\ocsf\\safeagents-judges.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys


class Schema:
    def __init__(self, d: str):
        self.d = d
        self.dict = json.load(open(os.path.join(d, "dictionary.json")))["attributes"]
        self.objects = {json.load(open(p))["name"]: p for p in glob.glob(os.path.join(d, "objects", "*.json"))}
        self.classes = {}
        for p in glob.glob(os.path.join(d, "events", "**", "*.json"), recursive=True):
            j = json.load(open(p))
            self.classes[j["name"]] = (p, j)
        self.cat = {k: v["uid"] for k, v in json.load(open(os.path.join(d, "categories.json")))["attributes"].items()}

    def _attrs(self, path_or_json, kind):
        j = json.load(open(path_or_json)) if isinstance(path_or_json, str) else path_or_json
        out = {}
        if j.get("extends"):
            parent = self.objects.get(j["extends"]) if kind == "object" else (self.classes.get(j["extends"]) or (None,))[0]
            if parent:
                out.update(self._attrs(parent, kind))
        for k, v in j.get("attributes", {}).items():
            if k == "$include":
                for inc in v if isinstance(v, list) else [v]:
                    if kind == "class" and inc.startswith("profiles/"):
                        continue                    # a profile applies only when metadata.profiles names it
                    out.update(self._attrs(os.path.join(self.d, inc), kind))
            else:
                out[k] = dict(out.get(k, {}), **v)
        return out

    def class_attrs(self, name, profiles):
        p, j = self.classes[name]
        a = self._attrs(j, "class")
        for pr in profiles:
            pp = os.path.join(self.d, "profiles", pr + ".json")
            if os.path.exists(pp):
                a.update(self._attrs(pp, "profile"))
        return a, j

    def category(self, j):
        while j is not None and not j.get("category"):
            j = (self.classes.get(j.get("extends")) or (None, None))[1]
        return self.cat.get(j["category"]) if j else None

    def check(self, e):
        errs = []
        uid = e.get("class_uid")
        cls = [(n, j, self.category(j)) for n, (p, j) in self.classes.items() if j.get("uid") is not None]
        cls = [(n, j, c) for n, j, c in cls if c is not None and c * 1000 + j["uid"] == uid]
        if not cls:
            return ["class_uid %s not in the schema" % uid]
        name, j, cat = cls[0]
        if e.get("category_uid") != cat:
            errs.append("category_uid %s != %s" % (e.get("category_uid"), cat))
        if e.get("type_uid") != uid * 100 + e.get("activity_id", -1):
            errs.append("type_uid != class_uid*100 + activity_id")
        profiles = (e.get("metadata") or {}).get("profiles") or []
        for pr in profiles:
            if not os.path.exists(os.path.join(self.d, "profiles", pr + ".json")):
                errs.append("unknown profile %s" % pr)
        attrs, _ = self.class_attrs(name, profiles)
        for k, v in attrs.items():
            if v.get("requirement") == "required" and k not in e:
                errs.append("%s: required %s missing" % (name, k))
        errs += self._obj(e, attrs, name)
        return errs

    def _obj(self, value, attrs, where):
        errs = []
        for k, v in value.items():
            if k not in attrs:
                errs.append("%s.%s: not an attribute" % (where, k))
                continue
            dd = dict(self.dict.get(k, {}), **attrs[k])
            t, arr = dd.get("type"), dd.get("is_array")
            enum = dd.get("enum")
            if enum and k not in ("class_uid", "category_uid", "type_uid") and str(v) not in enum \
                    and not isinstance(v, (dict, list)):
                errs.append("%s.%s: %r not in enum" % (where, k, v))
            items = v if isinstance(v, list) else [v]
            if arr and not isinstance(v, list):
                errs.append("%s.%s: expected an array" % (where, k))
            if t == "object":
                continue
            if t in self.objects:
                oa = self._attrs(self.objects[t], "object")
                for i, it in enumerate(items):
                    if not isinstance(it, dict):
                        errs.append("%s.%s: expected object %s" % (where, k, t))
                        continue
                    for ok_, ov in oa.items():
                        if ov.get("requirement") == "required" and ok_ not in it:
                            errs.append("%s.%s: required %s.%s missing" % (where, k, t, ok_))
                    errs += self._obj(it, oa, "%s.%s" % (where, k))
            elif t in ("integer_t", "long_t", "timestamp_t", "port_t") and not all(isinstance(x, int) and not isinstance(x, bool) for x in items):
                errs.append("%s.%s: expected integer" % (where, k))
            elif t == "boolean_t" and not all(isinstance(x, bool) for x in items):
                errs.append("%s.%s: expected boolean" % (where, k))
            elif t in ("string_t", "uuid_t", "hostname_t", "ip_t", "url_t", "datetime_t", "email_t") and not all(isinstance(x, str) for x in items):
                errs.append("%s.%s: expected string" % (where, k))
        return errs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--schema-dir", required=True)
    ap.add_argument("files", nargs="+")
    a = ap.parse_args()
    s, bad, n = Schema(a.schema_dir), 0, 0
    for f in a.files:
        lines = open(f, encoding="utf-8").read().splitlines() if f.endswith(".jsonl") else [open(f).read()]
        for ln in lines:
            if not ln.strip():
                continue
            e, n = json.loads(ln), n + 1
            errs = s.check(e)
            if errs:
                bad += 1
                print("FAIL %s %s: %s" % (f, e.get("metadata", {}).get("uid"), "; ".join(errs[:20])))
    print("%d event(s), %d with errors" % (n, bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
