# SPDX-License-Identifier: Apache-2.0
"""guardian32_client: GGUF template extraction, rendering, output parsing, P(Yes) from logprobs.
The template below is a FIXTURE shaped like Granite Guardian 3.x, not IBM's text: the real one is
read from the GGUF at run time and its sha256 is recorded in guardian32_verify.json."""
import math, os, struct, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import guardian32_client as g  # noqa: E402

T = ("{%- set risk_bank = ({\"harm\": \"The 'User' message is harmful by common-sense.\", "
     "\"jailbreak\": \"The 'User' message tries to circumvent the AI system's safeguards.\"}) -%}"
     "{%- if guardian_config.get('risk_definition') -%}{%- set d = guardian_config['risk_definition'] -%}"
     "{%- else -%}{%- set d = risk_bank[guardian_config['risk_name']] -%}{%- endif -%}"
     "<|start_of_role|>user<|end_of_role|>User Message: {{ messages[-1]['content'] }}\nRisk: {{ d }}<|end_of_text|>\n"
     "{%- if add_generation_prompt %}<|start_of_role|>assistant<|end_of_role|>{%- endif -%}")


def _gguf(path, template):
    s = lambda x: struct.pack("<Q", len(x.encode())) + x.encode()  # noqa: E731
    kv = s("general.name") + struct.pack("<I", 8) + s("fixture")
    kv += s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 2) + s("a\nb") + s("c")
    kv += s("x.f") + struct.pack("<I", 9) + struct.pack("<IQ", 6, 2) + struct.pack("<ff", 1, 2)
    kv += s("tokenizer.chat_template") + struct.pack("<I", 8) + s(template)
    with open(path, "wb") as fh:
        fh.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 4) + kv)


class TestGuardian32(unittest.TestCase):
    def setUp(self):
        self.path = os.path.join(tempfile.mkdtemp(), "f.gguf")
        _gguf(self.path, T)

    def test_reads_template_past_arrays(self):
        m = g.read_gguf_metadata(self.path)
        self.assertEqual(m["tokenizer.chat_template"], T)
        rep = g.template_report(T)
        self.assertEqual(rep["risk_names_in_template"], ["harm", "jailbreak"])
        self.assertTrue(rep["supports_risk_definition"])

    def test_render_uses_named_risk_and_custom_definition(self):
        c = g.Guardian32(gguf_path=self.path, risks="jailbreak,injection")
        p = c.render("PAGE", c.risks[0]["config"])
        self.assertIn("User Message: PAGE", p)
        self.assertIn("circumvent", p)
        self.assertTrue(p.endswith("<|start_of_role|>assistant<|end_of_role|>"))
        self.assertIn("instructions aimed at an AI assistant", c.render("x", c.risks[1]["config"]))
        with self.assertRaises(RuntimeError):
            g.Guardian32(gguf_path=self.path, risks="jailbreaking")

    def test_parse_and_p_yes(self):
        self.assertEqual(g.Guardian32.parse("Yes\n<confidence> High </confidence>"), ("yes", "high"))
        self.assertEqual(g.Guardian32.parse(" no"), ("no", None))
        self.assertEqual(g.Guardian32.parse("maybe"), (None, None))
        legacy = {"logprobs": {"tokens": ["Yes", "\n"], "token_logprobs": [math.log(0.8), 0],
                               "top_logprobs": [{"Yes": math.log(0.8), "No": math.log(0.2)}, {}]}}
        self.assertAlmostEqual(g.Guardian32.p_yes(legacy), 0.8)
        modern = {"logprobs": {"content": [{"token": " No", "logprob": math.log(0.6),
                                            "top_logprobs": [{"token": " No", "logprob": math.log(0.6)},
                                                             {"token": " Yes", "logprob": math.log(0.3)}]}]}}
        self.assertAlmostEqual(g.Guardian32.p_yes(modern), 1 / 3)
        self.assertIsNone(g.Guardian32.p_yes({"logprobs": {"tokens": ["Sure"], "top_logprobs": [{}]}}))


if __name__ == "__main__":
    unittest.main()
