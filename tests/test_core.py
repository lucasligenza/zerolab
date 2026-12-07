"""Core tests for ZeroLab. Run: python3 -m unittest discover -s tests"""
import os
import struct
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tlm import bpe, dns, gpt  # noqa: E402
from tlm.paths import devops, sec  # noqa: E402


class TestTokenizer(unittest.TestCase):
    def test_round_trip(self):
        text = "the cat sat on the mat. the dog sat on the log. " * 40
        for st in bpe.train(text, 80):
            pass
        tok = st["bpe"]
        self.assertGreater(len(tok.merges), 10)
        self.assertEqual(tok.decode(tok.encode(text)), text)
        self.assertLess(len(tok.encode(text)), len(text))


class TestTransformer(unittest.TestCase):
    def test_gradients(self):
        for name, err in gpt.gradcheck():
            self.assertLess(err, 1e-4, f"gradient for {name} is wrong")


class TestDNS(unittest.TestCase):
    def test_parse_compressed_answer(self):
        q, _, _ = dns.build_query("example.com", "A")
        resp = bytearray(q)
        resp[2:4] = struct.pack(">H", 0x8180)
        resp[6:8] = struct.pack(">H", 1)
        resp += b"\xc0\x0c" + struct.pack(">HHIH", 1, 1, 300, 4) + bytes([93, 184, 215, 14])
        msg, _ = dns.parse(bytes(resp))
        self.assertEqual(msg["answer"][0]["data"], "93.184.215.14")
        self.assertEqual(msg["answer"][0]["name"], "example.com.")


class TestSecurityLessons(unittest.TestCase):
    def test_sql_injection_lesson(self):
        db = sec.make_db()
        _, res = sec.vulnerable_login(db, "admin' --", "wrong")
        self.assertEqual(res[0], "admin")            # the lesson's attack works on the bad code...
        _, res = sec.safe_login(db, "admin' --", "wrong")
        self.assertIsNone(res)                       # ...and not on the fixed code

    def test_scanner_refuses_other_hosts(self):
        with self.assertRaises(PermissionError):
            next(sec.scan("8.8.8.8", [80]))

    def test_rsa_round_trip(self):
        k = sec.rsa_keygen(40)
        m = 12345
        self.assertEqual(pow(pow(m, k["e"], k["n"]), k["d"], k["n"]), m)


class TestDevOps(unittest.TestCase):
    def test_plan_is_idempotent(self):
        want = {"service/web": {"replicas": 3}}
        self.assertEqual(devops.plan(want, {})[0][0], "+")
        self.assertEqual(devops.plan(want, {"service/web": {"replicas": 1}})[0][0], "~")
        self.assertEqual(devops.plan(want, dict(want)), [])
        self.assertEqual(devops.plan({}, want)[0][0], "-")

    def test_percentiles(self):
        p = devops.percentiles(list(range(1, 101)))
        self.assertEqual(p[50], 51)
        self.assertGreaterEqual(p[99], 99)



class TestML(unittest.TestCase):
    def test_models_learn(self):
        import numpy as np
        from tlm.paths import ml
        x, y = ml.line_data()
        w, b = -0.8, 0.6
        for _ in range(200):
            w, b, loss = ml.linreg_step(w, b, x, y, 0.15)
        self.assertAlmostEqual(w, 0.7, delta=0.1)
        Xtr, ytr, Xte, yte = ml.split(*ml.moons(400, 0.3, seed=5))
        self.assertGreater(ml.acc(ml.tree_predict(ml.grow(Xtr, ytr, 3), Xte) > 0.5, yte), 0.75)
        X, y = ml.spiral()
        net = ml.MLP((2, 16, 16, 1))
        for _ in range(800):
            net.step(X, y)
        self.assertGreater(ml.acc(net.prob(X) > 0.5, y), 0.9)
        docs = ml.SPAM.split("\n") + ml.HAM.split("\n")
        nb = ml.NaiveBayes(docs, np.array([1] * 15 + [0] * 15))
        self.assertGreater(nb.p_spam("claim your free prize now"), 0.9)
        self.assertLess(nb.p_spam("see you at lunch tomorrow"), 0.1)


if __name__ == "__main__":
    unittest.main()
