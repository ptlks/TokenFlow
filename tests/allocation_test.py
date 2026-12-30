"""Allocation replay, data selection and paired design checks. No weights required."""
from collections import Counter
from copy import deepcopy
from itertools import permutations
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"tools"))
import allocation as plan
import allocation_report as audit
import multiturn
from slot_report import events


class Allocation(unittest.TestCase):
    def test_counterbalanced(self):
        for position in zip(*plan.ORDERS):
            self.assertEqual(set(position),set(plan.ARMS))
        neighbors=Counter(pair for order in plan.ORDERS for pair in zip(order,order[1:]))
        self.assertEqual(neighbors,Counter(permutations(plan.ARMS,2)))
        for blocks in zip(*(plan.layout(k) for k in range(3))):
            self.assertEqual({shape for _,shape,_ in blocks},set(plan.SHAPES))

    def test_oracle(self):
        left={7:0,8:0,10:20,9:784}
        self.assertEqual(audit.reference(left,31,0,0),{7:-1,8:-1,10:20,9:31})
        self.assertEqual(audit.reference(left,64,64,0),{7:-1,8:-1,10:20,9:42})
        self.assertEqual(audit.reference({1:0,3:80,2:90},64,64,1),{1:-1,3:31,2:32})

    def test_corrupt_grants(self):
        text=("P4 4 4 8192 2048 64 64\n"
              "R 1 4 4 62 2 1000 300 1 0 0 0 5 1 2 1 -1 2 -1 3 31 4 31\nZ 1 4 0\n")
        def parse(s):
            return list(events(s,4,engine_slots=4,batch=8192,completed=4,budget=64,chunk=64))
        self.assertEqual(parse(text)[0]["grants"],{1:-1,2:-1,3:31,4:31})
        for end in ("3 31 4 32","3 31 3 31","4 31","4 0 3 62","3 31 4 -1","3 31 5 31"):
            with self.assertRaises(ValueError):
                parse(text.replace("3 31 4 31",end))
        with self.assertRaises(ValueError):
            parse(text.replace("2048 64 64","2048 31 64"))

    def test_intact_conversations(self):
        def branch():
            return [dict(message_id=str(i),parent_id=str(i-1) if i else None,
                         message_tree_id="root",role=role,lang="en",text=str(i),
                         deleted=False,synthetic=False,review_result=True,
                         labels={k:{"value":0} for k in multiturn.LABELS})
                    for i,role in enumerate(["prompter","assistant","prompter"])]
        self.assertEqual(list(multiturn.conversations(branch())),
                         [("root",("2","en",["0","1","2"]))])
        for key,bad in (("message_tree_id","other"),("role","prompter"),("lang","zh"),
                        ("deleted",True),("parent_id","1"),("text",""),("labels",{}),
                        ("review_result",False),("text","t"*12001),("synthetic",True)):
            rows=branch()
            rows[1][key]=bad
            self.assertEqual(list(multiturn.conversations(rows)),[])

    def test_replay_rejects_same_total_wrong_split(self):
        samples=[dict(profile_id=i,prompt=64,tokens=1,finish="length") for i in range(1,8)]
        first=dict(grants={1:32,2:32},positions=64,reserved=2*(64+512))
        steps=[first,deepcopy(first)]
        steps[1]["positions"]=128
        steps.extend(dict(grants={i:64},positions=64,reserved=64+plan.LIMIT) for i in range(3,8))
        audit.audit_steps(samples,steps,"shared64",0)
        steps[0]["grants"]={1:33,2:31}
        steps[1]["grants"]={1:31,2:33}
        with self.assertRaisesRegex(ValueError,"wrong grant"):
            audit.audit_steps(samples,steps,"shared64",0)

    def test_reproduce(self):
        folder=ROOT/"results/allocation"
        with TemporaryDirectory() as tmp:
            dest=Path(tmp)
            data=audit.read(folder)
            self.assertEqual(len(data[0]),288)
            summary=audit.render(data,dest)
            self.assertEqual(len(summary),24)
            for name in ("summary.csv","paired.csv","bursts.csv","conditions.csv","index.html"):
                self.assertEqual((folder/name).read_text(encoding="utf8"),
                                 (dest/name).read_text(encoding="utf8"),name)

if __name__=="__main__":
    unittest.main()
