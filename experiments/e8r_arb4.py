import json, os
import e8r_extra as E
from e8r_scada import RES, build, to_infra
ca = build(arbiter=True)
r = E.report(ca, to_infra(ca), "arbiter (2 of 3 votes)", 4)
json.dump(r, open(os.path.join(RES, "e8r_arb4.json"), "w"), indent=1)
