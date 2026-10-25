import numpy as np, sys
sys.path.insert(0, "../../../tasks/task-393490/tests")
from screen import screen
from final_specs import SPECS
from family import G_of, D_of, KT
from generate_data_check import barrier
for k, s in SPECS.items():
    r = screen(s)
    print(f"{k:10s} obs {r['truth_obs']} q {r['truth_q']} bell {r['bell']} quad {r['quad']} constD {r['constD']} G2 {r['bounds']['max_abs_G2']} D [{r['bounds']['D_min']},{r['bounds']['D_max']}] dlD {r['bounds']['max_abs_dlogD']} barr {barrier(s):.2f}")
