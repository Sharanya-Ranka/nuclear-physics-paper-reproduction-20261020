# from pinn.data_prepare import main
from pinn.pinn_model import main

# from pinn.lorentzian_investigate import main


import re

# main(filepath="pinn/data/prepared_data.csv", target_a=237, target_z=93)

targets_raw = """
64,30
117,50
208,82
119,50
63,29
124,50
116,50
238,92
118,50
120,50
122,50
28,14
197,79
114,50
112,50
232,90
59,27
12,6
9,4
20,10
141,59
"""

targets_raw = """
141,59
232,90
116,50
237,93
"""

# targets_raw = """
# 63,29
# """
targets = re.findall(r"(\d+),(\d+)", targets_raw)

# for target_a, target_z in targets:
#     print(f"Processing {target_a},{target_z}")
#     main(
#         target_a=int(target_a),
#         target_z=int(target_z),
#         path="pinn/data/prepared_data.csv",
#         figpathfunc=lambda a, z, el: f"pinn/plots/data_vs_lorentzian_{a}_{z}_{el}.png",
#     )


for target_a, target_z in targets:
    print(f"Processing {target_a},{target_z}")
    main(
        target_a=int(target_a),
        target_z=int(target_z),
        filepath="pinn/data/prepared_data.csv",
    )
