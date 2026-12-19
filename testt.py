import numpy as np
q_table = np.full((2,2,3),0,dtype=float)
q_table[1][1][2] = 3
print(np.argmax(q_table[1][1]))