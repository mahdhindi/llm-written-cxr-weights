# head_v17.py
import numpy as np
import math

def make_head():
    """Return (weight, bias): weight = 2,048 numbers for features 0..2047, bias = one float."""
    weight = np.zeros(2048)

    # Established pneumonia-associated evidence.
    weight[1363] = 3.00
    weight[1808] = 1.50
    weight[101] = 1.00
    weight[1401] = 2.00
    weight[2007] = 0.75
    weight[1945] = 0.25
    weight[453] = 2.00
    weight[947] = 1.00
    weight[1133] = 0.40
    weight[902] = 2.00
    weight[868] = 1.00
    weight[948] = 0.75
    weight[1653] = 2.00
    weight[1346] = 1.00
    weight[191] = 1.00
    weight[1261] = 2.00
    weight[1157] = 2.00
    weight[230] = 2.00
    weight[196] = 1.00
    weight[956] = 1.00
    weight[709] = 1.50
    weight[102] = 2.00
    weight[128] = 2.00
    weight[406] = 1.50
    weight[211] = 1.00
    weight[1222] = 2.00
    weight[2041] = 1.50
    weight[1372] = 1.50
    weight[1903] = 2.00
    weight[927] = 0.50
    weight[1316] = 1.50
    weight[1726] = 1.50
    weight[184] = 0.10
    weight[1831] = 2.00
    weight[1350] = 2.00
    weight[1259] = 2.00
    weight[797] = 2.00
    weight[1923] = 2.00
    weight[337] = 2.00
    weight[231] = 1.50
    weight[1037] = 2.00
    weight[1538] = 1.50
    weight[1000] = 1.50
    weight[1619] = 2.00
    weight[1895] = 1.50
    weight[590] = 0.40
    weight[1868] = 1.00
    weight[1934] = 0.75
    weight[479] = 2.00
    weight[698] = 2.00
    weight[1183] = 2.00
    weight[1574] = 1.00
    weight[470] = 2.00
    weight[405] = 2.00
    weight[1495] = 1.50
    weight[1835] = 2.00
    weight[252] = 1.50
    weight[1117] = 2.00

    # Additional replicated pneumonia evidence at deliberately modest strength.
    weight[31] = 1.50
    weight[60] = 1.00
    weight[1029] = 0.75
    weight[564] = 1.50
    weight[1142] = 1.00
    weight[1481] = 1.50
    weight[1306] = 1.00
    weight[1225] = 1.00
    weight[1664] = 1.50
    weight[1747] = 0.40
    weight[29] = 1.50
    weight[1613] = 1.00
    weight[98] = 1.00
    weight[377] = 1.50
    weight[115] = 1.00
    weight[431] = 1.50
    weight[1946] = 1.50
    weight[1387] = 1.50
    weight[1229] = 1.00
    weight[1897] = 1.50
    weight[1921] = 1.50
    weight[653] = 1.00
    weight[1329] = 1.00
    weight[789] = 1.00

    # Established normal-associated evidence.
    weight[1766] = -1.00
    weight[1582] = -0.30
    weight[1327] = -0.30
    weight[423] = -1.50
    weight[327] = -0.50
    weight[186] = -0.50
    weight[811] = -0.50
    weight[243] = -0.50
    weight[1751] = -0.30
    weight[2043] = -0.50
    weight[1514] = -0.75
    weight[573] = -0.25
    weight[373] = -2.00
    weight[1318] = -2.00
    weight[1600] = -0.75
    weight[1439] = -0.75
    weight[837] = -0.30
    weight[1617] = -0.30
    weight[478] = -1.50
    weight[2022] = -1.50
    weight[1260] = -1.50
    weight[1132] = -1.00
    weight[1302] = -1.50
    weight[546] = -1.00
    weight[1621] = -1.50
    weight[447] = -1.50
    weight[1081] = -1.00
    weight[1438] = -0.75
    weight[1951] = -1.00
    weight[1925] = -1.50
    weight[1823] = -1.00
    weight[1139] = -1.50
    weight[1375] = -0.75
    weight[203] = -1.00
    weight[1382] = -1.00
    weight[284] = -1.50
    weight[545] = -1.50

    # Additional replicated normal evidence at deliberately modest strength.
    weight[1746] = -1.00
    weight[633] = -0.75
    weight[1454] = -0.75
    weight[1630] = -1.50
    weight[1134] = -0.40
    weight[1996] = -0.75
    weight[1971] = -0.75
    weight[1471] = -1.00
    weight[1986] = -1.00
    weight[1948] = -1.50
    weight[771] = -0.75
    weight[338] = -1.00
    weight[1899] = -1.00
    weight[1288] = -0.50
    weight[844] = -1.00
    weight[150] = -0.75

    bias = -1.15
    return weight, bias
