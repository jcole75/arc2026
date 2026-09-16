# Trace audit: opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1, last 15 tasks

This is a retrospective trace audit of frozen `PLAN.json` positions 16–30 (the last 15 tasks). It does not estimate a score effect, promotion decision, or full-hour result. `BUDGET_RESULT.json` says `budget_censored` because the external startup-inclusive lifetime reached the 3,600-second cutoff and sent SIGTERM; `completed_marker_observed=false` and `natural_completion=false`.

The audit read the immutable HTTP archive sequentially across all 1,941 request directories and parsed every available unique event JSONL content sequentially. It did not read query gold labels, test predictions, or `HOST_SCORE.json` fields. The complete machine-readable occurrence, alias, request-row, response-prefix, verifier, token, and source-hash inventory is in [the coverage receipt](opencode_trace_audit_c15_repeat_last15_20260914.coverage.json).

## Frozen scope and provenance

- Run: `opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1`; model `qwen38-nvfp4`; concurrency 15; root context 65,536; root output 32,768; external budget 3,600 s.
- Frozen plan SHA-256: `827dcca2a1045ba3d3a41443c63a039f664319c36f5902e5697bde4e57d3355e`; challenge SHA-256: `c7a1b2cf1fd892f1005de789a5e36a2e902f3314cb886fb37f2400b3fc8e14f2`; preparation source-manifest SHA-256: `ea351630c3ad43361433b96b23fb491a0339931fed0a3ba31bb4d6aefb81fef0`.
- HTTP archive: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_capture_archive/http_capture`; manifest SHA-256 `48618023bba3a585af070d61376f20fd85311072b7810a5162f0661143c94492`; manifest count 7765 files.
- Remote scratch source was checked read-only at `ubuntu@192.222.56.189:/lambda/nfs/east-3/arc2026-drm/runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1/text/pilot/scratch`; only assigned trees were copied with `rsync -a --numeric-ids` into `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_capture_archive/scratch_last15`. Hidden `.sandbox` regular files were included; transient Unix sockets were omitted.
- Remote scratch trees present: 12/15. Missing on the remote archive: `7b0280bc`, `f931b4a8`, `6ffbe589`. Their absence is recorded as a coverage gap; no trace was inferred.

## Coverage totals

- HTTP: 7,765 archive files; 1,941 request JSON/body/result receipts; 1,880 complete response bodies and 61 observed-prefix partial bodies; all upstream statuses are 200; all 1,941 `result.json` files are present; integrity issues: none.
- Partial response errors: all 61 report `BrokenPipeError: [Errno 32] Broken pipe`; the unknown tails remain unreconstructed. Assigned last-15 rows are 1,257 across 12 trace-backed sessions, with 23 partial rows and zero missing result receipts.
- Assigned capture sequences: `118-122,148,150-158,170,247,254,256,258-259,262,265,268-269,274-275,278,280,282,286,289,292-293,297,300-301,304,307,309-312,314,317-318,320,322-323,326,328-329,333,335-336,338-340,342-343,345-346,349-350,353,355-356,358-361,366-368,370,374-376,378,380,382-383,386-387,389-390,395-396,398,400-403,405,407-408,410-412,415,417-419,421,424-428,432-433,436,438,440,444-445,449-452,454-455,457,459-460,462,464,472-474,477,479,481-482,484-488,490-492,494,496-499,501,503,505-506,508,510-511,513,516-522,524,526,528-532,536-538,540,542-549,551-559,561,565-572,574-576,578-584,586-587,589-591,593-598,601-602,604-606,608-610,613-618,621-625,627-630,632-633,636-637,639-644,646,648,651-653,655-657,660-662,665,667,669-670,674-679,682-683,685-695,697-700,702-704,706,708-709,711,713,715-722,725-726,728-733,735-737,739-743,745-746,748-750,752-756,758-759,761-765,767,769,771-774,776-778,780-784,787-789,792-794,796-800,802,804-806,808-811,813-816,818-820,822-827,829-834,836-837,839-845,847-848,850-852,854-855,857-858,860-865,868-872,874-875,877-881,884-889,891,893-898,900-902,904,906-908,910-913,915,917-919,921-929,931-936,938-939,942-945,947-950,952-953,955,959,961-962,966,969,971-972,974-978,980-982,984-985,987-989,991-999,1001,1003-1011,1013,1015-1016,1018-1019,1021,1023-1025,1028,1030-1033,1035-1037,1039-1043,1045,1047-1050,1052-1054,1056,1058,1060-1062,1064-1067,1070-1072,1074-1075,1077,1080-1081,1083-1087,1090-1091,1094-1095,1097-1098,1100,1102,1104-1106,1108,1110,1112-1117,1119-1120,1122-1124,1126,1128-1133,1136,1138-1144,1146-1147,1149-1152,1154-1156,1158,1160-1169,1171-1172,1174-1180,1182-1186,1189-1198,1200,1202-1212,1214-1216,1219-1225,1227,1229-1231,1233-1236,1239,1241-1243,1245-1250,1252,1254-1255,1257-1262,1264-1272,1274,1276,1278-1282,1284-1291,1293,1295-1309,1312-1316,1318-1319,1321-1323,1325,1327-1328,1330-1332,1334-1336,1338-1342,1344,1346-1347,1349-1359,1361-1362,1364-1365,1367-1372,1374-1382,1384-1386,1388-1390,1393-1394,1396-1403,1405,1407-1412,1414,1416,1418-1419,1421-1423,1425-1428,1430,1432,1434,1436-1443,1446-1450,1452-1457,1459-1466,1468-1469,1471-1473,1475-1480,1482-1500,1502-1513,1515-1517,1519-1529,1531-1536,1538-1548,1550-1552,1554-1559,1561-1568,1570-1582,1584-1588,1590-1598,1600,1602-1607,1610-1616,1618-1628,1630,1632-1633,1635-1644,1646,1648-1649,1652-1654,1656-1660,1662-1670,1672-1679,1681-1684,1686-1688,1690-1693,1695-1697,1699-1710,1712-1715,1717-1722,1724-1726,1728-1737,1740-1744,1746-1755,1757-1758,1760-1765,1767-1777,1779,1781,1783-1793,1795-1797,1799-1800,1802-1811,1813-1817,1819,1821-1822,1825,1827,1829-1834,1836,1838,1840-1845,1847-1852,1854-1855,1857-1858,1860-1862,1864-1867,1869-1872,1874,1876-1882,1885,1887-1893,1896-1899,1901-1906,1909-1915,1917,1921,1923,1925-1928,1930,1932-1935,1937-1941`. Assigned partial sequences: `254,307,499,518,633,682,809,984,1005,1165,1269,1312,1487,1504,1616,1658,1838,1872,1937,1938,1939,1940,1941`.
- Scratch: 349 regular files / 79,563,851 bytes; 37 event-file occurrences; 25 unique event contents; 12 exact aliases linked by hash.
- Unique event accounting: 3,899 events, 1,237 step starts, 1,234 finishes, 1,316 tool uses, 15 writes/edits, and 230 actual `tests.py` executions. Tool names in unique event content: `bash` 1,219; `read` 80; `edit` 8; `write` 7; `glob` 2.
- The HTTP parser found 1,336 tool calls in assigned response bodies (1,234 `bash`, 85 `read`, 8 `edit`, 7 `write`, 2 `glob`); the two accounting views are retained separately because HTTP tails and scratch event snapshots have different boundaries.
- Runtime support logs from present trees show 25 `models.dev` fetch failures and 20 background npm dependency-install failures with `ECONNREFUSED`. No `llm_query(...)` or `make_helper(...)` invocation was found in the copied event tool commands.

## Frozen task matrix

Sequence ranges are HTTP capture sequence numbers, not task execution order. `S/F/T` is unique event step starts/finishes/tool uses. Verifier counts are direct captured `python3 tests.py` commands; final solver status is from the copied task workspace when present.

| position | task | scratch | HTTP seq / turns (root+compact) | stages | S/F/T | tests | writes+edits | rescue exact repeat | final `solver.py` | host records |
|---:|---|---|---|---|---:|---:|---:|---|---|---|
| 16 | `31f7f899` | copied (32 files) | `118-122,247,254,256,258-259,262,265,268-269,274-275,278,280,282,286,289,292-293,297,301,304,310,317,322,328,335,339,346,350,358,367,374,383,389,395,402,407,411,418,424,428,432,440,473,484,491,497,505,510,519,528,531,538,543,547,554,567,578,587,598,621,623,633,637,641,798,809` / 72 (68+4) | repair,rescue,solver | 69/69/69 | 1 | 2 | yes | implemented (1216 B) | 1 rows; verified=1 |
| 17 | `446ef5d2` | copied (30 files) | `148,151,153,155,157,170,499,501,517,521,542,544-546,549,551,553,555,557-558,561,565-566,568-569,571-572,575,579,581-582,584,586,590-591,593,595-596,601,604-605,608,610,613,615-618,622,624-625,628-629,632,636,640,642-644,646,648,651,653,655-656,660-661,665,667,669-670,674-675,677-678,683,687-688,690,692-693,695,697-698,702-703,706,709,711,713,715,717-718,720-722,725-726,728-729,731,733,735,737,739,742-743,746,748,750,752,754-756,758-759,761-764,767,771-772,774,776-777,780-781,783-784,788-789,793-794,796,799-800,802,805-806,810-811,814-815,819,822-823,825-827,830-832,834,836-837,839-840,842-844,847-848,850-851,854-855,857,860-862,864-865,868-869,871-872,875,877-878,880-881,884,886-888,891,893-894,896-898,900,902,904,906,908,910,912-913,915,918,922-923,925,927-928,931,934-936,939,942,944,947-949,953,969,971,974-976,978,980-981,985,988,992,994,996,999,1001,1003,1006-1007,1011,1013,1015,1018-1019,1021,1024-1025,1030,1032-1033,1035,1037,1039-1041,1043,1045,1047,1049-1050,1052,1054,1056,1058,1061-1062,1064,1066-1067,1070,1072,1074-1075,1080-1081,1083-1084,1086-1087,1091,1094-1095,1097,1100,1102,1104,1106,1108,1110,1112-1115,1117,1119-1120,1123-1124,1126,1128,1130-1131,1133,1136,1138-1139,1141-1142,1144,1146,1149,1151-1152,1154,1156,1158,1160,1162,1164,1166,1172,1174,1176,1180,1182,1186,1189,1192,1195-1196,1198,1200,1202,1205,1207,1210,1212,1214,1216,1219,1221,1223-1225,1229-1230,1234,1236,1239,1241,1243,1247,1249,1252,1254,1258-1260,1265,1268,1270,1272,1278,1280,1282,1286-1288,1291,1293,1296,1298-1299,1301,1304,1308-1309,1314,1316,1319,1321,1323,1325,1327,1331-1332,1335,1339-1340,1342,1344,1347,1350-1351,1353,1357,1361-1362,1365,1368,1371,1374,1376-1378,1381-1382,1384,1386,1388,1393-1394,1397,1400,1402,1405,1407-1408,1412,1416,1434,1436-1437,1441-1443,1447,1450,1453-1455,1457,1459,1461-1463,1465-1466,1468,1471,1473,1476-1477,1480,1483,1486,1488-1489,1492,1496,1498,1500,1502,1505,1507,1510,1512,1517,1519-1520,1523-1524,1526,1529,1531,1534-1536,1539-1540,1542,1545,1548,1550,1552,1554-1556,1561,1563,1565,1567-1568,1572-1574,1576,1578-1579,1585-1587,1591,1593-1594,1596-1597,1600,1603-1606,1610,1612-1613,1615,1618,1620,1622-1623,1625,1628,1630,1636,1638,1641-1642,1644,1646,1649,1653-1654,1656,1660,1666,1668,1672,1674,1676,1678-1679,1683-1684,1686,1688,1691,1693,1695-1696,1700,1702,1706,1709,1713-1714,1717-1718,1721,1724,1728,1730,1732-1733,1736,1740,1744,1746,1749,1752-1753,1757,1760,1762,1764,1767-1768,1773,1775,1779,1781,1788-1789,1791,1795,1797,1802,1804-1805,1808,1810,1814,1817,1819,1821,1825,1830,1832,1834,1836,1840,1842,1844,1847,1849-1850,1852,1855,1858,1860-1861,1864,1867,1869,1874,1877,1880,1885,1889,1893,1897-1898,1901,1904,1906,1909,1911-1912,1914,1938` / 616 (610+6) | rescue,solver | 614/614/683 | 222 | 0 | yes | stub | 0 rows |
| 18 | `da515329` | copied (29 files) | `150,152,154,156,158,300,307,309,311-312,314,318,320,323,326,329,333,336,338,340,342-343,345,349,353,355-356,359-361,366,368,370,375-376,378,380,382,386-387,390,396,398,400-401,403,405,408,410,412,415,417,419,421,425-427,433,436,438,445,450,454,457,460,462,464,472,474,477,479,482,485,487,490,492,494,496,498,503,506,511,513,516,520,524,532,536-537,540,548,552,556,559,570,574,576,580,583,589,594,597,602,606,609,614,627,630,639,652,657,662,676,679,686,700,704,708,716,719,730,732,736,740,745,749,753,765,769,773,778,782,787,792,797,804,808,818,824,829,833,841,845,852,858,863,870,874,879,885,889,895,901,907,911,917,926,932,938,945,952,955,959,962,966,972,977,982,993,998,1008,1016,1023,1031,1036,1042,1048,1053,1060,1065,1071,1077,1085,1090,1098,1105,1116,1122,1129,1132,1140,1143,1150,1155,1161,1167,1177,1183,1194,1197,1204,1208,1215,1222,1227,1235,1242,1250,1257,1262,1267,1276,1279,1284,1290,1297,1303,1313,1322,1341,1349,1355,1364,1369,1375,1379,1385,1390,1396,1403,1409,1419,1423,1426,1428,1432,1439,1446,1452,1456,1460,1464,1469,1478,1484,1491,1506,1515,1521,1528,1532,1538,1543,1551,1557,1566,1571,1577,1580,1588,1595,1598,1602,1607,1614,1621,1627,1633,1643,1652,1657,1670,1677,1681,1687,1692,1710,1715,1720,1729,1734,1742,1750,1758,1765,1771,1783,1790,1796,1800,1807,1816,1822,1833,1841,1848,1851,1862,1870,1881,1890,1896,1899,1905,1915,1921,1925,1928,1937` / 309 (286+23) | rescue,solver | 307/307/291 | 0 | 0 | yes | stub | 0 rows |
| 19 | `45a5af55` | copied (31 files) | `444,449,451-452,455,459,508,518` / 8 (8+0) | rescue,solver | 7/7/10 | 0 | 1 | no | implemented (2106 B) | 1 rows; verified=1 |
| 20 | `7b5033c1` | copied (22 files) | `481,486,488,682` / 4 (4+0) | solver | 3/3/7 | 0 | 1 | no | implemented (795 B) | 1 rows; verified=1 |
| 21 | `271d71e2` | copied (29 files) | `522,526,529-530,1147,1163,1165,1169,1171,1175,1178-1179,1184-1185,1190-1191,1203,1206,1209,1211,1231,1233,1245-1246,1248,1255,1261,1264,1266,1274,1281,1285,1295,1300,1302,1305,1307,1318,1328,1330,1338,1346,1352,1354,1356,1359,1370,1372,1380,1389,1398-1399,1401,1410-1411,1414,1418,1421-1422,1425,1427,1430,1438,1440,1448-1449,1472,1475,1479,1482,1485,1493,1495,1503,1508-1509,1511,1513,1516,1522,1525,1527,1533,1541,1544,1547,1558-1559,1562,1564,1570,1575,1582,1590,1592,1611,1635,1637,1640,1648,1662,1664,1682,1690,1697,1699,1701,1704-1705,1722,1725,1735,1747,1763,1770,1772,1774,1785-1786,1792,1803,1806,1811,1827,1829,1831,1843,1845,1854,1866,1876,1878,1882,1887,1891-1892,1902-1903,1910,1913,1930,1935,1941` / 143 (139+4) | rescue,solver | 141/141/150 | 0 | 0 | yes | stub | 0 rows |
| 22 | `89565ca0` | copied (32 files) | `685,689,691,694,699,741,984,989,1005,1009-1010,1028,1168,1193,1220,1546,1584,1632,1639,1667,1707,1872` / 22 (20+2) | repair,rescue,solver | 20/19/24 | 1 | 1 | no | implemented (1763 B) | 0 rows |
| 23 | `78332cb0` | copied (32 files) | `813,816,820,943,950,961,1269,1271,1289,1312,1315,1334,1336,1358,1367,1487` / 16 (11+5) | repair,rescue,solver | 13/13/14 | 1 | 2 | no | implemented (2831 B) | 2 rows; verified=2 |
| 24 | `58f5dbd5` | copied (32 files) | `919,921,924,929,933,1581,1624,1626,1658,1663,1665,1673,1675,1703,1708,1712,1741,1748,1754,1777,1787,1815,1838` / 23 (22+1) | repair,rescue,solver | 22/21/25 | 5 | 8 | no | implemented (4245 B) | 0 rows |
| 25 | `35ab12c3` | copied (29 files) | `987,991,995,997,1004,1306,1616,1619,1659,1669,1719,1726,1731,1737,1743,1751,1755,1761,1769,1776,1784,1793,1799,1809,1813,1857,1865,1871,1879,1888,1917,1923,1926-1927,1934,1940` / 36 (31+5) | rescue,solver | 34/34/32 | 0 | 0 | yes | stub | 0 rows |
| 26 | `4c3d4a41` | copied (27 files) | `1490,1494,1497,1499,1504` / 5 (5+0) | solver | 5/4/7 | 0 | 0 | no | stub | 0 rows |
| 27 | `c4d067a0` | copied (24 files) | `1932-1933,1939` / 3 (3+0) | solver | 2/2/4 | 0 | 0 | no | stub | 0 rows |
| 28 | `7b0280bc` | absent | `—` / 0 (0+0) | — | 0/0/0 | 0 | 0 | no | absent | 0 rows |
| 29 | `f931b4a8` | absent | `—` / 0 (0+0) | — | 0/0/0 | 0 | 0 | no | absent | 0 rows |
| 30 | `6ffbe589` | absent | `—` / 0 (0+0) | — | 0/0/0 | 0 | 0 | no | absent | 0 rows |

The absent trees have no HTTP rows mapped through a scratch session in this archive. The 11 assigned IDs without rows in `records.json` include the three absent trees and eight available but censored/incomplete task records; those metadata gaps are not treated as score evidence.

## Event trace inventory and alias handling

Every event JSONL occurrence was hashed. The table below lists all event-file occurrences; `alias of` links exact duplicate content to its first occurrence. For each unique content, `starts/finishes` exposes incomplete tails; the three rows with unequal counts are marked as truncated/unclosed. The receipt includes every non-event trace file hash as well.

| task | occurrence | role | bytes | SHA-256 | starts/finishes | truncation/unclosed | alias of |
|---|---|---|---:|---|---:|---|---|
| `31f7f899` | `.sandbox/first_candidate_thinking_repair.events.jsonl` | repair_events | 8,528 | `66f0608fc9918c6685cbbdb611c581f9966ecc5b851426aed4c2f5c9af0b4007` | 3/3 | no | `—` |
| `31f7f899` | `.sandbox/no_write_rescue.events.jsonl` | rescue_events | 290,602 | `c67700416f196a10a1f5e0353453374fd5d470ece865b7439a100a71fc4180ee` | 60/60 | no | `—` |
| `31f7f899` | `.sandbox/opencode.events.jsonl` | event_alias | 8,528 | `66f0608fc9918c6685cbbdb611c581f9966ecc5b851426aed4c2f5c9af0b4007` | 3/3 | no | `31f7f899/.sandbox/first_candidate_thinking_repair.events.jsonl` |
| `31f7f899` | `.sandbox/solver.events.jsonl` | solver_events | 35,251 | `960c70c04851c91d766d59fcc36635f8ad69f9d08f8eebc25400c5157dde6cc1` | 6/6 | no | `—` |
| `446ef5d2` | `.sandbox/no_write_rescue.events.jsonl` | rescue_events | 954,097 | `443ff501d18d5ad0d0f5a2a7c5ec3b09c4bf0a207dbbe5a1dd496884f20cbc54` | 608/608 | no | `—` |
| `446ef5d2` | `.sandbox/opencode.events.jsonl` | event_alias | 954,097 | `443ff501d18d5ad0d0f5a2a7c5ec3b09c4bf0a207dbbe5a1dd496884f20cbc54` | 608/608 | no | `446ef5d2/.sandbox/no_write_rescue.events.jsonl` |
| `446ef5d2` | `.sandbox/solver.events.jsonl` | solver_events | 38,952 | `42dfcee29549c4c90491e0cef185df686a5ce13595eb8014081f09c1c7a967a1` | 6/6 | no | `—` |
| `da515329` | `.sandbox/no_write_rescue.events.jsonl` | rescue_events | 1,029,130 | `f1f5005589516729eea4355b4f0bdb172e65494c19aae91a008d27e14c45ab93` | 301/301 | no | `—` |
| `da515329` | `.sandbox/opencode.events.jsonl` | event_alias | 1,029,130 | `f1f5005589516729eea4355b4f0bdb172e65494c19aae91a008d27e14c45ab93` | 301/301 | no | `da515329/.sandbox/no_write_rescue.events.jsonl` |
| `da515329` | `.sandbox/solver.events.jsonl` | solver_events | 36,001 | `46f101b0cf58e93cb3e953abd4a5c4377bfb80050b536db4289d25602a297094` | 6/6 | no | `—` |
| `45a5af55` | `.sandbox/no_write_rescue.events.jsonl` | rescue_events | 3,801 | `28249e7b1fe7468b42f16d2f0f9f46fe2243a290a5272c27260e81317337a258` | 1/1 | no | `—` |
| `45a5af55` | `.sandbox/opencode.events.jsonl` | event_alias | 3,801 | `28249e7b1fe7468b42f16d2f0f9f46fe2243a290a5272c27260e81317337a258` | 1/1 | no | `45a5af55/.sandbox/no_write_rescue.events.jsonl` |
| `45a5af55` | `.sandbox/solver.events.jsonl` | solver_events | 34,719 | `c5d44b78e229c6966506fd6a17975f541cbf1afd29cd46978537f46ae45f75f4` | 6/6 | no | `—` |
| `7b5033c1` | `.sandbox/opencode.events.jsonl` | event_alias | 38,052 | `6fc9c86150395bccd180a98b8dd167be9e98aad89ab85a26af17e1fae8e30076` | 3/3 | no | `—` |
| `7b5033c1` | `.sandbox/solver.events.jsonl` | solver_events | 38,052 | `6fc9c86150395bccd180a98b8dd167be9e98aad89ab85a26af17e1fae8e30076` | 3/3 | no | `7b5033c1/.sandbox/opencode.events.jsonl` |
| `271d71e2` | `.sandbox/no_write_rescue.events.jsonl` | rescue_events | 442,439 | `a0a56ff7c73bf24efd0824e7e69637a499ccc27f9701d995d23261d0700dc069` | 135/135 | no | `—` |
| `271d71e2` | `.sandbox/opencode.events.jsonl` | event_alias | 442,439 | `a0a56ff7c73bf24efd0824e7e69637a499ccc27f9701d995d23261d0700dc069` | 135/135 | no | `271d71e2/.sandbox/no_write_rescue.events.jsonl` |
| `271d71e2` | `.sandbox/solver.events.jsonl` | solver_events | 25,326 | `50f79538be79ce553281f04196bedb3f9bbd058bfba4e274fd81fd9bf44c829b` | 6/6 | no | `—` |
| `89565ca0` | `.sandbox/first_candidate_thinking_repair.events.jsonl` | repair_events | 91,169 | `72f38c5b9a3a9db747da0186f0b60a1f2133a53ac2f3a9c28c2043b42fd18c07` | 13/12 | yes | `—` |
| `89565ca0` | `.sandbox/no_write_rescue.events.jsonl` | rescue_events | 3,060 | `e8d4c396a72d9ce569c657a154a60718177abd6a99d60eb994306b80e779b18e` | 1/1 | no | `—` |
| `89565ca0` | `.sandbox/opencode.events.jsonl` | event_alias | 91,169 | `72f38c5b9a3a9db747da0186f0b60a1f2133a53ac2f3a9c28c2043b42fd18c07` | 13/12 | yes | `89565ca0/.sandbox/first_candidate_thinking_repair.events.jsonl` |
| `89565ca0` | `.sandbox/solver.events.jsonl` | solver_events | 29,355 | `5411cc036667d2e05b4704f7b415090d0dfc062a7c1797b68a0ba71bab030cea` | 6/6 | no | `—` |
| `78332cb0` | `.sandbox/first_candidate_thinking_repair.events.jsonl` | repair_events | 19,439 | `106422c8d8e5fa7fd3ced03651a5bb67bd0feccc277aa2a21b12131c1d5c2e29` | 5/5 | no | `—` |
| `78332cb0` | `.sandbox/no_write_rescue.events.jsonl` | rescue_events | 9,670 | `8224dd9f805d6e5cc41622f653bdc009a987856ab78a90ccd2213da02107d5c3` | 2/2 | no | `—` |
| `78332cb0` | `.sandbox/opencode.events.jsonl` | event_alias | 19,439 | `106422c8d8e5fa7fd3ced03651a5bb67bd0feccc277aa2a21b12131c1d5c2e29` | 5/5 | no | `78332cb0/.sandbox/first_candidate_thinking_repair.events.jsonl` |
| `78332cb0` | `.sandbox/solver.events.jsonl` | solver_events | 75,498 | `6c21fe2feb1a4c704d9800ff3a3f63e45cc3930bd91ad61d5ee22a4237576d77` | 6/6 | no | `—` |
| `58f5dbd5` | `.sandbox/first_candidate_thinking_repair.events.jsonl` | repair_events | 41,868 | `f9749a384a2345fa6a0ada72d196f4339852d7ebebc125f6eec04f751a526d82` | 14/13 | yes | `—` |
| `58f5dbd5` | `.sandbox/no_write_rescue.events.jsonl` | rescue_events | 14,561 | `a0028accf9a64cc0a9790dc798ed183bdce3ca3bb258a312a8ac7eff250efb0f` | 2/2 | no | `—` |
| `58f5dbd5` | `.sandbox/opencode.events.jsonl` | event_alias | 41,868 | `f9749a384a2345fa6a0ada72d196f4339852d7ebebc125f6eec04f751a526d82` | 14/13 | yes | `58f5dbd5/.sandbox/first_candidate_thinking_repair.events.jsonl` |
| `58f5dbd5` | `.sandbox/solver.events.jsonl` | solver_events | 40,211 | `ed47f3936932e0f6d588131a586b475bc7a99140237008937a64df3a226c0e0d` | 6/6 | no | `—` |
| `35ab12c3` | `.sandbox/no_write_rescue.events.jsonl` | rescue_events | 183,086 | `72d8791ec826be2b7e2f3bcdfd9719cb61d2c00d64b50a85862c5398335ef0dd` | 28/28 | no | `—` |
| `35ab12c3` | `.sandbox/opencode.events.jsonl` | event_alias | 183,086 | `72d8791ec826be2b7e2f3bcdfd9719cb61d2c00d64b50a85862c5398335ef0dd` | 28/28 | no | `35ab12c3/.sandbox/no_write_rescue.events.jsonl` |
| `35ab12c3` | `.sandbox/solver.events.jsonl` | solver_events | 37,579 | `792613fbbb6e56c938a21ea42918e36b7bca1368d072c291806bbd80e95c17da` | 6/6 | no | `—` |
| `4c3d4a41` | `.sandbox/opencode.events.jsonl` | event_alias | 45,009 | `f64ec6c2d9b41dbcbbf2df8f83d38fda1ca1b8a3201640e61857820757187e95` | 5/4 | yes | `—` |
| `4c3d4a41` | `.sandbox/solver.events.jsonl` | solver_events | 45,009 | `f64ec6c2d9b41dbcbbf2df8f83d38fda1ca1b8a3201640e61857820757187e95` | 5/4 | yes | `4c3d4a41/.sandbox/opencode.events.jsonl` |
| `c4d067a0` | `.sandbox/opencode.events.jsonl` | event_alias | 12,977 | `6c320ce6fd9b91254d2fbd2740204d4687926169c726f547a9621b784b0367e7` | 2/2 | no | `—` |
| `c4d067a0` | `.sandbox/solver.events.jsonl` | solver_events | 12,977 | `6c320ce6fd9b91254d2fbd2740204d4687926169c726f547a9621b784b0367e7` | 2/2 | no | `c4d067a0/.sandbox/opencode.events.jsonl` |

Aliases are exact byte-identical files, including OpenCode raw/event aliases and repeated support files. Counts and token aggregates use one parse per unique event-content hash, so aliases do not inflate findings.

## Findings

### 1. The run ended at an infrastructure boundary

`BUDGET_RESULT.json` records `status=budget_censored`, reason `external_startup_inclusive_budget_cutoff`, `actual_elapsed_seconds=3722.580`, `started_unix=1789349543.0009165`, and `cutoff_unix=1789353143.0009165`. The controller returned 1 and sent SIGTERM at `1789353143.4293377`. The pre-stop and post-stop `records.json` hashes are identical (`c5626d854c4e26c60744443d4fc2b9f0bf67dc0941fba613a6776b551996b7ba`), as are the submission hashes, but that stability does not turn the censored run into a valid full-hour result.

This is a harness/lifetime finding. It prevents a prompt-specific score conclusion; no score comparison or promotion claim is made.

### 2. An unbounded no-write rescue fixed point dominates avoidable cost

Five available tasks have exact repeated rescue input/output signatures: `31f7f899`, `446ef5d2`, `da515329`, `271d71e2`, and `35ab12c3`. Their deduplicated rescue traces contain 1,132 starts, 1,185 tool uses, 27,827,229 event token units, and 188,615 output-token units. These are concurrent trace sums and lower-bound accounting, not a billable estimate.

`446ef5d2` is the clearest falsifiable mechanism: 608 rescue steps, 675 tool uses, 222 actual `python3 tests.py` executions, zero writes or edits in the rescue stage, final 212-byte `solver.py` containing `NotImplementedError`, and maximum exact repetition of the same input 221 times / input-output pair 126 times. Every captured verifier output repeats the same training failure. The configured `no_write_rescue_timeout=inf` and `no_write_rescue_max_steps=0` permit this loop to consume the remaining lifetime.

`da515329` (301 rescue steps, zero writes), `271d71e2` (135, zero writes), and `35ab12c3` (28, zero writes) show the same no-progress shape with different repeated tool signatures. `31f7f899` eventually wrote a candidate but still repeated rescue inputs three times before repair.

This is a harness failure with a prompt interaction: the user contract asks the agent to write and verify, while the rescue controller continues after no candidate change. The trace does not isolate a causal defect in the full system prompt.

### 3. Training feedback shows concrete solver progress failures, without query-label use

There are 230 actual captured `tests.py` executions across five tasks, all failed in the copied event outputs. `446ef5d2` contributes 222 repeated `NotImplementedError` failures. `31f7f899` has one mismatch with accuracies 0.8817, 0.8844, and 0.7143. `58f5dbd5` has five evolving failures: `UnboundLocalError`, `TypeError`, three shape mismatches, and later mismatches with accuracies 0.3684, 0.4060, 0.3964, 0.9699, 0.9774, and 0.9527. `78332cb0` has one mismatch at 0.8118; `89565ca0` has one `ValueError`/mismatch at 0.0500.

Four task IDs have final host records marked `training_verified=true` (`31f7f899`, `45a5af55`, `7b5033c1`, `78332cb0`). For `31f7f899` and `78332cb0`, the copied event trace contains earlier failed verifier feedback; this is a progression/merge boundary, not proof that the final host metadata is wrong. The receipt preserves both views and excludes prediction fields.

### 4. The control prompt is present; runtime metadata retries are repeated harness overhead

The first request carries the full 9,876-character system prompt, SHA-256 `26886ffef8b1ed04dc9d50e145764221580216594af9ac596304e332bab96906`. The capture has 1,819 requests at 9,876 characters, 120 compacted requests at 630 characters, and two prompt-only requests at 169 characters. No `prompt_filter` field or stripped system prompt is recorded, and this archive lacks independent `forwarded_request.body` files, so before/after forwarding equality cannot be claimed.

Every present task has an OpenCode log with repeated offline metadata attempts: 25 failures fetching `https://models.opencode.ai/api.json` and 20 background plugin-install failures against npm, each with `ECONNREFUSED`. This is harness/runtime overhead. It is not evidence of task-rule difficulty or a score delta.

### 5. Capture and trace tails are explicit gaps

Three unique available event contents end with an unmatched step start: `4c3d4a41` root alias (5/4), `58f5dbd5` repair (14/13), and `89565ca0` repair (13/12). HTTP response prefixes are incomplete at 61 global sequences and 23 assigned sequences; result receipts exist but do not reveal the unknown SSE tail. Three remote scratch trees are absent. These gaps are carried forward rather than repaired by inference.

## Falsifiable fixes and acceptance checks

1. Make rescue progress explicit: before another no-write iteration, require a changed `solver.py` hash or a new candidate state plus verifier progress. Replay the `446ef5d2` trace shape and require the repeated `tests.py` count to stop after a bounded retry.
2. Replace `inf`/zero rescue limits with finite step and token budgets, and stop on a repeated `(candidate_hash, verifier_output_hash)` pair. Preserve the last candidate and emit a terminal reason.
3. Prewarm or disable `models.dev` and npm metadata fetches inside the isolated worker; assert zero such `ECONNREFUSED` events in a control replay.
4. Define the lifetime boundary from process start, record queue/start/cutoff separately, and gate comparison on `completed_marker_observed=true`, natural completion, and a valid completion receipt. This run must remain labeled censored.
5. Make scratch persistence atomic and verify the expected task-ID set before cleanup. A missing `7b0280bc`, `f931b4a8`, or `6ffbe589` tree should fail the run receipt rather than silently reduce auditability.

The expected acceptance checks are structural and replayable; they do not use query gold labels or a hidden score.

## Files and machine receipt

- Report: `/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_c15_repeat_last15_20260914.md`
- Coverage receipt: `/home/jcole75/arc2026/docs/experiments/opencode_trace_audit_c15_repeat_last15_20260914.coverage.json`
- Immutable capture integrity receipt: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_capture_archive/CAPTURE_INTEGRITY.json`
- Immutable capture manifest: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_capture_archive/HTTP_CAPTURE_SHA256_MANIFEST.json`
- Local assigned scratch archive: `/media/jcole75/8T/arc2026-runs/opencode_rlm27_ctx65k_n30_c15_repeat_20260913_v1_capture_archive/scratch_last15`

The coverage receipt is the authoritative per-file and per-request inventory. It includes source-receipt hashes, task order, remote-copy status, all present trace file sizes and hashes, duplicate links, event summaries, request/response rows, partial sequence lists, prompt hashes, verifier feedback hashes, final source hashes, and scope flags.

